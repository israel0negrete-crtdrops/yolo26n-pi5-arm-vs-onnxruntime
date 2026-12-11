"""Prueba sostenida: ¿se frena el equipo cuando el modelo corre sin parar?

    python -m edge_lab.sostenida --modelo lab/artifacts/yolo26n.onnx --salida lab/sostenida

Las corridas de la Round 1 duraron de 3 a 31 segundos: dicen la latencia de un
equipo frío, no la de uno que lleva una hora trabajando. Esta prueba corre el
mismo modelo de forma continua y registra cada inferencia junto con la
temperatura, la frecuencia y las banderas de freno, por fases:

  reposo       equipo en reposo, para la temperatura de partida
  normal       un proceso, hilos por defecto (como en la Round 1)
  enfriamiento equipo en reposo otra vez
  cuatro       cuatro procesos de un hilo cada uno: los cuatro núcleos llenos
  uno          un proceso de un hilo: la latencia de un solo núcleo
  dos          dos procesos de un hilo cada uno

Cualquier otro nombre de fase (pausa1, pausa2…) es reposo.

No es un Case de la Round 1 ni cuenta para ella: es un experimento aparte, con
entrada aleatoria (la velocidad no depende de los valores). Escribe en la
carpeta de salida:

  inferencias.csv   t, fase, proceso, ms
  telemetria.csv    t, fase, temperatura_c, frecuencia_mhz, throttled, reloj_real_mhz
                    (el reloj real del procesador según el firmware, sólo en la Pi:
                    la frecuencia que reporta el sistema no muestra el freno)
  resumen.json      por fase y por ventana de 5 minutos: p50, p95, temperatura
                    máxima, frecuencia mínima, si hubo freno
  TERMINADO         al final, para saber desde fuera que acabó
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import platform
import re
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pi_health as sysinfo  # was: from edge_lab import sysinfo (see pi_health.py)

FASES_POR_DEFECTO = (("reposo", 2), ("normal", 30), ("enfriamiento", 10), ("cuatro", 30))
# fase -> (procesos, hilos por proceso); 0 hilos = los que elija ONNX Runtime
CARGAS = {"normal": (1, 0), "uno": (1, 1), "dos": (2, 1), "cuatro": (4, 1)}
VENTANA_S = 300


def _sesion(modelo: str, hilos: int):
    """CAMBIO ÚNICO respecto de edge_lab.sostenida (5 dic 2026): si --modelo es
    «arm», la sesión es el runtime de Arm (grupo fijo de 4 hilos; `hilos` no
    aplica). Con un .onnx, idéntico al original. Entrada aleatoria con la misma
    semilla, como el original."""
    import numpy as np
    if modelo == "arm":
        from comun import sesion as _s
        f = _s("arm")
        x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)

        class _Adaptador:
            def run(self, _salidas, feeds):
                return f(feeds["x"])
        return _Adaptador(), {"x": x}
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = hilos
    sess = ort.InferenceSession(modelo, so, providers=["CPUExecutionProvider"])
    entrada = sess.get_inputs()[0]
    forma = [d if isinstance(d, int) and d > 0 else 1 for d in entrada.shape]
    x = np.random.default_rng(0).random(forma, dtype=np.float32)
    return sess, {entrada.name: x}


def _trabajador(modelo: str, hilos: int, fase: str, proceso: int, hasta: float, ruta: str) -> None:
    """Corre inferencias hasta la hora `hasta` y las escribe en su propio CSV.
    Se vacía al disco cada segundo: si el equipo se cae, lo medido queda."""
    sess, feeds = _sesion(modelo, hilos)
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        ultimo = time.time()
        while time.time() < hasta:
            t0 = time.perf_counter()
            sess.run(None, feeds)
            w.writerow([f"{time.time():.3f}", fase, proceso, f"{(time.perf_counter() - t0) * 1000:.3f}"])
            if time.time() - ultimo >= 1:
                f.flush()
                ultimo = time.time()


def reloj_real_mhz() -> float | None:
    """El reloj del ARM según el firmware de la Pi (vcgencmd); None en otros equipos."""
    if not shutil.which("vcgencmd"):
        return None
    out = sysinfo.run_command("vcgencmd measure_clock arm", timeout=5)["stdout"]
    m = re.search(r"=(\d+)", out)
    return round(int(m.group(1)) / 1e6, 1) if m else None


def _telemetria(fase: str, hasta: float, w: csv.writer, f, intervalo: float) -> None:
    while time.time() < hasta:
        w.writerow([f"{time.time():.3f}", fase, sysinfo.read_temperature_c(),
                    sysinfo.read_cpu_freq_mhz(), sysinfo.read_throttled(), reloj_real_mhz()])
        f.flush()
        time.sleep(intervalo)


def resumir(inferencias: list[dict], telemetria: list[dict], ventana_s: int = VENTANA_S) -> dict[str, Any]:
    """Resumen por fase y por ventana. Separado para poder probarlo sin hardware."""
    fases: dict[str, Any] = {}
    for fase in dict.fromkeys(r["fase"] for r in telemetria):
        tel = [r for r in telemetria if r["fase"] == fase]
        inf = [r for r in inferencias if r["fase"] == fase]
        t0 = tel[0]["t"]
        ventanas = []
        n = int((tel[-1]["t"] - t0) // ventana_s) + 1
        for i in range(n):
            a, b = t0 + i * ventana_s, t0 + (i + 1) * ventana_s
            ms = sorted(r["ms"] for r in inf if a <= r["t"] < b)
            te = [r for r in tel if a <= r["t"] < b]
            temps = [r["temperatura_c"] for r in te if r["temperatura_c"] is not None]
            freqs = [r["frecuencia_mhz"] for r in te if r["frecuencia_mhz"] is not None]
            ventanas.append({
                "desde_min": i * ventana_s / 60,
                "inferencias": len(ms),
                "p50_ms": round(statistics.median(ms), 2) if ms else None,
                "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 2) if ms else None,
                "temperatura_max_c": max(temps) if temps else None,
                "frecuencia_min_mhz": min(freqs) if freqs else None,
                "reloj_real_min_mhz": min((r["reloj_real_mhz"] for r in te if r.get("reloj_real_mhz") is not None), default=None),
                "freno": any((r["throttled"] or "0x0") != "0x0" for r in te),
            })
        fases[fase] = {"ventanas": ventanas,
                       "freno_en_la_fase": any(v["freno"] for v in ventanas)}
    return fases


def _leer_csv(ruta: Path, campos: tuple[str, ...]) -> list[dict]:
    filas = []
    with open(ruta) as f:
        for r in csv.reader(f):
            d = dict(zip(campos, r))
            d["t"] = float(d["t"])
            for k in ("ms", "temperatura_c", "frecuencia_mhz", "reloj_real_mhz"):
                if k in d:
                    d[k] = float(d[k]) if d[k] not in ("", "None") else None
            if "throttled" in d and d["throttled"] in ("", "None"):
                d["throttled"] = None
            filas.append(d)
    return filas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--salida", default="lab/sostenida")
    ap.add_argument("--fases", default=",".join(f"{n}:{m}" for n, m in FASES_POR_DEFECTO),
                    help="nombre:minutos separados por coma (para ensayos cortos)")
    ap.add_argument("--intervalo", type=float, default=1.0, help="segundos entre lecturas")
    ap.add_argument("--escalonar-ms", type=float, default=0.0,
                    help="milisegundos entre el arranque de un proceso y el siguiente (0 = todos juntos)")
    a = ap.parse_args(argv)

    fases = [(n, float(m)) for n, m in (x.split(":") for x in a.fases.split(","))]
    inicio = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    salida = Path(a.salida) / f"{platform.node()}-{inicio}"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "parametros.json").write_text(json.dumps({
        "modelo": a.modelo, "fases": fases, "intervalo_s": a.intervalo, "inicio": inicio,
        "escalonar_ms": a.escalonar_ms,
        "equipo": platform.node(), "salud_inicial": sysinfo.health_snapshot()}, indent=2, default=str))

    ctx = mp.get_context("spawn")
    with open(salida / "telemetria.csv", "w", newline="") as ft:
        wt = csv.writer(ft)
        for fase, minutos in fases:
            hasta = time.time() + minutos * 60
            n_procs, hilos = CARGAS.get(fase, (0, 0))
            procs = [ctx.Process(target=_trabajador, args=(a.modelo, hilos, fase, i, hasta,
                                                           str(salida / f"inf-{fase}-{i}.csv")))
                     for i in range(n_procs)]
            for i, p in enumerate(procs):
                if i and a.escalonar_ms:
                    time.sleep(a.escalonar_ms / 1000)
                p.start()
            print(f"{datetime.now():%H:%M:%S} fase {fase}: {minutos:g} min, {len(procs)} proceso(s)", flush=True)
            _telemetria(fase, hasta, wt, ft, a.intervalo)
            ft.flush()
            for p in procs:
                p.join()

    inferencias = []
    for parcial in sorted(salida.glob("inf-*.csv")):
        inferencias += _leer_csv(parcial, ("t", "fase", "proceso", "ms"))
    inferencias.sort(key=lambda r: r["t"])
    with open(salida / "inferencias.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "fase", "proceso", "ms"])
        for r in inferencias:
            w.writerow([f'{r["t"]:.3f}', r["fase"], r["proceso"], f'{r["ms"]:.3f}'])
    for parcial in salida.glob("inf-*.csv"):
        parcial.unlink()
    telemetria = _leer_csv(salida / "telemetria.csv", ("t", "fase", "temperatura_c", "frecuencia_mhz", "throttled", "reloj_real_mhz"))

    resumen = {"salud_final": sysinfo.health_snapshot(), "fases": resumir(inferencias, telemetria)}
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, default=str))
    (salida / "TERMINADO").write_text(datetime.now(timezone.utc).isoformat())
    print(f"listo: {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
