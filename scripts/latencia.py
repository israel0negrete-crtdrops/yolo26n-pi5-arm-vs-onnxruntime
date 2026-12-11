"""Latencia pura de inferencia, al estilo de la Round 1: 20 de calentamiento
(descartadas) y N medidas, recorriendo las 12 imágenes del corpus. Sólo se
cronometra la llamada al runtime (sin preproceso ni posproceso).

    python latencia.py ort|arm --n 500 --etiqueta r1
Escribe latencia-<runtime>-<etiqueta>.csv y, la primera vez, salidas-<runtime>.npz."""
import argparse, csv, json, time
import numpy as np
from comun import BASE, sesion, salud

ap = argparse.ArgumentParser()
ap.add_argument("runtime", choices=["ort", "arm"])
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--calentamiento", type=int, default=20)
ap.add_argument("--etiqueta", default="r1")
a = ap.parse_args()

X = np.load(BASE / "tensores.npy")
f = sesion(a.runtime)
antes = salud()
salidas = [np.array(f(X[i:i + 1]), copy=True) for i in range(len(X))]   # una pasada: salidas para el acuerdo
for i in range(a.calentamiento):
    f(X[i % len(X)][None])
filas = []
for i in range(a.n):
    x = X[i % len(X)][None]
    t0 = time.perf_counter()
    f(x)
    filas.append((i, i % len(X), (time.perf_counter() - t0) * 1000))
despues = salud()
ruta = BASE / f"latencia-{a.runtime}-{a.etiqueta}.csv"
with open(ruta, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["i", "imagen", "ms"]); w.writerows((i, im, f"{ms:.3f}") for i, im, ms in filas)
ms = np.array([r[2] for r in filas])
res = {"runtime": a.runtime, "etiqueta": a.etiqueta, "n": a.n, "calentamiento": a.calentamiento,
       "media": ms.mean(), "p50": np.percentile(ms, 50), "p95": np.percentile(ms, 95),
       "p99": np.percentile(ms, 99), "max": ms.max(), "min": ms.min(), "antes": antes, "despues": despues}
json.dump(res, open(BASE / f"latencia-{a.runtime}-{a.etiqueta}.json", "w"), indent=1, default=float)
npz = BASE / f"salidas-{a.runtime}.npz"
if not npz.exists():
    np.savez(npz, *salidas)
print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()}, default=float))
