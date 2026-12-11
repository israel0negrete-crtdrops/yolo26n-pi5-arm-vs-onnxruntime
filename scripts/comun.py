"""Rutas y sesiones compartidas por los scripts de la comparación Arm vs ONNX Runtime."""
from __future__ import annotations
import subprocess
from pathlib import Path

BASE = Path.home() / "arm-yolo26"
ARM_DIR = BASE / "repo" / "yolo26-raspberry-pi-5"
ARM_RUNTIME = ARM_DIR / "dist/runtime/lib/libarm-yolo26n.so.0"
ARM_MODELO = ARM_DIR / "dist/models/yolo26n-640"
ONNX = Path.home() / "edgeLab/lab/artifacts/yolo26n.onnx"   # sha256 843640bc… (Round 1)


def sesion(runtime: str, hilos: int = 0):
    """Devuelve una función f(x) -> salida cruda, para 'ort' o 'arm'.
    ORT con hilos=0 deja que ONNX Runtime elija (como la fase «normal» y la Round 1).
    El runtime de Arm tiene un grupo fijo de 4 hilos: no se puede cambiar."""
    if runtime == "ort":
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = hilos
        s = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
        nombre = s.get_inputs()[0].name
        return lambda x: s.run(None, {nombre: x})[0]
    if runtime == "arm":
        from arm_yolo26n import Yolo26nTensorSession
        s = Yolo26nTensorSession(runtime=ARM_RUNTIME, model=ARM_MODELO)
        return s.execute
    raise ValueError(runtime)


def salud() -> dict:
    def v(*a):
        try:
            return subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"
    return {"temp": v("measure_temp"), "throttled": v("get_throttled"),
            "arm_clock": v("measure_clock", "arm")}
