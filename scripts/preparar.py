"""Convierte las 12 imágenes del corpus de la Round 1 en tensores de entrada
(letterbox a 640 con relleno 114, BGR→RGB, /255, NCHW), con el letterbox de la
propia API de Arm, para que los dos runtimes reciban exactamente los mismos bytes.
Se corre con el entorno de los ejemplos de Arm (tiene OpenCV)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from arm_yolo26n.detector import _letterbox

corpus = sorted((Path.home() / "edgeLab/lab/corpus").glob("*.jpg"))
tens, meta = [], []
for p in corpus:
    img = cv2.imread(str(p))
    lb = _letterbox(img, (640, 640))
    t = lb[..., ::-1].transpose(2, 0, 1).astype(np.float32) / np.float32(255.0)
    tens.append(t)
    meta.append({"archivo": p.name, "forma_original": list(img.shape)})
x = np.ascontiguousarray(np.stack(tens))
np.save(Path.home() / "arm-yolo26/tensores.npy", x)
json.dump(meta, open(Path.home() / "arm-yolo26/tensores.json", "w"), indent=1)
print(x.shape, x.dtype, len(meta), "imágenes")
