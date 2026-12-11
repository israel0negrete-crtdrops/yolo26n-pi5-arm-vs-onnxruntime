"""¿Detectan lo mismo? Compara, imagen por imagen y en coordenadas de la entrada
de 640, las detecciones de ONNX Runtime (salida end-to-end [300, 6]:
x1, y1, x2, y2, confianza, clase) con las del runtime de Arm (salida cruda
[84, 8400] + la supresión de no máximos de su propia API, confianza 0.25 e IoU 0.45).
Empareja por clase con IoU ≥ 0.5, de mayor a menor confianza."""
import json
import numpy as np
from arm_yolo26n.detector import _non_max_suppression
from comun import BASE

CONF, IOU_NMS, IOU_PAR = 0.25, 0.45, 0.5
meta = json.load(open(BASE / "tensores.json"))
o = np.load(BASE / "salidas-ort.npz"); r = np.load(BASE / "salidas-arm.npz")

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0

tot = {"ort": 0, "arm": 0, "pares": 0, "ious": [], "dconf": []}
por_imagen = []
for k, m in enumerate(meta):
    do = o[f"arr_{k}"][0]; do = do[do[:, 4] > CONF]
    da = _non_max_suppression(r[f"arr_{k}"][0], confidence=CONF, iou=IOU_NMS, max_detections=300, multi_label=False)
    usados, pares = set(), []
    for a in sorted(do, key=lambda d: -d[4]):
        mejor, j = 0.0, None
        for jj, b in enumerate(da):
            if jj in usados or int(b[5]) != int(a[5]):
                continue
            v = iou(a, b)
            if v > mejor:
                mejor, j = v, jj
        if j is not None and mejor >= IOU_PAR:
            usados.add(j); pares.append((mejor, abs(float(a[4]) - float(da[j][4]))))
    tot["ort"] += len(do); tot["arm"] += len(da); tot["pares"] += len(pares)
    tot["ious"] += [p[0] for p in pares]; tot["dconf"] += [p[1] for p in pares]
    por_imagen.append({"imagen": m["archivo"], "ort": len(do), "arm": len(da), "pares": len(pares),
                       "solo_ort": len(do) - len(pares), "solo_arm": len(da) - len(pares)})
res = {"umbral_confianza": CONF, "iou_nms_arm": IOU_NMS, "iou_para_emparejar": IOU_PAR,
       "detecciones_ort": tot["ort"], "detecciones_arm": tot["arm"], "emparejadas": tot["pares"],
       "iou_medio": float(np.mean(tot["ious"])) if tot["ious"] else None,
       "iou_min": float(np.min(tot["ious"])) if tot["ious"] else None,
       "dif_confianza_media": float(np.mean(tot["dconf"])) if tot["dconf"] else None,
       "dif_confianza_max": float(np.max(tot["dconf"])) if tot["dconf"] else None,
       "por_imagen": por_imagen}
json.dump(res, open(BASE / "acuerdo.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "por_imagen"}, indent=1))
for p in por_imagen: print(p)
