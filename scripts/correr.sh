#!/bin/bash
# Corrida completa Arm vs ONNX Runtime en la Pi 5 (5 dic 2026). Deja FIN al terminar.
cd ~/arm-yolo26
API=~/arm-yolo26/repo/yolo26-raspberry-pi-5/src/runtime/api/python
export PYTHONPATH=$HOME/arm-yolo26/sin_cv2:$API:$HOME/arm-yolo26:$HOME/edgeLab/python/edgeLabService/src
P=~/edgeLab/python/edgeLabService/.venv/bin/python3
temp() { vcgencmd measure_temp | tr -dc "0-9." ; }
enfriar() { # espera hasta $1 °C, máximo $2 s
  local t0=$(date +%s); while awk -v t="$(temp)" -v m="$1" "BEGIN{exit !(t>m)}" && (( $(date +%s) - t0 < $2 )); do sleep 10; done
  echo "$(date -Is) enfriado a $(temp) °C"; }
echo "$(date -Is) inicio, $(temp) °C, $(vcgencmd get_throttled)"
$P -c "import onnxruntime,numpy;print(\"onnxruntime\",onnxruntime.__version__,\"numpy\",numpy.__version__)"
# 1) latencia pura, alternando para que la temperatura no favorezca a ninguno
for r in a b; do for rt in ort arm; do enfriar 52 600; $P latencia.py $rt --n 500 --etiqueta r1$r; done; done
# 2) sostenida, mismas fases que la publicada del 7 oct (reposo 2, normal 30, enfriamiento 10, cuatro 30)
enfriar 52 900; $P sostenida_arm.py --modelo arm --salida sostenida/arm
enfriar 52 900; $P sostenida_arm.py --modelo $HOME/edgeLab/lab/artifacts/yolo26n.onnx --salida sostenida/ort
echo "$(date -Is) fin, $(temp) °C, $(vcgencmd get_throttled)"
touch FIN
