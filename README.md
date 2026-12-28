# YOLO26n on a Raspberry Pi 5: Arm's yolo26-raspberry-pi-5 runtime against ONNX Runtime

Scripts and raw data from runs on 5 December 2026 on one Raspberry Pi 5. The same board and the same YOLO26n model were measured with two runtimes:

- Arm's open-source runtime, [arm/Optimized-Runtimes `yolo26-raspberry-pi-5`](https://github.com/arm/Optimized-Runtimes) (Apache-2.0);
- ONNX Runtime on the CPU.

Three tests were run:
- single-process latency;
- detection agreement between the two runtimes on 12 images;
- a sustained test of 72 minutes, long enough for the board to reach its soft temperature limit.

The earlier measurement of YOLO26n with ONNX Runtime on this board, and what the throttling looks like, is in the note [The throttling your system does not show you](https://crtdrops.mx/notas/the-throttling-you-do-not-see.html).

This is an independent measurement, not affiliated with Arm. It covers one board, with one run of each sustained configuration and two of each latency run. ONNX Runtime was run with its default CPU execution provider and default session options, on the FP32 model; other execution providers and quantized models were not tried. The code comments and the column values are in Spanish, so there is a glossary at the end.

## Results

**Latency, single process.** 500 timed calls after 20 warm-up calls, over the 12 images. Each run started with the board at 51.6 to 53.8 °C, and `throttled` was 0x0 before and after every run. The runs alternated: ONNX Runtime, Arm, ONNX Runtime, Arm.

| Runtime | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|
| Arm runtime, run a / run b | 37.4 / 37.3 | 37.6 / 37.4 | 37.8 / 37.8 |
| ONNX Runtime, run a / run b | 125.7 / 124.3 | 132.9 / 127.6 | 155.1 / 133.7 |

**Detection agreement** at confidence 0.25, over the 12 images:
- ONNX Runtime found 59 detections and the Arm runtime 58.
- 56 detections were matched by class at IoU ≥ 0.5, with a mean IoU of 0.96.
- The mean confidence difference was 0.045 and the largest was 0.22.
- Per image detail is in `results/acuerdo.json`.

**Sustained throughput**, in inferences per second over 30 minutes (from `results/tabla_sostenida.txt`):

| Phase | Arm runtime | ONNX Runtime |
|---|---|---|
| `normal`, one process | 25.0 | 7.5 |
| `cuatro`, four processes at once | 21.1 | 6.8 |

With one process, both runtimes reached the soft temperature limit within 5 to 10 minutes (the 0x8 flag first appeared at 81.2 °C in both runs) and then stayed at about 85 °C. Over the 30 minutes, the Arm runtime went from 26.0 inferences/s in the first 5-minute window to 24.2 in the last, and ONNX Runtime from 7.7 to 7.3.

With four processes, the Arm runtime's total throughput was lower than with one process (21.1 against 25.0). It was already lower in the first 5-minute window (21.9 against 26.0 with one process), before any throttling. Each process brings the runtime's fixed pool of 4 workers, so the board ran 16 worker threads on 4 cores. That may explain the drop; fewer workers per process were not tested.

ONNX Runtime with four single-threaded processes (4 threads in total) stayed at 6.7 to 6.8 in every window; its soft-limit flag appeared only from the third window on.

## Setup

- **Board:** Raspberry Pi 5 Model B Rev 1.1, 8 GB.
  - OS: Debian 13 (trixie), kernel 6.18.50+rpt-rpi-2712.
  - Firmware: 2025/06/13 (5855b10b).
  - CPU governor: `ondemand`.
  - The cooler is the one already on the lab board; its exact model is not known.
- **Arm runtime:** `yolo26-raspberry-pi-5`.
  - Repo pinned at commit a1ae3ebe6eecc3997860630f707f08a4a49a3a5d.
  - Runtime 0.1.0 from its Releases (arm-yolo26n-0.1.0-rpi5-trixie-arm64), checked against its .sha256.
  - Model converted at 640 with the repo's converter from yolo26n.pt (SHA-256 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef), the same file the repo's Makefile pins.
- **ONNX Runtime:** 1.30.0, CPUExecutionProvider.
  - The model is yolo26n.onnx, exported from that same .pt (SHA-256 843640bc7ae797dfbf3d9828ced4bfce393a78949b6ed282a0db874f64ef2680).
  - Opset 17, input `images` [1,3,640,640], FP32.
  - Output `output0` [1,300,6] (the end-to-end one-to-one head).
- **Python environment (one for both runtimes):** Python 3.13.5, numpy 2.5.3, psutil 7.2.2.
  - The Arm runtime's Python API was loaded from `src/runtime/api/python` via PYTHONPATH.
  - `scripts/sin_cv2/cv2.py` is put first on the path, so `import arm_yolo26n` does not need OpenCV. It is an empty stub that fails loudly if anything actually calls cv2.

## What each script does

All scripts expect the layout used on the board:
- `~/arm-yolo26` holds the scripts and the repo under `repo/yolo26-raspberry-pi-5`.
- The ONNX file is at `~/edgeLab/lab/artifacts/yolo26n.onnx`.
- The 12 images are read from `~/edgeLab/lab/corpus/*.jpg`.

The paths are set in `comun.py`, `preparar.py` and `correr.sh`; adjust them for another layout.

| Script | Purpose |
|---|---|
| `correr.sh` | Runs the latency and sustained tests, in order. Before each step it waits until the board is at 52 °C or a timeout passes: 10 min before latency runs, 15 min before sustained runs. `P` is the Python environment described above. |
| `preparar.py` | Letterboxes the 12 images to 640 with the Arm repo's `_letterbox`, in the repo's examples venv (the one that has OpenCV). Writes `tensores.npy` and `tensores.json`. |
| `comun.py` | Paths, plus a session factory for `ort` or `arm`. |
| `latencia.py` | Single-process latency: 20 warm-up calls (discarded), then N timed calls cycling through the 12 tensors. Only the runtime call is timed. The first time it also saves the raw outputs (`salidas-<runtime>.npz`) for `acuerdo.py`. |
| `acuerdo.py` | Detection agreement between the two runtimes. Takes ONNX Runtime's end-to-end output above conf 0.25, and the Arm runtime's raw output through the repo's own `_non_max_suppression` (conf 0.25, IoU 0.45). Pairs are matched by class at IoU ≥ 0.5, highest confidence first. |
| `sostenida_arm.py` | The sustained test. Runs inference continuously by phases. Logs every inference, and once a second the temperature, the reported frequency, the throttling flags and the firmware ARM clock. |
| `pi_health.py` | Standalone version of the health functions `sostenida_arm.py` used from the lab's own code. Same names and same snapshot keys. On a Raspberry Pi (with `vcgencmd`) it gives the same readings. Off the Pi, its temperature fallback takes the hottest thermal zone without filtering by type. The import line in `sostenida_arm.py` is the only change from the file that ran on 5 December. |
| `tabla_sost.py` | Builds `results/tabla_sostenida.txt` from the two sustained runs, in 5-minute windows. Run it from `results/`: `python ../scripts/tabla_sost.py > tabla_sostenida.txt`. It takes the first folder it finds under `sostenida/arm/` and `sostenida/ort/`, so a new run should go elsewhere. |

`preparar.py` and `acuerdo.py` were run by hand just before `correr.sh`. `acuerdo.py` used raw outputs from one pass over the 12 tensors with each runtime, made right before `correr.sh`. `latencia.py` only writes `salidas-<runtime>.npz` if the file does not exist, so it kept those. To rebuild them, run `latencia.py` once per runtime, then `acuerdo.py`.

### Sustained test phases (`parametros.json`)

| Phase | Duration | What runs |
|---|---|---|
| `reposo` | 2 min | Idle, for the starting temperature. |
| `normal` | 30 min | **One process.** The Arm runtime uses its fixed 4-worker pool. ONNX Runtime uses its default thread count (`intra_op_num_threads = 0`). |
| `enfriamiento` | 10 min | Idle again. |
| `cuatro` | 30 min | **Four processes at once.** With `--modelo arm`, each process has the runtime's fixed 4-worker pool, so 16 threads on 4 cores. With the ONNX file, each process is set to 1 thread. |

Two more things about the sustained test:
- It uses **one random input tensor with a fixed seed** (numpy `default_rng(0)`), not the 12 images. Speed does not depend on the values.
- The latency and agreement tests use the 12 images.

### Rerunning the sustained test

You need:
- the Arm repo built (`make example-video` or the converter), so that `dist/runtime` and `dist/models/yolo26n-640` exist;
- the scripts in `~/arm-yolo26`;
- numpy and psutil installed.

```
cd ~/arm-yolo26
export PYTHONPATH=$HOME/arm-yolo26/sin_cv2:$HOME/arm-yolo26/repo/yolo26-raspberry-pi-5/src/runtime/api/python:$HOME/arm-yolo26
python3 sostenida_arm.py --modelo arm --fases reposo:2,normal:30,enfriamiento:10,cuatro:30 --salida runs/arm
```

For ONNX Runtime, install onnxruntime (1.30.0 was used) and pass the .onnx path: `--modelo ~/edgeLab/lab/artifacts/yolo26n.onnx`. `--fases reposo:2,cuatro:30` runs the four-process phase alone. Throughput is the number of rows of a phase in `inferencias.csv` divided by its duration in seconds.

## Files

```
results/
  latencia-{arm,ort}-r1{a,b}.csv   i, imagen (tensor index 0-11), ms: 500 timed calls each
  latencia-{arm,ort}-r1{a,b}.json  summary of each run: mean, p50/p95/p99, max, min; temperature,
                                   throttled and ARM clock before and after
  acuerdo.json                     detection agreement, in total and per image
  tensores.json                    the 12 images and their original shapes
  correr.log                       the run log (times are UTC-6)
  01-example-video.log             output of the Arm repo's `make example-video`
  tabla_sostenida.txt              5-minute windows of both sustained runs
  sostenida/arm/lab-pi5-20261205T181434Z/   sustained run, Arm runtime
  sostenida/ort/lab-pi5-20261205T194138Z/   sustained run, ONNX Runtime
    inferencias.csv   t (Unix time), fase, proceso, ms: every inference
    telemetria.csv    about one row per second, no header:
                      t, fase, temperatura_c, frecuencia_mhz, throttled, reloj_real_mhz
    parametros.json   phases, interval, board and health at start
    resumen.json      per phase and per 5-minute window, and health at the end
SHA256SUMS            checksums of every file under results/ and scripts/
                      (check with `sha256sum -c SHA256SUMS` from the repository root)
```

Notes on these files:
- `lab-pi5` is the board's host name.
- In `telemetria.csv`, `frecuencia_mhz` is what the OS reports. `reloj_real_mhz` is `vcgencmd measure_clock arm`, which is the one that shows the throttling.
- `throttled` is the raw `vcgencmd get_throttled` value.
  - The low bits are the current state: 0x8 soft temperature limit active, 0x2 ARM frequency capped, 0x4 throttled.
  - The high bits (0x10000–0x80000) are the same flags "since boot", and they stay set until a reboot.
  - That is why the Arm run shows 0xe0000 from the start of `cuatro`, and the ONNX Runtime run from its first second. Neither means throttling at that moment.
- The `freno` field in `resumen.json` is true whenever `throttled` is not 0x0, so it also counts those since-boot bits. To see when throttling actually happened, use the low bits in `telemetria.csv`, or the %suave / %tope / %freno columns of `tabla_sostenida.txt` (share of telemetry rows with 0x8 / 0x2 / 0x4 set).
- `resumen.json` and `tabla_sostenida.txt` cut the 5-minute windows slightly differently (first telemetry row against first inference of the phase), so their counts differ by a few inferences. The numbers above come from `tabla_sostenida.txt`.

## Not included

These are not included because they are large or can be rebuilt:
- the 12 input images (COCO val2017, the IDs in `tensores.json`);
- `tensores.npy` (59 MB);
- the raw outputs `salidas-*.npz` (34 MB for Arm);
- the Arm repo and runtime, which are available from Arm under Apache-2.0.

`preparar.py` and `latencia.py` rebuild the tensors and the raw outputs.

## Glossary

| Spanish | English |
|---|---|
| reposo / normal / enfriamiento / cuatro | idle / one process / cool-down / four processes |
| fase, proceso, ventana | phase, process, window |
| inferencias, telemetría, resumen | inferences, telemetry, summary |
| temperatura, frecuencia, reloj real | temperature, frequency, real (firmware) clock |
| freno, tope, suave | throttling, cap, soft limit |
| imagen, umbral, emparejadas, solo_ort / solo_arm | image, threshold, matched, only in ORT / only in Arm |
| salud, antes, después | health, before, after |
| Round 1 | the author's earlier ONNX Runtime benchmark on this board and on an Intel N100 ([data](https://crtdrops.mx/datos/round1/)) |
| la publicada del 7 oct | the sustained ONNX Runtime run of 7 October 2026, published in the note linked above |
| `edge_lab` | the lab's own code, not included; `pi_health.py` stands in for the part the sustained test used |

## License

The scripts and the data in this repository are under the MIT License (see `LICENSE`). The Arm runtime is not included and keeps its own license.

## Change of December 27, 2026

The lab hostname and the home directory of the lab user were replaced with generic ones (`lab-pi5`, `/home/lab`) in the logs, the parameter files and the folder names, and `SHA256SUMS` was regenerated for the four files that changed. No measurement was touched.
