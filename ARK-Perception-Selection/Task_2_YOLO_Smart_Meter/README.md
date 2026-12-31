# Task 2: YOLO Smart Meter Reading on the Edge

## Contents
- `Phase_0/phase0_foundations.md` — Finalized Phase 0 write-up (CNNs, transfer learning, INT8 quantization, LiteRT / edge runtimes).
- `dataset/data.yaml` — Original 15-class configuration (`0–9`, `.`, `A`, `V`, `U`, `-`).
- `dataset/data_hybrid.yaml` — Separate 3-class hybrid configuration (`0: display`, `1: segment`, `2: dot`). Original labels are preserved untouched.
- `training/ARK_Smart_Meter_YOLO_Training_and_INT8_Export.ipynb` — Ready-to-run Google Colab (T4 GPU) notebook for YOLOv8n fine-tuning, evaluation, and `model.export(format='tflite', int8=True)`.
- `inference/hybrid_meter_reader.py` — Hybrid pipeline using `ai_edge_litert.interpreter as litert`, exact PDF thresholds, classical 7-segment decoder, and `TM_CCOEFF_NORMED` bump detection / auto-recovery.
- `architecture/phase3_architecture.md` — Finalized Phase 3 systems architecture document.
- `results/phase3_vm_benchmark.json` — Measured VM-CPU benchmark & bump-recovery verification.

## Verified Dataset Stats (Phase 1)
- **Split**: 48 train / 12 val images (`1280×720` RGB `.jpg`, 0 corrupted, 0 missing/orphan labels).
- **Bounding boxes**: 149 train / 38 val (**187 total**).
- **Key gap**: Class `12 ('V')` has 0 samples; classes `11 ('A')`, `13 ('U')`, and `14 ('-')` have 0 validation samples.

## How to Run
1. **Phase 2 (Training & INT8 Export)**: Open `training/ARK_Smart_Meter_YOLO_Training_and_INT8_Export.ipynb` in Google Colab (T4 GPU), upload the dataset zip, and run all cells.
2. **Phase 3 (Hybrid Pipeline Benchmark)**:
   ```bash
   python3 inference/hybrid_meter_reader.py
   ```
   *(Measured locally on Intel Xeon VM CPU, NOT on a Raspberry Pi.)*
