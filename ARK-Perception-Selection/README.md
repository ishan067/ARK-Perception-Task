# ARK Aerial Robotics — Perception Team Selection Task (2026–2027)

Complete, reproducible submission repository covering Tasks 1, 2, and 3 (the Bonus SITL task was explicitly skipped).

## Repository Layout
```
ARK-Perception-Selection/
├── README.md
├── .gitignore
├── Task_1_ResNet/
│   ├── README.md
│   ├── resnet_summary.md
│   └── residualBlock.pdf
├── Task_2_YOLO_Smart_Meter/
│   ├── README.md
│   ├── Phase_0/phase0_foundations.md
│   ├── dataset/data.yaml & data_hybrid.yaml
│   ├── training/ARK_Smart_Meter_YOLO_Training_and_INT8_Export.ipynb
│   ├── models/best.pt & best_int8.tflite
│   ├── inference/hybrid_meter_reader.py
│   ├── architecture/phase3_architecture.md
│   └── results/phase3_vm_benchmark.json
├── Task_3_Optical_Flow/
│   ├── README.md
│   ├── lucas_kanade.py                # From-scratch LK (NO cv2.calcOpticalFlowPyrLK)
│   ├── feature_mapping.py             # ORB + BF Hamming + Lowe ratio test
│   ├── outputs/                       # GIF, MP4, collision frame, feature map, JSON stats
│   └── plots/trajectories_collision.png
└── Documentation/
    ├── report/main.tex & & ARK_Perception_Task_Report.pdf               # Overleaf-ready LaTeX report
    └── figures/
```

## Status Summary
- **Task 1 — ResNet Reading Task**: `COMPLETED AND VERIFIED` (authored summary + hand-drawn diagram).
- **Task 2 — YOLO Smart Meter Reading on the Edge**:
  - Phase 0 (Foundations): `COMPLETED AND VERIFIED`
  - Phase 1 (Dataset & `data.yaml`): `COMPLETED AND VERIFIED`
  - Phase 2 (Training & INT8 TFLite Export): `COMPLETED AND VERIFIED` (`best.pt`: 6.189 MB, `best_int8.tflite`: 3.436 MB, -44.48%, Precision 0.8278, Recall 0.9848, mAP50 1.0000, mAP50-95 0.7858)
  - Phase 3 (Hybrid Architecture & Recovery): `COMPLETED AND VERIFIED` (benchmarked on VM CPU; real Raspberry Pi FPS pending hardware test)
- **Task 3 — Optical Flow & Feature Mapping**: `COMPLETED AND VERIFIED` (from-scratch Lucas-Kanade, 8,083/8,085 tracks, trajectory plots, collision prediction, ORB feature mapping).

## Quick Reproducibility
```bash
# Task 2 Phase 3 hybrid benchmark (VM CPU)
cd Task_2_YOLO_Smart_Meter && python3 inference/hybrid_meter_reader.py

# Task 3 from-scratch Lucas-Kanade & ORB feature mapping (place Optical Flow Task.mp4 in videos/)
cd ../Task_3_Optical_Flow && python3 lucas_kanade.py && python3 feature_mapping.py
```

## Dependencies
- Local Python 3.11: `numpy`, `opencv-python`, `matplotlib`, `scipy`, `pillow`, `imageio`
- Google Colab (Phase 2 only): `ultralytics`, `ai-edge-litert`
