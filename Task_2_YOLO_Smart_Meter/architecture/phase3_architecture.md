# Phase 3: Real-World Systems Engineering — Hybrid Edge Architecture

## 1. Full-Frame YOLO Bottleneck

Processing each frame with a full convolutional neural network (CNN)-based object detector requires many floating-point calculations. Full-frame YOLO processing on a Raspberry Pi CPU only achieves ~1–2 FPS (as shown in the PDF), well below the target of 30 FPS. However, the camera in this setup is mounted on a stand and looks at a fixed meter — so the location of the meter display does not change greatly from frame to frame. Almost all of the Raspberry Pi's CPU resources are consumed by re-processing the full $1280 \times 720$ frame 30 times per second.

## 2. Separating "Localise" and "Read"

To decouple localization from reading, the pipeline splits work into two speeds:

- **Slow Path — Sparse YOLO/LiteRT "lock-on"**: Only run the `ai_edge_litert` model (at system startup and/or when "lock" is lost) to determine the location of the meter display (`CLASS_NAMES = {0: 'display', 1: 'segment', 2: 'dot'}` with detection thresholds of `0.25`, `0.30`, and `0.10`, and `NMS_THRESHOLD = 0.30`).
- **Fast Path — Classical computer vision "reading" of meter segments**: After locking on to the meter display, only process a sub-region of the image (the display) using low-cost image processing techniques (greyscale and HSV colour thresholding and analysis of the relative fill level of the 7 `'a'` to `'g'` meter segment regions — mapped using a conventional 7-segment truth table for digits `0–9`, `'-'`, `'U'`, and `'A'`). Processing a small region of an image consumes several orders of magnitude less processing power than performing a forward pass of a CNN.

## 3. Relabelling Strategy

The initial dataset contains 15 classes (digits `0–9`, `'.'`, `'A'`, `'V'`, `'U'`, and `'-'`), and therefore YOLO must determine both the location and value of each character on each frame — leading to highly under-represented classes such as `'V'` (0 samples) and `'A'`, `'U'`, and `'-'` (0 validation samples). Relabelling data to 3 classes (`display`, `segment`, and `dot`) and storing these in a separate `data_hybrid.yaml` file (while keeping a backup copy of the original 15-class labelled data) enables YOLO to concentrate solely on reliable physical geometry of the meter. However, YOLO no longer provides information regarding the character value, so a separate rules-based 7-segment decoder is required.

## 4. Detecting and Recovering from Camera Disturbance

The fixed display Region of Interest (ROI) assumption may be invalidated if somebody knocks the camera's tripod. For each fast-processed frame, `check_lock_health()` determines the normalised cross-correlation (`cv2.TM_CCOEFF_NORMED`) between the currently processed sub-region (ROI) and a previously stored template. Testing with `frame_0000.jpg` and `frame_0054.jpg` showed that an unaltered frame achieved a cross-correlation value of **1.0000**, whilst a frame with a simulated `40 × 25 px` displacement achieved values of **0.0971** and **0.5093** — both below `0.70` — so lock was automatically lost and fresh YOLO processing was initiated to re-localise the meter.

## 5. Important Hardware Note

The sub-millisecond to few-millisecond locked-loop times described above were obtained using an Intel Xeon CPU (in a VM) rather than a Raspberry Pi device. Whilst the processing disparity supports the hybrid approach, verified 30 FPS operation on a Raspberry Pi will require testing (using the exported INT8 `.tflite` model) on actual Raspberry Pi hardware.
