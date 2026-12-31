# Task 3: Optical Flow — Tracking, Collision Prediction & Feature Mapping

## 1. Optical Flow (From-Scratch Sparse Lucas-Kanade)

Lucas-Kanade assumes that a region centred on pixel $(x, y)$ maintains approximately the same intensity following displacement $(u, v)$ between consecutive frames:

$$I(x, y, t) = I(x + u, y + v, t + 1)$$

A first-order Taylor series expansion (ignoring higher-order terms) produces:

$$I_x u + I_y v + I_t = 0$$

There are two unknowns ($u$ and $v$) per pixel — the **aperture problem**. Lucas-Kanade assumes that all pixels within a $W \times W$ window have identical $(u, v)$ and so produces an over-determined system of equations ($A\mathbf{d} = \mathbf{b}$), which is then solved using least squares to determine $(u, v)$:

$$\begin{bmatrix} \sum I_x^2 & \sum I_x I_y \\ \sum I_x I_y & \sum I_y^2 \end{bmatrix} \begin{bmatrix} u \\ v \end{bmatrix} = -\begin{bmatrix} \sum I_x I_t \\ \sum I_y I_t \end{bmatrix}$$

I smoothed successive grey-scale frames (using a $5 \times 5$ Gaussian kernel) and calculated $I_x$ and $I_y$ (scaled $3 \times 3$ Sobel derivatives `/8.0`) and $I_t$ ($I_{t+1} - I_t$) for each pixel. I then determined the minimum eigenvalue of the $2 \times 2$ matrix (structure tensor) ($\lambda_{\min} \ge 0.01$) to exclude flat and edge-like regions. Finally, I solved the above system of equations using `np.linalg.solve` *(note: neither `cv2.calcOpticalFlowPyrLK` nor any built-in optical flow function was used)*.

## 2. Parameters

- **Scene**: Frames 160–221 (62 frames of a wide-angle view of "running across water" — automatically identified using mean-absolute-difference scene-cut detection prior to a close-up view at frame 223).
- **Window size**: $15 \times 15$ pixels — large enough to capture adequate information from the small running figures, whilst avoiding excessive blurring of their movement relative to water.
- **Conditioning & outlier rejection**: $\lambda_{\min} \ge 0.01$ and maximum optical flow of $40\text{ px/frame}$.

## 3. Results & Tracking

Lucas-Kanade successfully solved **8,083 out of 8,085 points (99.98%)**. Mean LK optical flow vectors within Subject 1's (Sasuke — left-hand side) area were **$(+1.592, -0.651)\text{ px/frame}$** (160 points) and within Subject 2's (Naruto — right-hand side) area were **$(-1.360, -0.614)\text{ px/frame}$** (74 points).

**Individual subject tracking**: Subjects were automatically identified within the "water horizon" area (excluding $x < 92$ and $x > 756$ where there are black vertical letterbox bars) — **57** and **56** frames were tracked for Subjects 1 and 2 respectively.

## 4. Linear Modelling & Collision Prediction

I modelled both subjects' positions as functions of time $(x(t), y(t))$ assuming constant velocities. The results were:
- **Subject 1**: $(+2.433, +0.280)\text{ px/frame}$ — moving to the right.
- **Subject 2**: $(-1.708, +0.382)\text{ px/frame}$ — moving to the left.

The predicted point of closest approach was at **$(475.2, 335.7)\text{ px}$** for extrapolated frame **$\approx 316.8$**, with the two trajectories passing only **$12.49\text{ px}$** apart (the geometric intersection of lines was at $(512.1, 333.7)$).

## 5. ORB Feature Mapping

For frames **185** and **205** of the same "running across water" wide-angle view (see `feature_mapping.py`), I identified and extracted ORB features (`nfeatures=600` — 600 features at frame 185 and 590 at frame 205) and their corresponding binary descriptors. I then performed Brute-force Hamming matching (with `k=2`) and applied Lowe's ratio test ($d_1 < 0.75\,d_2$) to identify good matches (**177 matches** — median Hamming distance **26.0**). These good matches allowed automatic identification of both the cliff-top and far-away mountain tops as the camera zoomed in.

## 6. Problems & Limitations

- **Large movements / zooming**: Single-scale Lucas-Kanade assumes that displacements between consecutive frames are small. However, between frames 160 and 221 the camera gradually zooms in (top half MAD = 33.77), and consequently background "zoom" optical flow and a small change in scale occur.
- **Centroid displacement**: Occasionally, white splashes behind the runners' heels cause the frame-difference-based centroid to move slightly backwards and downwards. As a result, the predicted point of closest approach is slightly below the runners' feet on the last frame.
- **Scene cut prior to linear impact**: As the video switches to a close-up view of a clash at frame 223, linear modelling (assuming constant velocity) predicts closest approach at $\approx$ frame 316.8 — outside the wide-angle view.

---

## Generated Outputs
- `outputs/lucas_kanade_flow.mp4` & `outputs/lucas_kanade_flow.gif`
- `plots/trajectories_collision.png`
- `outputs/collision_prediction_frame.png`
- `outputs/feature_mapping.png`
- `outputs/results_summary.json` & `outputs/feature_mapping_stats.json`
