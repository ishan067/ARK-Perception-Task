"""
From-Scratch Sparse Lucas-Kanade Optical Flow, Subject Trajectory Tracking,
and Linear Collision Prediction.

STRICT COMPLIANCE:
- Does NOT use cv2.calcOpticalFlowPyrLK or any built-in optical flow function.
- Uses only basic OpenCV I/O, Sobel derivatives, Gaussian smoothing, and
  cv2.goodFeaturesToTrack (explicitly allowed by the task PDF).
- Solves the 2x2 least-squares normal equations (A^T A) [u, v]^T = -A^T b
  manually using NumPy for every tracked feature window.
"""

import os
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio


def compute_spatial_temporal_gradients(prev_gray: np.ndarray, curr_gray: np.ndarray):
    """
    Compute spatial gradients (Ix, Iy) and temporal derivative (It)
    between two consecutive grayscale frames (float32).
    """
    prev_f = cv2.GaussianBlur(prev_gray.astype(np.float32), (5, 5), 1.0)
    curr_f = cv2.GaussianBlur(curr_gray.astype(np.float32), (5, 5), 1.0)

    # Central-difference-like Sobel derivatives scaled to pixel units (1/8)
    Ix = cv2.Sobel(prev_f, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(prev_f, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    It = curr_f - prev_f
    return Ix, Iy, It


def lucas_kanade_step(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    points: np.ndarray,
    win_size: int = 15,
    min_eig_thresh: float = 1e-2,
    max_flow: float = 40.0,
):
    """
    Estimate sparse optical flow (u, v) for each point in `points` (shape N x 2)
    from `prev_gray` to `curr_gray` using single-scale Lucas-Kanade least squares.

    For each point (x, y), over the local W x W window:
        [ sum(Ix^2)     sum(Ix*Iy) ] [ u ]   [ -sum(Ix*It) ]
        [ sum(Ix*Iy)    sum(Iy^2)  ] [ v ] = [ -sum(Iy*It) ]

    Returns:
        new_points: (N, 2) float32 array of updated coordinates
        flow_vecs:  (N, 2) float32 array of (u, v) displacements
        status:     (N,) uint8 array (1 = valid track, 0 = rejected)
    """
    assert win_size % 2 == 1, "win_size must be odd"
    half = win_size // 2
    h, w = prev_gray.shape

    Ix, Iy, It = compute_spatial_temporal_gradients(prev_gray, curr_gray)

    n = len(points)
    new_points = np.zeros((n, 2), dtype=np.float32)
    flow_vecs = np.zeros((n, 2), dtype=np.float32)
    status = np.zeros(n, dtype=np.uint8)

    for i, (px, py) in enumerate(points):
        cx, cy = int(round(float(px))), int(round(float(py)))

        if cx - half < 0 or cx + half >= w or cy - half < 0 or cy + half >= h:
            continue

        wx = Ix[cy - half : cy + half + 1, cx - half : cx + half + 1]
        wy = Iy[cy - half : cy + half + 1, cx - half : cx + half + 1]
        wt = It[cy - half : cy + half + 1, cx - half : cx + half + 1]

        sxx = float(np.sum(wx * wx))
        syy = float(np.sum(wy * wy))
        sxy = float(np.sum(wx * wy))
        sxt = float(np.sum(wx * wt))
        syt = float(np.sum(wy * wt))

        M = np.array([[sxx, sxy], [sxy, syy]], dtype=np.float64)
        rhs = np.array([-sxt, -syt], dtype=np.float64)

        eigvals = np.linalg.eigvalsh(M)
        if eigvals[0] < min_eig_thresh:
            continue

        try:
            uv = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            continue

        u, v = float(uv[0]), float(uv[1])
        if not np.isfinite(u) or not np.isfinite(v):
            continue
        if np.hypot(u, v) > max_flow:
            continue

        nx, ny = px + u, py + v
        if 0 <= nx < w and 0 <= ny < h:
            new_points[i] = [nx, ny]
            flow_vecs[i] = [u, v]
            status[i] = 1

    return new_points, flow_vecs, status


def detect_moving_subject_centroids(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    x_left: int = 92,
    x_right: int = 756,
):
    """
    Detect the two moving subjects (Sasuke on the left, Naruto on the right)
    inside the active frame (excluding vertical letterbox bars) near the
    water horizon. Uses frame differencing masked to moving pixels in the
    water band, splitting left/right of frame center.
    """
    # Dynamically detect the water horizon row (where bright water meets cliff)
    row_means = np.mean(curr_gray[:, 250:600], axis=1)
    hits = np.where(row_means[240:340] > 125)[0]
    horizon = int(hits[0] + 240) if len(hits) > 0 else 296
    y0 = max(0, horizon - 28)
    y1 = min(curr_gray.shape[0], horizon + 36)

    diff = cv2.absdiff(
        cv2.GaussianBlur(curr_gray, (5, 5), 0),
        cv2.GaussianBlur(prev_gray, (5, 5), 0),
    )
    band = diff[y0:y1, x_left:x_right]
    _, mask = cv2.threshold(band, 16, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    mid = (x_right - x_left) // 2

    def largest_blob(sub_mask, x_offset):
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(sub_mask)
        best = None
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 30:
                continue
            if best is None or area > best[0]:
                cx = float(centroids[lbl][0]) + x_offset
                cy = float(centroids[lbl][1]) + y0
                bx = int(stats[lbl, cv2.CC_STAT_LEFT]) + x_offset
                by = int(stats[lbl, cv2.CC_STAT_TOP]) + y0
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                best = (area, cx, cy, (bx, by, bw, bh))
        return best

    b_left = largest_blob(mask[:, :mid], x_left)
    b_right = largest_blob(mask[:, mid:], x_left + mid)
    return b_left, b_right, horizon


def fit_linear_trajectory(frames, xs, ys):
    """
    Fit constant-velocity linear models x(t) = a_x * t + b_x, y(t) = a_y * t + b_y.
    """
    t = np.asarray(frames, dtype=np.float64)
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    ax, bx = np.polyfit(t, x, 1)
    ay, by = np.polyfit(t, y, 1)
    return (ax, bx), (ay, by)


def predict_collision(fit1, fit2, t_start, t_max_future=120):
    """
    Compute closest-approach time t* that minimizes ||p1(t) - p2(t)||^2,
    the midpoint predicted collision location, and the 2D geometric line
    intersection point.
    """
    (ax1, bx1), (ay1, by1) = fit1
    (ax2, bx2), (ay2, by2) = fit2

    dvx, dvy = ax1 - ax2, ay1 - ay2
    dpx, dpy = bx1 - bx2, by1 - by2
    denom = dvx * dvx + dvy * dvy
    if denom < 1e-9:
        return None

    t_star = -(dpx * dvx + dpy * dvy) / denom
    p1 = (ax1 * t_star + bx1, ay1 * t_star + by1)
    p2 = (ax2 * t_star + bx2, ay2 * t_star + by2)
    min_dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
    mid = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)

    denom_line = ax1 * ay2 - ay1 * ax2
    if abs(denom_line) > 1e-6:
        s = ((bx2 - bx1) * ay2 - (by2 - by1) * ax2) / denom_line
        inter = (ax1 * s + bx1, ay1 * s + by1)
    else:
        inter = mid

    return {
        "t_star_frame": float(t_star),
        "p1_at_t_star": [float(p1[0]), float(p1[1])],
        "p2_at_t_star": [float(p2[0]), float(p2[1])],
        "closest_approach_px": min_dist,
        "collision_point_xy": [float(mid[0]), float(mid[1])],
        "geometric_line_intersection_xy": [float(inter[0]), float(inter[1])],
        "physically_plausible": bool(t_start <= t_star <= t_start + t_max_future and min_dist < 40.0),
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(base_dir, "videos", "Optical Flow Task.mp4")
    out_dir = os.path.join(base_dir, "outputs")
    plot_dir = os.path.join(base_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    # Wide-shot straight-line dash scene verified by scene-cut analysis
    start_frame = 160
    end_frame = 221
    win_size = 15

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames_bgr = []
    for fidx in range(start_frame, end_frame + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frm = cap.read()
        if ok:
            frames_bgr.append((fidx, frm))
    cap.release()

    first_idx, first_bgr = frames_bgr[0]
    last_idx, last_bgr = frames_bgr[-1]

    mp4_path = os.path.join(out_dir, "lucas_kanade_flow.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(mp4_path, fourcc, fps, (width, height))
    gif_frames = []

    subj1_traj = {"frames": [], "x": [], "y": []}  # Left subject (Sasuke)
    subj2_traj = {"frames": [], "x": [], "y": []}  # Right subject (Naruto)

    lk_vectors_s1 = []
    lk_vectors_s2 = []
    total_valid_tracks = 0
    total_candidate_pts = 0

    prev_gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
    trail = np.zeros_like(first_bgr)

    for k in range(1, len(frames_bgr)):
        fidx, curr_bgr = frames_bgr[k]
        curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

        b1, b2, horizon = detect_moving_subject_centroids(prev_gray, curr_gray)

        # Global corner features + dense seeds on each subject ROI
        pts = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=110, qualityLevel=0.015, minDistance=10, blockSize=7
        )
        extra_pts = []
        for blob in (b1, b2):
            if blob is not None:
                _, _, _, (bx, by, bw, bh) = blob
                pad = 6
                x0, y0 = max(92, bx - pad), max(0, by - pad)
                x1, y1 = min(756, bx + bw + pad), min(height, by + bh + pad)
                roi = prev_gray[y0:y1, x0:x1]
                if roi.size > 0:
                    rpts = cv2.goodFeaturesToTrack(
                        roi, maxCorners=16, qualityLevel=0.01, minDistance=4, blockSize=5
                    )
                    if rpts is not None:
                        rpts = rpts.reshape(-1, 2)
                        rpts[:, 0] += x0
                        rpts[:, 1] += y0
                        extra_pts.append(rpts)

        all_pts = []
        if pts is not None:
            all_pts.append(pts.reshape(-1, 2))
        all_pts.extend(extra_pts)

        vis = curr_bgr.copy()

        if all_pts:
            p0 = np.vstack(all_pts).astype(np.float32)
            p1, flow, status = lucas_kanade_step(prev_gray, curr_gray, p0, win_size=win_size)
            total_candidate_pts += len(p0)
            total_valid_tracks += int(np.sum(status == 1))

            for i in range(len(p0)):
                if status[i] != 1:
                    continue
                x0, y0 = p0[i]
                u, v = flow[i]
                mag = np.hypot(u, v)

                if mag > 0.6:
                    start_pt = (int(round(x0)), int(round(y0)))
                    end_pt = (int(round(x0 + u * 2.5)), int(round(y0 + v * 2.5)))

                    color = (0, 210, 0)  # Green = background / zoom flow
                    if b1 is not None and abs(x0 - b1[1]) < 40 and abs(y0 - b1[2]) < 35 and u > 0.3:
                        color = (255, 200, 0)  # Cyan-blue = Subject 1 (Sasuke)
                        lk_vectors_s1.append((u, v))
                    elif b2 is not None and abs(x0 - b2[1]) < 40 and abs(y0 - b2[2]) < 35 and u < -0.3:
                        color = (0, 140, 255)  # Orange = Subject 2 (Naruto)
                        lk_vectors_s2.append((u, v))

                    cv2.arrowedLine(vis, start_pt, end_pt, color, 2, tipLength=0.35)
                    cv2.circle(vis, start_pt, 2, color, -1)

        # Record left & right subject centroids
        if b1 is not None:
            c1x, c1y = b1[1], b1[2]
            if (not subj1_traj["x"]) or (abs(c1x - subj1_traj["x"][-1]) < 65 and abs(c1y - subj1_traj["y"][-1]) < 40):
                if subj1_traj["x"]:
                    cv2.line(
                        trail,
                        (int(round(subj1_traj["x"][-1])), int(round(subj1_traj["y"][-1]))),
                        (int(round(c1x)), int(round(c1y))),
                        (255, 200, 0), 2
                    )
                subj1_traj["frames"].append(fidx)
                subj1_traj["x"].append(c1x)
                subj1_traj["y"].append(c1y)
                bx, by, bw, bh = b1[3]
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)
                cv2.putText(vis, "S1", (bx, max(16, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)

        if b2 is not None:
            c2x, c2y = b2[1], b2[2]
            if (not subj2_traj["x"]) or (abs(c2x - subj2_traj["x"][-1]) < 65 and abs(c2y - subj2_traj["y"][-1]) < 40):
                if subj2_traj["x"]:
                    cv2.line(
                        trail,
                        (int(round(subj2_traj["x"][-1])), int(round(subj2_traj["y"][-1]))),
                        (int(round(c2x)), int(round(c2y))),
                        (0, 140, 255), 2
                    )
                subj2_traj["frames"].append(fidx)
                subj2_traj["x"].append(c2x)
                subj2_traj["y"].append(c2y)
                bx, by, bw, bh = b2[3]
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 140, 255), 2)
                cv2.putText(vis, "S2", (bx, max(16, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)

        vis = cv2.addWeighted(vis, 1.0, trail, 0.9, 0.0)
        cv2.putText(
            vis,
            f"From-Scratch Lucas-Kanade (W={win_size}x{win_size}) | Frame {fidx}",
            (100, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3
        )
        cv2.putText(
            vis,
            f"From-Scratch Lucas-Kanade (W={win_size}x{win_size}) | Frame {fidx}",
            (100, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1
        )

        writer.write(vis)
        if k % 2 == 0 or k == len(frames_bgr) - 1:
            gif_frames.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

        prev_gray = curr_gray

    writer.release()
    gif_path = os.path.join(out_dir, "lucas_kanade_flow.gif")
    imageio.mimsave(gif_path, gif_frames, duration=0.072, loop=0)

    # Fit linear constant-velocity trajectories and predict collision
    fit1 = fit_linear_trajectory(subj1_traj["frames"], subj1_traj["x"], subj1_traj["y"])
    fit2 = fit_linear_trajectory(subj2_traj["frames"], subj2_traj["x"], subj2_traj["y"])
    pred = predict_collision(fit1, fit2, t_start=start_frame, t_max_future=120)

    cx, cy = pred["collision_point_xy"]
    t_star = pred["t_star_frame"]

    # Draw predicted collision point on the last wide-shot frame
    col_frame = last_bgr.copy()
    for i in range(1, len(subj1_traj["x"])):
        cv2.line(
            col_frame,
            (int(round(subj1_traj["x"][i - 1])), int(round(subj1_traj["y"][i - 1]))),
            (int(round(subj1_traj["x"][i])), int(round(subj1_traj["y"][i]))),
            (255, 200, 0), 3
        )
    for i in range(1, len(subj2_traj["x"])):
        cv2.line(
            col_frame,
            (int(round(subj2_traj["x"][i - 1])), int(round(subj2_traj["y"][i - 1]))),
            (int(round(subj2_traj["x"][i])), int(round(subj2_traj["y"][i]))),
            (0, 140, 255), 3
        )
    s1_end = (int(round(subj1_traj["x"][-1])), int(round(subj1_traj["y"][-1])))
    s2_end = (int(round(subj2_traj["x"][-1])), int(round(subj2_traj["y"][-1])))
    cp = (int(round(cx)), int(round(cy)))
    cv2.arrowedLine(col_frame, s1_end, cp, (255, 230, 80), 3, tipLength=0.14)
    cv2.arrowedLine(col_frame, s2_end, cp, (60, 190, 255), 3, tipLength=0.14)
    cv2.circle(col_frame, cp, 12, (0, 0, 255), 3)
    cv2.drawMarker(col_frame, cp, (0, 255, 255), cv2.MARKER_CROSS, 26, 2)
    label_txt = f"Pred. Collision ({cx:.1f}, {cy:.1f}) @ ~frame {t_star:.1f}"
    cv2.putText(col_frame, label_txt, (max(96, cp[0] - 190), max(30, cp[1] - 26)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4)
    cv2.putText(col_frame, label_txt, (max(96, cp[0] - 190), max(30, cp[1] - 26)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
    col_frame_path = os.path.join(out_dir, "collision_prediction_frame.png")
    cv2.imwrite(col_frame_path, col_frame)

    # Individual + Combined Trajectory Plots
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=180)
    t_ext = np.linspace(min(subj1_traj["frames"]), max(t_star + 5, end_frame), 120)

    ax = axes[0]
    ax.plot(subj1_traj["x"], subj1_traj["y"], "o-", color="#0284c7", markersize=3.2, lw=1.5, label="Observed S1 (Sasuke)")
    ax.plot(fit1[0][0] * t_ext + fit1[0][1], fit1[1][0] * t_ext + fit1[1][1],
            "--", color="#0f172a", lw=1.4, label="Linear fit + extrap.")
    ax.scatter([cx], [cy], color="#dc2626", s=100, marker="X", zorder=5, label="Pred. collision")
    ax.set_xlim(90, 760)
    ax.set_ylim(380, 220)
    ax.set_title("Subject 1 (Left / Sasuke) Trajectory")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    ax.plot(subj2_traj["x"], subj2_traj["y"], "o-", color="#ea580c", markersize=3.2, lw=1.5, label="Observed S2 (Naruto)")
    ax.plot(fit2[0][0] * t_ext + fit2[0][1], fit2[1][0] * t_ext + fit2[1][1],
            "--", color="#0f172a", lw=1.4, label="Linear fit + extrap.")
    ax.scatter([cx], [cy], color="#dc2626", s=100, marker="X", zorder=5, label="Pred. collision")
    ax.set_xlim(90, 760)
    ax.set_ylim(380, 220)
    ax.set_title("Subject 2 (Right / Naruto) Trajectory")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[2]
    ax.plot(subj1_traj["x"], subj1_traj["y"], "o-", color="#0284c7", markersize=3.2, lw=1.6, label="S1 (Sasuke)")
    ax.plot(subj2_traj["x"], subj2_traj["y"], "o-", color="#ea580c", markersize=3.2, lw=1.6, label="S2 (Naruto)")
    ax.plot(fit1[0][0] * t_ext + fit1[0][1], fit1[1][0] * t_ext + fit1[1][1], "--", color="#0369a1", lw=1.3)
    ax.plot(fit2[0][0] * t_ext + fit2[0][1], fit2[1][0] * t_ext + fit2[1][1], "--", color="#c2410c", lw=1.3)
    ax.scatter([cx], [cy], color="#dc2626", s=135, marker="X", zorder=6,
               label=f"Collision ({cx:.1f}, {cy:.1f})\n~frame {t_star:.1f}")
    ax.set_xlim(90, 760)
    ax.set_ylim(360, 240)
    ax.set_title("Combined Trajectories & Collision Point")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    fig.suptitle("Individual Subject Trajectories & Linear Collision Prediction (From-Scratch LK)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = os.path.join(plot_dir, "trajectories_collision.png")
    plt.savefig(plot_path, dpi=180)
    plt.close()

    summary = {
        "video": "Optical Flow Task.mp4",
        "resolution": [width, height],
        "fps": round(float(fps), 4),
        "analyzed_frame_range": [start_frame, end_frame],
        "window_size": win_size,
        "min_eigenvalue_threshold": 1e-2,
        "max_flow_px": 40.0,
        "total_candidate_points": total_candidate_pts,
        "total_valid_tracks": total_valid_tracks,
        "valid_track_ratio": round(total_valid_tracks / max(1, total_candidate_pts), 4),
        "subject1_tracked_frames": len(subj1_traj["frames"]),
        "subject2_tracked_frames": len(subj2_traj["frames"]),
        "subject1_linear_velocity_px_per_frame": [round(float(fit1[0][0]), 4), round(float(fit1[1][0]), 4)],
        "subject2_linear_velocity_px_per_frame": [round(float(fit2[0][0]), 4), round(float(fit2[1][0]), 4)],
        "subject1_lk_mean_uv": [round(float(np.mean([v[0] for v in lk_vectors_s1])), 3),
                                round(float(np.mean([v[1] for v in lk_vectors_s1])), 3)] if lk_vectors_s1 else None,
        "subject2_lk_mean_uv": [round(float(np.mean([v[0] for v in lk_vectors_s2])), 3),
                                round(float(np.mean([v[1] for v in lk_vectors_s2])), 3)] if lk_vectors_s2 else None,
        "lk_samples_subject1": len(lk_vectors_s1),
        "lk_samples_subject2": len(lk_vectors_s2),
        "prediction": pred,
    }
    json_path = os.path.join(out_dir, "results_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
