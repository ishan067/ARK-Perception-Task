"""
Additional Task: Feature Mapping between two similar frames from the provided video.
Uses ORB (Oriented FAST and Rotated BRIEF) keypoint detection & binary descriptors,
followed by Brute-Force Hamming distance matching and Lowe's ratio test (0.75).
"""

import os
import json
import cv2
import numpy as np


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(base_dir, "videos", "Optical Flow Task.mp4")
    out_dir = os.path.join(base_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # Two similar frames from the static wide-shot scene where the subjects have moved noticeably
    frame_a_idx = 185
    frame_b_idx = 205

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_a_idx)
    ok1, img1 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_b_idx)
    ok2, img2 = cap.read()
    cap.release()
    assert ok1 and ok2, "Failed to read target frames from video"

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 1. Detect keypoints and compute binary ORB descriptors
    orb = cv2.ORB_create(nfeatures=600)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    # 2. Match descriptors with Brute-Force Hamming distance (k=2 for Lowe's ratio test)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    # 3. Lowe's ratio test to keep only unambiguous correspondences
    good_matches = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    # Sort best matches first and draw top 50 for visual clarity
    good_matches.sort(key=lambda m: m.distance)
    display_matches = good_matches[:50]

    matched_img = cv2.drawMatches(
        img1, kp1, img2, kp2, display_matches, None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    h = matched_img.shape[0]
    w_single = img1.shape[1]
    cv2.putText(matched_img, f"Frame {frame_a_idx} ({len(kp1)} keypoints)", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(matched_img, f"Frame {frame_b_idx} ({len(kp2)} keypoints)", (w_single + 14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(matched_img, f"ORB + BF Hamming + Lowe Ratio (0.75): {len(good_matches)} good matches (showing top {len(display_matches)})",
                (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

    out_path = os.path.join(out_dir, "feature_mapping.png")
    cv2.imwrite(out_path, matched_img)

    stats = {
        "frame_a": frame_a_idx,
        "frame_b": frame_b_idx,
        "algorithm": "ORB (nfeatures=600) + BFMatcher(NORM_HAMMING) + Lowe ratio (0.75)",
        "keypoints_frame_a": len(kp1),
        "keypoints_frame_b": len(kp2),
        "raw_knn_pairs": len(raw_matches),
        "good_matches": len(good_matches),
        "displayed_matches": len(display_matches),
        "median_good_distance": round(float(np.median([m.distance for m in good_matches])), 2) if good_matches else None,
        "mean_good_distance": round(float(np.mean([m.distance for m in good_matches])), 2) if good_matches else None,
    }
    stats_path = os.path.join(out_dir, "feature_mapping_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
