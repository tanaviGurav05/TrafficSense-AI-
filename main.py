"""
main.py
End-to-end demo: run vehicle detection on 4 lane videos/images, compute
density, and get a signal-timing decision from the trained RL agent.

Usage:
    python main.py
"""

import os
from src.detection import VehicleDetector
from src.density import get_intersection_state
from src.signal_controller import SignalController

LANES = ["North", "South", "East", "West"]

# Point these at either video files or single images per lane.
LANE_SOURCES = {
    "North": "data/videos/N.mp4",
    "South": "data/videos/S.mp4",
    "East": "data/videos/E.mp4",
    "West": "data/videos/W.mp4",
}


def get_latest_counts(detector: VehicleDetector, source_path: str):
    """Detect vehicles from a video (first frame) or an image file."""
    if source_path.lower().endswith((".mp4", ".avi", ".mov")):
        counts, _, _ = detector.detect_from_video_frame(source_path)
    else:
        counts, _, _ = detector.detect_from_image_path(source_path)
    return counts


def main():
    detector = VehicleDetector()

    lane_counts = {}
    for lane, path in LANE_SOURCES.items():
        if not os.path.exists(path):
            print(f"⚠️  Skipping {lane}: file not found at {path}")
            lane_counts[lane] = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
            continue
        lane_counts[lane] = get_latest_counts(detector, path)
        print(f"{lane}: {lane_counts[lane]}")

    state = get_intersection_state(lane_counts)
    print("\n📊 Traffic density per lane:", state)

    model_path = "q_table.pkl"
    if not os.path.exists(model_path):
        print(
            f"\n⚠️  No trained model found at {model_path}. "
            "Run `python train_rl.py` first to train the RL agent."
        )
        return

    controller = SignalController(model_path)
    densities = [state[l] for l in LANES]
    waiting = [0.0] * len(LANES)  # replace with tracked real waiting times if available

    decision = controller.decide(densities, waiting, lane_names=LANES)
    print(
        f"\n🚦 Recommended signal → {decision['lane_name']} lane "
        f"for {decision['green_duration_seconds']} seconds"
    )


if __name__ == "__main__":
    main()
