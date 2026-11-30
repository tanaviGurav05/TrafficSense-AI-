import cv2
from src.detection import VehicleDetector


INPUT_VIDEO = "data/videos/traffic.mp4"
OUTPUT_VIDEO = "data/videos/detected_traffic.mp4"


print("Loading YOLO...")
detector = VehicleDetector()

print("Opening video...")

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    print("ERROR: Cannot open traffic video.")
    exit()

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("FPS:", fps)
print("Width:", width)
print("Height:", height)

# Resize output because original video is very large
output_width = 1280
output_height = 720

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (output_width, output_height)
)

frame_number = 0

print("Processing video...")
print("Press Q to stop.")


while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # YOLO detection
    counts, annotated_frame, _ = detector.detect_frame(frame)

    # Total vehicles
    total = sum(counts.values())

    # Resize frame
    display_frame = cv2.resize(
        annotated_frame,
        (output_width, output_height)
    )

    # Display vehicle information
    cv2.putText(
        display_frame,
        f"Cars: {counts['car']}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Motorcycles: {counts['motorcycle']}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Buses: {counts['bus']}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Trucks: {counts['truck']}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Total Vehicles: {total}",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        3
    )

    # Save frame
    out.write(display_frame)

    # Show frame
    cv2.imshow(
        "TrafficSense AI - Vehicle Detection",
        display_frame
    )

    # Print progress
    if frame_number % 30 == 0:
        print(
            f"Frame {frame_number} | "
            f"Total vehicles: {total}"
        )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stopped by user.")
        break


cap.release()
out.release()
cv2.destroyAllWindows()

print()
print("===================================")
print("VIDEO PROCESSING COMPLETED")
print("===================================")
print("Output saved at:")
print(OUTPUT_VIDEO)