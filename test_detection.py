print("STEP 1: Python file is running!")

import cv2

print("STEP 2: OpenCV imported successfully!")

from src.detection import VehicleDetector

print("STEP 3: Detection module imported successfully!")

VIDEO_PATH = "data/videos/traffic.mp4"

print("STEP 4: Checking video...")
print("Video path:", VIDEO_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Video could not be opened.")
    print("Check that traffic.mp4 is inside data/videos/")
    exit()

print("STEP 5: Video opened successfully!")

ret, frame = cap.read()

if not ret:
    print("ERROR: Could not read first frame.")
    cap.release()
    exit()

print("STEP 6: First video frame read successfully!")
print("Frame size:", frame.shape)

print("STEP 7: Loading YOLO...")

detector = VehicleDetector()

print("STEP 8: YOLO loaded successfully!")

counts, annotated_frame, _ = detector.detect_frame(frame)

print("STEP 9: Vehicle detection completed!")

print("Vehicle counts:")
print(counts)

cv2.imshow("TrafficSense AI - YOLO Test", annotated_frame)

print("STEP 10: Detection window opened.")
print("Press Q to close the window.")

while True:
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("DONE!")