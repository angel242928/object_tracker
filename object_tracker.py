import cv2
from ultralytics import YOLO

# 1. Load a pre-trained YOLOv8 nano model (lightweight & fast for webcams)
model = YOLO("yolov8n.pt")

# 2. Initialize webcam feed (0 is usually the default built-in camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to exit the video stream.")

while True:
    # Read a single frame from the camera
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    # 3. Run YOLOv8 detection with built-in ByteTRACK tracking enabled
    # persist=True keeps tracking IDs consistent across video frames
    results = model.track(frame, persist=True, verbose=False)

    # 4. Draw bounding boxes, labels, and tracking IDs onto the frame
    annotated_frame = results[0].plot()

    # 5. Display the resulting real-time video stream window
    cv2.imshow("CodeAlpha Object Detection & Tracking", annotated_frame)

    # Break the loop if the user presses the 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up and close all windows properly
cap.release()
cv2.destroyAllWindows()