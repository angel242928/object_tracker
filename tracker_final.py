import cv2
from ultralytics import YOLO

# 1. Load lightweight YOLO model
model = YOLO("yolov8n.pt")

# 2. Open the input video file
video_path = r"C:\Users\steph\Downloads\traffic.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open the video file at {video_path}")
    exit()

# 3. Get original video settings for a perfect output match
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# 4. Set up the video saver destination file path
output_path = r"C:\Users\steph\Downloads\tracked_output.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Clean MP4 encoder format
video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

print("Processing video frames and saving output... Please wait...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Processing complete! End of video file reached.")
        break

    # 5. Track objects across frames
    results = model.track(frame, persist=True, verbose=False)

    # 6. Extract the rendered frame with bounding boxes
    annotated_frame = results[0].plot()

    # 7. Write the tracked frame to our final file
    video_writer.write(annotated_frame)

    # 8. Display visual window
    cv2.imshow("CodeAlpha Real-Time Tracking Window", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean cleanup closure loops
cap.release()
video_writer.release()
cv2.destroyAllWindows()
print(f"Success! Your final video has been saved to: {output_path}")