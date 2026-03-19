
import cv2
from ultralytics import YOLO
import mediapipe as mp

# 1. Initialize YOLOv8 (Detects the Student)
# It will download 'yolov8n.pt' automatically on the first run
model = YOLO("yolov8n.pt") 

# 2. Initialize MediaPipe Pose (Detects the Skeleton)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# Open the Camera
cap = cv2.VideoCapture(0)

print("Smart Camera Starting... Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # --- YOLO: Object Detection ---
    # We only care about detecting 'person' (class 0)
    results = model(frame, classes=[0], verbose=False)
    
    # --- MediaPipe: Pose Analysis ---
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_results = pose.process(rgb_frame)

    # Draw YOLO Box (The Student)
    annotated_frame = results[0].plot()

    # Draw MediaPipe Landmarks (The Skeleton)
    if pose_results.pose_landmarks:
        mp_draw.draw_landmarks(
            annotated_frame, 
            pose_results.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS
        )
        
        # --- Smart Logic: Posture Check ---
        landmarks = pose_results.pose_landmarks.landmark
        
        # Get shoulder coordinates
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER] .y
        
        # If the difference in shoulder height is too high, they might be leaning
        if abs(left_shoulder - right_shoulder) > 0.05:
            cv2.putText(annotated_frame, "ALERT: PLEASE SIT STRAIGHT", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # Display the result
    cv2.imshow("Student Smart Camera", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()