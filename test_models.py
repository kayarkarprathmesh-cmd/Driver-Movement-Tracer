test_models.py
import cv2
import mediapipe as mp
from ultralytics import YOLO
import sys

def test_setup():
    print("--- Starting System Check ---")
    
    # 1. Check Python Version
    print(f"Python Version: {sys.version}")

    # 2. Test YOLOv8
    try:
        print("\nChecking YOLOv8...")
        model = YOLO("yolov8n.pt") # This will download the 6MB file if not present
        print("✅ YOLOv8: Library and Model loaded successfully.")
    except Exception as e:
        print(f"❌ YOLOv8 Error: {e}")

    # 3. Test MediaPipe
    try:
        print("\nChecking MediaPipe...")
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(static_image_mode=True)
        print("✅ MediaPipe: Pose estimation module initialized.")
    except Exception as e:
        print(f"❌ MediaPipe Error: {e}")

    # 4. Check Camera Access (Optional but recommended)
    print("\nChecking Camera...")
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("✅ Camera: Device detected and accessible.")
        cap.release()
    else:
        print("⚠️ Camera: Not detected (Check if another app is using it).")

    print("\n--- Check Complete ---")

if __name__ == "__main__":
    test_setup()