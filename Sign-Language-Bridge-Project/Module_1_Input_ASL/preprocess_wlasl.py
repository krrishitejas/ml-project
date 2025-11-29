import cv2
import numpy as np
import os
import json
import sys

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from Module_1_Input_ASL.capture_mediapipe import MediaPipeCapture

def preprocess_video(video_path, output_path, capture_module):
    cap = cv2.VideoCapture(video_path)
    frames_data = []
    
    with capture_module.mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract landmarks
            image, results = capture_module.mediapipe_detection(frame, holistic)
            keypoints = capture_module.extract_landmarks(results) # (543, 3)
            frames_data.append(keypoints)
            
    cap.release()
    
    if not frames_data:
        return False

    # Convert to numpy and save
    # Shape: (Frames, 543, 3)
    data_array = np.array(frames_data)
    np.save(output_path, data_array)
    return True

def main():
    # Configuration
    # UPDATE THESE PATHS
    VIDEO_DIR = "Data/WLASL/videos" 
    OUTPUT_DIR = "Data/WLASL/processed"
    
    if not os.path.exists(VIDEO_DIR):
        print(f"Error: Video directory '{VIDEO_DIR}' not found. Please create it and add .mp4 files.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    capture = MediaPipeCapture()
    
    files = [f for f in os.listdir(VIDEO_DIR) if f.endswith('.mp4')]
    print(f"Found {len(files)} videos to process.")
    
    for i, file in enumerate(files):
        video_path = os.path.join(VIDEO_DIR, file)
        output_path = os.path.join(OUTPUT_DIR, file.replace('.mp4', '.npy'))
        
        if os.path.exists(output_path):
            print(f"[{i+1}/{len(files)}] Skipping {file} (already exists)")
            continue
            
        print(f"[{i+1}/{len(files)}] Processing {file}...")
        success = preprocess_video(video_path, output_path, capture)
        if not success:
            print(f"  Failed to extract landmarks from {file}")

    print("Preprocessing complete.")

if __name__ == "__main__":
    main()
