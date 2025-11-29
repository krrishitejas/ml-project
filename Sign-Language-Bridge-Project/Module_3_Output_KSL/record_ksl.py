import cv2
import numpy as np
import os
import sys
import json
import time

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from Module_1_Input_ASL.capture_mediapipe import MediaPipeCapture

class KSLRecorder:
    def __init__(self, output_dir="dataset"):
        self.output_dir = output_dir
        self.capture = MediaPipeCapture()
        os.makedirs(output_dir, exist_ok=True)
        
    def record_sign(self, gloss_name, sequence_length=60):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        frames = []
        recording = False
        
        print(f"Ready to record '{gloss_name}'. Press 'R' to start, 'Q' to quit.")
        
        with self.capture.mp_holistic.Holistic(
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5
        ) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                image, results = self.capture.mediapipe_detection(frame, holistic)
                self.capture.draw_styled_landmarks(image, results)
                
                if recording:
                    cv2.putText(image, f"RECORDING {len(frames)}/{sequence_length}", (120, 200), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 4, cv2.LINE_AA)
                    
                    keypoints = self.capture.extract_landmarks(results)
                    frames.append(keypoints)
                    
                    if len(frames) >= sequence_length:
                        recording = False
                        self.save_sequence(gloss_name, frames)
                        print(f"Saved {gloss_name}!")
                        frames = []
                        print("Press 'R' to record again or 'Q' to quit.")
                else:
                    cv2.putText(image, f"Press 'R' to record '{gloss_name}'", (15, 12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                cv2.imshow('KSL Recorder', image)
                
                key = cv2.waitKey(10) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r') and not recording:
                    recording = True
                    frames = []
                    print("Recording started...")

        cap.release()
        cv2.destroyAllWindows()

    def save_sequence(self, gloss, frames):
        timestamp = int(time.time())
        filename = f"{gloss}_{timestamp}.npy"
        filepath = os.path.join(self.output_dir, filename)
        np.save(filepath, np.array(frames))
        
        # Update metadata
        meta_path = os.path.join(self.output_dir, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
        else:
            metadata = []
            
        metadata.append({"gloss": gloss, "file": filename, "frames": len(frames)})
        
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=4)

if __name__ == "__main__":
    recorder = KSLRecorder()
    gloss = input("Enter the Gloss Name (e.g., NAMASKARA): ").strip().upper()
    if gloss:
        recorder.record_sign(gloss)
