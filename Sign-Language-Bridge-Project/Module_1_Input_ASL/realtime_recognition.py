import cv2
import numpy as np
import torch
import sys
import os
from collections import deque

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from Module_1_Input_ASL.capture_mediapipe import MediaPipeCapture
from Module_1_Input_ASL.stgcn_model import STGCN

class SimpleHeuristicRecognizer:
    """
    A simple rule-based recognizer for immediate feedback without training.
    """
    def predict(self, landmarks):
        # landmarks: (543, 3)
        # Indices: 
        # 0-32: Pose
        # 33-500: Face
        # 501-521: Left Hand
        # 522-542: Right Hand
        
        rh = landmarks[522:543]
        nose = landmarks[33 + 1] # Tip of nose (approx from face mesh)
        
        # Check if right hand is detected (not all zeros)
        if np.sum(rh) == 0:
            return None, 0.0

        # Rule 1: HELLO (Right hand near forehead/eye)
        # Simple check: Hand y is above nose y (in screen coords, y=0 is top)
        # and Hand x is near Face x
        rh_y = np.mean(rh[:, 1])
        rh_x = np.mean(rh[:, 0])
        
        if rh_y < nose[1] and abs(rh_x - nose[0]) < 0.2:
            return "hello", 0.9

        # Rule 2: THANKS (Hand near chin/mouth moving out)
        if rh_y > nose[1] and rh_y < nose[1] + 0.2 and abs(rh_x - nose[0]) < 0.1:
            return "thanks", 0.8

        # Rule 3: KSL Numbers (1-5)
        # KSL often uses standard counting: 1=Index, 2=Index+Mid, 3=Index+Mid+Ring, etc.
        # Note: ASL '3' is usually Thumb+Index+Mid. KSL '3' is usually Index+Mid+Ring.
        fingers = self._get_finger_states(rh)
        # fingers order: [Thumb, Index, Middle, Ring, Little]
        
        if fingers == [0, 1, 0, 0, 0]: return "KSL_1", 0.9
        if fingers == [0, 1, 1, 0, 0]: return "KSL_2", 0.9
        if fingers == [0, 1, 1, 1, 0]: return "KSL_3", 0.9 # Distinct from ASL 3 ([1, 1, 1, 0, 0])
        if fingers == [0, 1, 1, 1, 1]: return "KSL_4", 0.9
        if fingers == [1, 1, 1, 1, 1]: return "KSL_5", 0.9

        return None, 0.0

    def _get_finger_states(self, hand_landmarks):
        """
        Returns a list of 5 integers (0 or 1) representing [Thumb, Index, Middle, Ring, Little].
        1 = Extended (Open), 0 = Curled (Closed).
        """
        # Indices relative to hand (0-20)
        # Thumb: 1-4, Index: 5-8, Middle: 9-12, Ring: 13-16, Little: 17-20
        # Tips: 4, 8, 12, 16, 20
        # PIP joints (knuckles): 2, 6, 10, 14, 18
        
        states = []
        
        # Thumb: Check x distance for handedness (assuming Right Hand here for simplicity)
        # If tip.x is further to the left (smaller x) than ip.x, it's open (for RH facing camera)
        # Actually, simpler check: Tip distance to Little Finger MCP (17) vs IP (3) distance
        # Let's use a simple y-check for fingers 2-5 (Index to Little)
        
        # Wrist is 0
        wrist = hand_landmarks[0]
        
        # Fingers (Index, Middle, Ring, Little)
        # If Tip.y < PIP.y (Screen coordinates: 0 is top), then finger is UP (Open)
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        
        for tip, pip in zip(tips, pips):
            if hand_landmarks[tip][1] < hand_landmarks[pip][1]:
                states.append(1)
            else:
                states.append(0)
                
        # Thumb (Tricky without 3D depth, simple check relative to Index MCP)
        # If Thumb Tip (4) x is "outside" Index MCP (5) x
        # For RH: Tip.x < IndexMCP.x means extended left
        # Let's assume RH
        if hand_landmarks[4][0] < hand_landmarks[5][0] - 0.02:
            states.insert(0, 1)
        else:
            states.insert(0, 0)
            
        return states

class RealTimeRecognizer:
    def __init__(self):
        self.mp_capture = MediaPipeCapture()
        self.sequence = deque(maxlen=30) # Sliding window of 30 frames
        self.predictions = []
        
        # Initialize Model
        self.num_nodes = 543
        self.model = STGCN(num_classes=10, in_channels=3, edge_index=None, num_point=self.num_nodes)
        self.model.eval()
        
        self.heuristic = SimpleHeuristicRecognizer()
        
        # Classes (Dummy for prototype)
        self.actions = np.array(['hello', 'thanks', 'iloveyou', 'yes', 'no', 'help', 'please', 'sorry', 'eat', 'sleep'])

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam. Please check your camera connection and permissions.")
            return
        
        # Set camera resolution for performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        with self.mp_capture.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1 # Lower complexity for real-time speed
        ) as holistic:
            print("Starting Real-Time Recognition...")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # 1. Detection
                image, results = self.mp_capture.mediapipe_detection(frame, holistic)
                
                # 2. Draw Landmarks
                self.mp_capture.draw_styled_landmarks(image, results)
                
                # 3. Prediction Logic
                keypoints = self.mp_capture.extract_landmarks(results) # (543, 3)
                self.sequence.append(keypoints)
                
                if len(self.sequence) == 30:
                    # Prepare input: [1, 3, 30, 543]
                    # Current sequence: [30, 543, 3]
                    input_data = np.array(self.sequence)
                    input_data = np.transpose(input_data, (2, 0, 1)) # [3, 30, 543]
                    input_tensor = torch.tensor(input_data, dtype=torch.float32).unsqueeze(0) # [1, 3, 30, 543]
                    
                    with torch.no_grad():
                        prediction = self.model(input_tensor)
                        # Softmax
                        probs = torch.softmax(prediction, dim=1)
                        res = torch.argmax(probs, dim=1).item()
                        
                    # Hybrid Recognition: Check heuristics first
                    h_action, h_conf = self.heuristic.predict(keypoints)
                    
                    if h_action:
                        action_name = h_action
                        confidence = h_conf
                        # Map back to index for consistency if needed
                    else:
                        action_name = self.actions[res]
                        confidence = probs[0][res].item()
                    
                    # Print to console for debugging
                    if confidence > 0.5:
                        print(f"Detected: {action_name} ({confidence:.2f})")
                    
                    cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
                    cv2.putText(image, f'{action_name} ({confidence:.2f})', (3,30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

                # Show to screen
                cv2.imshow('Sign Language Recognition', image)

                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
                    
            cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    recognizer = RealTimeRecognizer()
    recognizer.run()
