import cv2
import mediapipe as mp
import pickle
import numpy as np
import time

class CharacterRecognizer:
    def __init__(self, model_path="static_sign_model.p"):
        self.model = None
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
            print("Static Character Model loaded.")
        except FileNotFoundError:
            print("No static model found. Character recognition will be disabled until trained.")

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
        
        self.current_word = ""
        self.last_char = ""
        self.char_hold_time = 0
        self.HOLD_THRESHOLD = 1.5 # Seconds to hold a sign to register it

    def predict(self, frame):
        if not self.model:
            return None, frame

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        prediction = None
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Extract Features
                features = []
                for i in range(21):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    features.extend([x, y])
                
                # Predict
                prediction = self.model.predict([features])[0]
                
                # Word Formation Logic
                self._update_word(prediction)
                
                # Display
                cv2.putText(frame, f"Char: {prediction}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Word: {self.current_word}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        return prediction, frame

    def _update_word(self, char):
        if char == self.last_char:
            if time.time() - self.char_hold_time > self.HOLD_THRESHOLD:
                self.current_word += char
                self.last_char = "" # Reset
                self.char_hold_time = time.time()
        else:
            self.last_char = char
            self.char_hold_time = time.time()

    def get_word(self):
        return self.current_word

    def clear_word(self):
        self.current_word = ""
