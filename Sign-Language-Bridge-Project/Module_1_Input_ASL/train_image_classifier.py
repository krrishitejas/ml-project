import cv2
import mediapipe as mp
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class StaticSignTrainer:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)
        self.data = []
        self.labels = []

    def process_dataset(self, data_dir):
        """
        Reads images from data_dir. 
        Structure:
        data_dir/
            A/
                img1.jpg
                img2.jpg
            B/
                ...
        """
        if not os.path.exists(data_dir):
            print(f"Error: Directory {data_dir} not found.")
            return

        classes = os.listdir(data_dir)
        print(f"Found classes: {classes}")

        for class_name in classes:
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            
            print(f"Processing class: {class_name}...")
            for img_name in os.listdir(class_dir):
                img_path = os.path.join(class_dir, img_name)
                
                # Read image
                img = cv2.imread(img_path)
                if img is None: continue
                
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Extract Landmarks
                results = self.hands.process(img_rgb)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Extract 21 points (x, y) -> 42 features
                        # We ignore Z for simple 2D image training usually, but can keep it
                        features = []
                        for i in range(21):
                            x = hand_landmarks.landmark[i].x
                            y = hand_landmarks.landmark[i].y
                            features.extend([x, y])
                        
                        self.data.append(features)
                        self.labels.append(class_name)
                        # Only take the first hand found per image for simplicity
                        break 

    def train_model(self, output_path="static_sign_model.p"):
        if not self.data:
            print("No data found. Please check your dataset structure.")
            return

        data = np.array(self.data)
        labels = np.array(self.labels)

        # Split or Full Train
        if len(data) < 5:
            print("WARNING: Not enough data for train/test split (need > 5 samples). Training on full dataset.")
            x_train, y_train = data, labels
            x_test, y_test = [], []
        else:
            x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

        # Train Classifier (Random Forest is robust for this)
        model = RandomForestClassifier()
        model.fit(x_train, y_train)

        # Evaluate
        if len(x_test) > 0:
            y_pred = model.predict(x_test)
            score = accuracy_score(y_test, y_pred)
            print(f"Model Accuracy: {score * 100:.2f}%")
        else:
            print("Model Accuracy: N/A (Trained on full dataset)")

        # Save
        with open(output_path, 'wb') as f:
            pickle.dump({'model': model}, f)
        print(f"Model saved to {output_path}")

if __name__ == "__main__":
    trainer = StaticSignTrainer()
    # Example usage:
    # 1. Create a folder 'dataset_images'
    # 2. Inside, create folders 'A', 'B', '1', '2' etc.
    # 3. Put images of signs in them.
    # 4. Run this script.
    
    dataset_path = "dataset_images"
    if os.path.exists(dataset_path):
        trainer.process_dataset(dataset_path)
        trainer.train_model()
    else:
        print(f"Please create a dataset folder at '{dataset_path}' with subfolders for each class (A, B, 1, 2...) containing images.")
