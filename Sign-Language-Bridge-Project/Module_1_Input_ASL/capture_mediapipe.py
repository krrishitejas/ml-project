import cv2
import mediapipe as mp
import numpy as np

class MediaPipeCapture:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        
    def start_capture(self):
        cap = cv2.VideoCapture(0)
        with self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=2,
            refine_face_landmarks=True
        ) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                image, results = self.mediapipe_detection(frame, holistic)
                
                # Draw landmarks
                self.draw_styled_landmarks(image, results)
                
                cv2.imshow('OpenCV Feed', image)
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
            cap.release()
            cv2.destroyAllWindows()

    def mediapipe_detection(self, image, model):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = model.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image, results

    def draw_styled_landmarks(self, image, results):
        # Draw face connections
        self.mp_drawing.draw_landmarks(
            image, results.face_landmarks, self.mp_holistic.FACEMESH_TESSELATION,
            self.mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
            self.mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
        )
        # Draw pose connections
        self.mp_drawing.draw_landmarks(
            image, results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS
        )
        # Draw left hand connections
        self.mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS
        )
        # Draw right hand connections
        self.mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS
        )

    def extract_landmarks(self, results):
        """
        Extracts coordinates into a (543, 3) numpy array.
        Order: Pose (33) -> Face (468) -> Left Hand (21) -> Right Hand (21)
        """
        # Helper to extract list of [x, y, z] or zeros if missing
        def extract(landmarks, count):
            if landmarks:
                return np.array([[res.x, res.y, res.z] for res in landmarks.landmark])
            else:
                return np.zeros((count, 3))

        pose = extract(results.pose_landmarks, 33)
        face = extract(results.face_landmarks, 468)
        lh = extract(results.left_hand_landmarks, 21)
        rh = extract(results.right_hand_landmarks, 21)
        
        # Concatenate
        return np.concatenate([pose, face, lh, rh])

if __name__ == "__main__":
    capture = MediaPipeCapture()
    # capture.start_capture() # Uncomment to run
    print("MediaPipe Capture initialized. Run start_capture() to begin.")
