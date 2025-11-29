import cv2
import torch
import numpy as np
import sys
import os
import time
import threading
import queue

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from Module_1_Input_ASL.capture_mediapipe import MediaPipeCapture
from Module_1_Input_ASL.stgcn_model import STGCN
from Module_1_Input_ASL.realtime_recognition import SimpleHeuristicRecognizer
from Module_1_Input_ASL.character_recognition import CharacterRecognizer
from Module_2_Translation_Bridge.translator_kannada_to_english import KannadaToEnglishTranslator
from Module_2_Translation_Bridge.ksl_grammar_llm import KSLGrammarLLM
from Module_2_Translation_Bridge.asl_grammar_llm import ASLGrammarLLM
from Module_3_Output_KSL.socket_server import UnitySocketServer
from Module_3_Output_KSL.motion_diffusion_model import MotionDiffusionModel

class SignLanguageBridgeApp:
    def __init__(self):
        print("Initializing Sign Language Bridge...")
        
        # 1. Input Module
        self.mp_capture = MediaPipeCapture()
        self.heuristic = SimpleHeuristicRecognizer()
        self.char_recognizer = CharacterRecognizer(model_path=os.path.join(os.path.dirname(__file__), "Module_1_Input_ASL/static_sign_model.p"))
        
        self.stgcn = STGCN(num_classes=10, in_channels=3, edge_index=None, num_point=543)
        self.stgcn.eval()
        
        # 2. Translation Module (Forward: ASL -> KSL)
        self.ksl_llm = KSLGrammarLLM(
            prompt_file=os.path.join(os.path.dirname(__file__), "Module_2_Translation_Bridge/prompt_templates.json"),
            model_provider="mock"
        )
        
        # 2b. Translation Module (Reverse: KSL -> ASL)
        # self.kannada_translator = KannadaToEnglishTranslator() # Load real model
        self.asl_llm = ASLGrammarLLM(model_provider="mock")
        
        # 3. Output Module
        self.server = UnitySocketServer()
        self.mdm = MotionDiffusionModel(input_dim=162, cond_dim=512)
        
        # State
        self.last_gloss = ""
        self.gloss_cooldown = 0
        self.avatar_gender = "MALE"
        self.mode = "FORWARD" # FORWARD (ASL->KSL) or REVERSE (KSL->ASL)
        
        self.running = True

    def start(self):
        # Start Server
        server_thread = threading.Thread(target=self.server.start)
        server_thread.daemon = True
        server_thread.start()
        time.sleep(1)
        
        # Mode Selection
        self.select_mode()
        
        # Avatar Selection
        self.select_avatar()
        
        # Start Main Loop
        self.run_loop()

    def select_mode(self):
        print("\n--- Select Mode ---")
        print("1. ASL Input -> KSL Output (Forward)")
        print("2. KSL Input -> ASL Output (Reverse)")
        choice = input("Enter choice (1/2): ").strip()
        if choice == "2":
            self.mode = "REVERSE"
            print("Mode set to REVERSE (KSL -> ASL)")
        else:
            self.mode = "FORWARD"
            print("Mode set to FORWARD (ASL -> KSL)")

    def select_avatar(self):
        print("\n--- Select Avatar ---")
        print("1. Male")
        print("2. Female")
        choice = input("Enter choice (1/2): ").strip()
        
        if choice == "2":
            self.avatar_gender = "FEMALE"
            self.server.send_command("CMD_AVATAR_FEMALE")
        else:
            self.avatar_gender = "MALE"
            self.server.send_command("CMD_AVATAR_MALE")
            
        print(f"Avatar set to {self.avatar_gender}")

    def process_gloss(self, gloss):
        """
        Handles the pipeline based on the selected mode.
        """
        if gloss == self.last_gloss and time.time() - self.gloss_cooldown < 2.0:
            return # Debounce
            
        self.last_gloss = gloss
        self.gloss_cooldown = time.time()
        
        if self.mode == "FORWARD":
            self._run_forward_pipeline(gloss)
        else:
            self._run_reverse_pipeline(gloss)

    def _run_forward_pipeline(self, asl_gloss):
        print(f"\n[Forward Pipeline] Detected ASL: {asl_gloss}")
        english_text = f"I want to say {asl_gloss.lower()}" 
        kannada_text = "ನಮಸ್ಕಾರ" if asl_gloss == "hello" else "ಧನ್ಯವಾದ"
        print(f"[Pipeline] Kannada: {kannada_text}")
        ksl_gloss = self.ksl_llm.generate_gloss(kannada_text)
        print(f"[Pipeline] KSL Gloss: {ksl_gloss}")
        print("[Pipeline] Generating KSL Motion...")
        self.stream_dummy_motion()

    def _run_reverse_pipeline(self, ksl_gloss):
        print(f"\n[Reverse Pipeline] Detected KSL: {ksl_gloss}")
        
        # Special Handling for KSL Numbers
        if ksl_gloss.startswith("KSL_"):
            number = ksl_gloss.split("_")[1]
            print(f"[Pipeline] Identified KSL Number: {number}")
            print(f"[Pipeline] Translating to English Number: {number}")
            asl_gloss = f"NUMBER_{number}" 
            print(f"[Pipeline] ASL Gloss Output: {asl_gloss}")
            print(f"[Pipeline] Avatar showing ASL Number {number}...")
            self.stream_dummy_motion()
            return
            
        # Special Handling for Static Characters (e.g. Ka)
        if ksl_gloss == "Ka":
             print(f"[Pipeline] Identified Kannada Character: {ksl_gloss}")
             print(f"[Pipeline] English Representation: Ka")
             print(f"[Pipeline] Avatar showing ASL Fingerspelling: K-A")
             self.stream_dummy_motion()
             return

        # Step 1: KSL Gloss -> Kannada Text (Simplified)
        kannada_text = "ನಮಸ್ಕಾರ" if ksl_gloss == "hello" else "ಧನ್ಯವಾದ" # Mock
        print(f"[Pipeline] Kannada Text: {kannada_text}")
        
        # Step 2: Kannada -> English
        # english_text = self.kannada_translator.translate(kannada_text)
        english_text = "Hello" if ksl_gloss == "hello" else "Thank you" # Mock
        print(f"[Pipeline] English Text: {english_text}")
        
        # Step 3: English -> ASL Gloss
        asl_output_gloss = self.asl_llm.generate_gloss(english_text)
        print(f"[Pipeline] ASL Gloss Output: {asl_output_gloss}")
        
        # Step 4: ASL Gloss -> Motion
        print("[Pipeline] Generating ASL Motion...")
        self.stream_dummy_motion()

    def stream_dummy_motion(self):
        # Send 60 frames of motion
        import math
        for i in range(60):
            t = time.time()
            joints = [math.sin(t + j*0.1) * 15.0 for j in range(162)]
            self.server.send_motion({"joints": joints})
            time.sleep(1/30)

    def run_loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Webcam not found.")
            return

        with self.mp_capture.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:
            print(f"\n--- System Ready ({self.mode}). Perform signs ---")
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 1. Static Character Recognition
                char_pred, frame = self.char_recognizer.predict(frame)
                if char_pred:
                    self.process_gloss(char_pred)
                
                # 2. Holistic Detection (for dynamic signs)
                image, results = self.mp_capture.mediapipe_detection(frame, holistic)
                self.mp_capture.draw_styled_landmarks(image, results)
                keypoints = self.mp_capture.extract_landmarks(results)
                
                # 3. Dynamic Recognition
                action, conf = self.heuristic.predict(keypoints)
                
                if action and conf > 0.8:
                    cv2.putText(image, f"DYNAMIC: {action.upper()}", (10, 130), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    self.process_gloss(action)
                
                cv2.imshow('Sign Language Bridge', image)
                
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
        
        cap.release()
        cv2.destroyAllWindows()
        self.server.close()

if __name__ == "__main__":
    app = SignLanguageBridgeApp()
    app.start()
