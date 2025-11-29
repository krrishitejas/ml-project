# Sign Language Bridge Project: ASL to KSL

This project implements a "Pivot-Language" architecture to translate American Sign Language (ASL) to Kannada Sign Language (KSL) using English and Kannada text as intermediate bridges.

## Project Structure

```
/Sign-Language-Bridge-Project
│
├── /Module_1_Input_ASL
│   ├── capture_mediapipe.py       # Captures Webcam -> Landmarks
│   ├── recognition_model.pth      # (Placeholder) Pre-trained Swin Transformer
│   └── gloss_predictor.py         # (Placeholder) Outputs ASL Glosses
│
├── /Module_2_Translation_Bridge
│   ├── translator_nllb.py         # English Text -> Kannada Text (NLLB-200)
│   ├── ksl_grammar_llm.py         # LLM for Kannada Text -> KSL Gloss
│   └── prompt_templates.json      # Few-shot examples for KSL
│
├── /Module_3_Output_KSL
│   ├── motion_diffusion_model.py  # Generates skeletal motion from Gloss
│   ├── ksl_motion_weights.pt      # (Placeholder) Weights trained on KSL Mocap data
│   └── socket_server.py           # Streams motion data to Unity
│
└── /Unity_Avatar_Client
    ├── Scripts
    │   └── LiveSigner.cs          # (Placeholder) Receives data and animates Avatar
    └── Assets
        └── Indian_Avatar_Rig.fbx  # (Placeholder) 3D Model
```

## Setup Instructions

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Module 2: Translation Bridge (Prototype Phase)**:
    -   This module handles the text-to-text and text-to-gloss translation.
    -   Run `translator_nllb.py` to test English -> Kannada translation (requires NLLB model download).
    -   Run `ksl_grammar_llm.py` to test Kannada -> KSL Gloss generation (currently using a mock, can be connected to OpenAI/Local LLM).

3.  **Module 1: Input Recognition (The Eyes)**:
    -   Run `python Module_1_Input_ASL/realtime_recognition.py` to start the webcam feed.
    -   It uses MediaPipe to track 543 landmarks and feeds them into a Spatial-Temporal GCN (ST-GCN).
    -   Currently predicts random classes (as the model is initialized with random weights) but demonstrates the full pipeline: Capture -> Extract -> Inference -> Visualize.

4.  **Module 3: Output Synthesis**:
    -   Run `python Module_3_Output_KSL/socket_server.py` to start the motion server.
    -   Open the Unity project, attach `LiveSigner.cs` to an avatar, and press Play to see the animation.

## Roadmap

-   **Phase 1 (Complete)**: Setup Module 2 (Linguistic Bridge) with NLLB and LLM.
-   **Phase 2 (Complete)**: Implement Module 3 (Motion Diffusion & Unity Bridge).
-   **Phase 3 (Complete)**: Implement Module 1 (ST-GCN & MediaPipe).
-   **Phase 4 (Next)**: Train the ST-GCN on WLASL dataset and the Diffusion Model on KSL data.
