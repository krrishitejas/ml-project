# Dataset Preparation Guide

This guide explains how to prepare the data required to train the models in this project.

## 1. Module 1: Input Recognition (ASL -> Gloss)

We use the **WLASL (Word-Level American Sign Language)** dataset.

### Step 1: Download WLASL
1.  Go to the [WLASL Repository](https://github.com/dxli94/WLASL).
2.  Download the `WLASL_v0.3.json` file.
3.  Download the videos (using their provided script or manually).

### Step 2: Preprocessing
We need to convert raw videos into "Landmark Sequences" (`.npy` files) that our ST-GCN can understand.

**Structure:**
```
/Data
  /WLASL
    /videos
      00001.mp4
      00002.mp4
    WLASL_v0.3.json
```

**Run the Preprocessor:**
We have provided `Module_1_Input_ASL/preprocess_wlasl.py` (see below) to automate this.
It will:
1.  Read each video.
2.  Extract MediaPipe landmarks frame-by-frame.
3.  Save a `.npy` file for each video (e.g., `00001.npy`).

---

## 2. Module 3: Output Synthesis (KSL Gloss -> Motion)

Since **Kannada Sign Language (KSL)** motion datasets are scarce, you will likely need to record your own "Few-Shot" dataset.

### Step 1: Recording
Use the provided `Module_3_Output_KSL/record_ksl.py` script.

**How to use:**
1.  Run `python Module_3_Output_KSL/record_ksl.py`.
2.  Enter the Gloss name (e.g., "NAMASKARA").
3.  Stand in front of the camera.
4.  Press 'R' to record the sign.
5.  Press 'S' to stop and save.

This will create:
-   `dataset/NAMASKARA_001.npy`: The motion data.
-   `dataset/metadata.json`: Mapping of Gloss -> File.

### Step 2: Training the Diffusion Model
Once you have recorded ~50-100 signs:
1.  The Diffusion Model will learn to map the "Text Embedding" of the Gloss to the "Motion Sequence".
2.  You will fine-tune the `MotionDiffusionModel` on this data.

---

## Data Formats

### Input Data (ST-GCN)
-   **Shape**: `(Channels, Frames, Nodes)` -> `(3, T, 543)`
-   **Channels**: X, Y, Z coordinates.
-   **Nodes**: 543 (33 Pose + 468 Face + 21 Left Hand + 21 Right Hand).

### Output Data (Motion Diffusion)
-   **Shape**: `(Frames, Joints * 3)` -> `(T, 162)`
-   **Joints**: We typically use a subset of 54 joints for the avatar skeleton.
