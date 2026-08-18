WaferVision AI - Corrected Code Package

This package contains the corrected code from the conversation.
The code has NOT been executed or compiled.

Project flow:
Input wafer image
 -> synthetic degradation/training
 -> AI restoration
 -> defect detection
 -> visualization/evaluation

Main entry point:
    python main.py

Training:
    python -m training.train_restoration

Expected folders:
    data/clean/
    data/test/
    checkpoints/
    models/

Put the trained restoration checkpoint at:
    checkpoints/wafer_restorer.pth

Put the trained YOLO defect detector at:
    models/wafer_detector.pt

Note:
The restoration model uses scale=1 so training and inference dimensions remain consistent.
True x2/x4 super-resolution requires matching high-resolution training targets.
