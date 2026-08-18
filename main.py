import os
import cv2

from inference.pipeline import WaferVisionPipeline
from inference.visualization import (
    draw_detections,
    create_difference_map
)

RESTORATION_MODEL = "checkpoints/wafer_restorer.pth"
DETECTOR_MODEL = "models/wafer_detector.pt"
INPUT_IMAGE = "data/test/wafer.png"
OUTPUT_DIRECTORY = "outputs"

def main():
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

    print("==============================")
    print("       WAFERVISION AI")
    print("==============================")
    print("Loading restoration model...")

    pipeline = WaferVisionPipeline(
        restoration_model=RESTORATION_MODEL,
        detector_model=DETECTOR_MODEL
    )

    print("Processing wafer image...")
    result = pipeline.run(INPUT_IMAGE)

    original = result["original"]
    restored = result["restored"]
    detections = result["detections"]

    annotated = draw_detections(restored, detections)
    difference = create_difference_map(original, restored)

    cv2.imwrite(
        os.path.join(OUTPUT_DIRECTORY, "original.png"),
        original
    )
    cv2.imwrite(
        os.path.join(OUTPUT_DIRECTORY, "restored.png"),
        restored
    )
    cv2.imwrite(
        os.path.join(OUTPUT_DIRECTORY, "defect_detection.png"),
        annotated
    )
    cv2.imwrite(
        os.path.join(OUTPUT_DIRECTORY, "difference_map.png"),
        difference
    )

    print("\nProcessing completed.")
    print("Detected defects:", len(detections))
    print("Outputs saved to:", OUTPUT_DIRECTORY)

if __name__ == "__main__":
    main()
