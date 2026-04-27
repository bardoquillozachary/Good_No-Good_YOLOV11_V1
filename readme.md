# ⚡ YOLOv11 Wire Defect Inspector

An automated computer vision system built with Streamlit and YOLOv11 to detect and classify defects in heat-shrink wire joints. 

## 🧠 Model Performance
This Object Detection model was trained on a custom dataset of heat-shrink joints.
* **Architecture:** YOLOv11 (Nano)
* **mAP50:** 0.989
* **mAP50-95:** 0.884
* **Augmentations Applied:** Crop (0-15%), Rotation (±5°), Brightness (±15%), Blur (1.3px), Noise (5%).

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone [https://github.com/YourUsername/wire-defect-detector.git](https://github.com/YourUsername/wire-defect-detector.git)
cd wire-defect-detector