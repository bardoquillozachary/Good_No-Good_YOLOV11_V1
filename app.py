import streamlit as st
import cv2
from PIL import Image
import numpy as np
from ultralytics import YOLO
import os

# ── PAGE CONFIG & CSS ────────────────────────────────────────
st.set_page_config(
    page_title="Wire Heat-Shrink Inspector (YOLOv11 Detection)",
    layout="wide",
    page_icon="⚡"
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Inter:wght@400;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #0d1117; color: #e6edf3; }
  .stApp { background-color: #0d1117; }
  .inspector-title { font-family: 'Share Tech Mono', monospace; font-size: 1.6rem; color: #58a6ff; letter-spacing: 2px; border-bottom: 1px solid #21262d; padding-bottom: 0.5rem; margin-bottom: 1rem; }
  .badge-pass { display: inline-block; padding: 6px 18px; background: #0d2d1a; border: 1.5px solid #2ea043; border-radius: 6px; color: #3fb950; font-family: 'Share Tech Mono', monospace; font-size: 1.1rem; letter-spacing: 1px; }
  .badge-fail { display: inline-block; padding: 6px 18px; background: #2d0d0d; border: 1.5px solid #da3633; border-radius: 6px; color: #f85149; font-family: 'Share Tech Mono', monospace; font-size: 1.1rem; letter-spacing: 1px; }
  .badge-wait { display: inline-block; padding: 6px 18px; background: #1f1f1f; border: 1.5px solid #555; border-radius: 6px; color: #aaa; font-family: 'Share Tech Mono', monospace; font-size: 1.1rem; letter-spacing: 1px; }
  .metric-card { background: #161b22; border: 1px solid #21262d; border-radius: 8px; padding: 14px 20px; margin-bottom: 8px; }
  .metric-label { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }
  .metric-value { font-family: 'Share Tech Mono', monospace; font-size: 1.4rem; color: #e6edf3; }
</style>
""", unsafe_allow_html=True)

# ── YOLO MODEL LOADER ────────────────────────────────────────
@st.cache_resource
def load_model():
    # It will use the ONNX file for faster CPU performance if available
    for model_name in ["best.onnx", "best.pt"]:
        if os.path.exists(model_name):
            st.sidebar.success(f"✅ Loaded Model: {model_name}")
            return YOLO(model_name)
    
    st.error("⛔ No model found. Place best.pt or best.onnx next to app.py")
    return None

model = load_model()

# ── PREDICTION LOGIC ─────────────────────────────────────────
def process_frame(frame):
    """Passes the full image to YOLO, draws boxes, and extracts the result."""
    # Run YOLO detection (conf=0.5 means it only shows boxes it is 50%+ sure about)
    results = model(frame, conf=0.5, verbose=False)
    
    # YOLO automatically draws the bounding boxes and labels on the image for us!
    annotated_frame = results[0].plot()
    
    status = "wait"
    highest_conf = 0.0
    label_text = "No Wire Detected"
    
    # Check if YOLO found any boxes
    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            conf = box.conf[0].item()
            cls_idx = int(box.cls[0].item())
            class_name = results[0].names[cls_idx].lower()
            
            # Logic: If it sees ANY "no_good" defect, the entire wire fails.
            if "no" in class_name:
                status = "ng"
                highest_conf = conf
                label_text = f"FAIL ({conf*100:.1f}%)"
                break # Stop checking, we found a defect
            elif "good" in class_name and status != "ng":
                status = "good"
                highest_conf = conf
                label_text = f"PASS ({conf*100:.1f}%)"
                
    return annotated_frame, status, label_text, highest_conf

# ── SIDEBAR & UI ─────────────────────────────────────────────
st.sidebar.markdown("## ⚙️ Controls")
mode = st.sidebar.radio("Mode", ["📂 Image Upload", "📹 Live Camera"], label_visibility="collapsed")
camera_index = st.sidebar.number_input("Camera Index", min_value=0, max_value=10, value=0, step=1)

st.markdown('<div class="inspector-title">⚡ YOLO WIRE DETECTOR</div>', unsafe_allow_html=True)

if model is None: st.stop()

# ── IMAGE UPLOAD MODE ────────────────────────────────────────
if "Image Upload" in mode:
    col_left, col_right = st.columns([1.5, 1], gap="large")
    with col_left:
        uploaded = st.file_uploader("Drop a wire image here", type=["jpg", "jpeg", "png"])

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        annotated_frame, status, text, conf = process_frame(frame)
        
        # UI Rendering
        with col_left:
            st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), caption="YOLO Detection", use_column_width=True)
            
        with col_right:
            st.markdown("<br>", unsafe_allow_html=True)
            if status == "good":
                st.markdown(f'<div class="badge-pass">✅ &nbsp; {text}</div><br><br>', unsafe_allow_html=True)
            elif status == "ng":
                st.markdown(f'<div class="badge-fail">❌ &nbsp; {text}</div><br><br>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="badge-wait">⏳ &nbsp; {text}</div><br><br>', unsafe_allow_html=True)
            
            if status != "wait":
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">Detection Confidence</div>
                  <div class="metric-value">{conf:.4f}</div>
                </div>""", unsafe_allow_html=True)

# ── LIVE CAMERA MODE ─────────────────────────────────────────
else:
    col_feed, col_status = st.columns([1.5, 1], gap="large")
    with col_feed:
        frame_placeholder = st.empty()
        stop_btn = st.button("⏹ Stop Camera", type="primary")
        
    with col_status:
        result_placeholder = st.empty()
        conf_placeholder = st.empty()

    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        st.error(f"Cannot open camera {camera_index}")
    else:
        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret: break
            
            annotated_frame, status, text, conf = process_frame(frame)
            
            # Display live feed with YOLO boxes drawn on it
            frame_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
            
            # Update Status UI
            if status == "good":
                result_placeholder.markdown(f'<div class="badge-pass">✅ &nbsp; {text}</div>', unsafe_allow_html=True)
            elif status == "ng":
                result_placeholder.markdown(f'<div class="badge-fail">❌ &nbsp; {text}</div>', unsafe_allow_html=True)
            else:
                result_placeholder.markdown(f'<div class="badge-wait">⏳ &nbsp; {text}</div>', unsafe_allow_html=True)
            
            if status != "wait":
                conf_placeholder.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">Detection Confidence</div>
                  <div class="metric-value">{conf:.4f}</div>
                </div>""", unsafe_allow_html=True)
            else:
                conf_placeholder.empty()

        cap.release()
        st.info("Camera stopped.")