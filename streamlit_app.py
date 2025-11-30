import streamlit as st
from PIL import Image
from src.predict import predict_image
from src.yolo_inference import load_yolo, yolo_detect
import numpy as np
import os

st.title("Bird vs Drone Classification (PyTorch)")

uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded image", use_column_width=True)

    label = predict_image(img)
    st.success(f"Prediction: {label.upper()}")

    if st.checkbox("Run YOLO detection (optional)"):
        if not os.path.exists("models/yolo_best.pt"):
            st.error("YOLO weights not found!")
        else:
            model = load_yolo()
            yimg = np.array(img)
            result = yolo_detect(model, yimg)
            st.image(result, caption="YOLOv8 Detection")
