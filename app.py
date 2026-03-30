# app.py - FINAL 30 FEATURES VERSION (matches your 90.52% model)
import streamlit as st
import joblib
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

# Load model
@st.cache_resource
def load_model():
    rf = joblib.load("tea_disease_model.pkl")
    class_names = joblib.load("class_names.pkl")
    return rf, class_names

rf, class_names = load_model()

# Auto-crop leaf
def auto_crop_leaf(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_rgb
    largest = max(contours, key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(largest)
    pad = 30
    x = max(0, x-pad); y = max(0, y-pad)
    w = min(img_rgb.shape[1]-x, w+2*pad)
    h = min(img_rgb.shape[0]-y, h+2*pad)
    return img_rgb[y:y+h, x:x+w]

# Extract features (EXACTLY 30 - matches your 90.52% model)
def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None: return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Auto-crop
    cropped = auto_crop_leaf(img)
    
    # Resize
    cropped = cv2.resize(cropped, (224, 224))
    norm = cropped / 255.0
    gray = np.mean(norm, axis=2)

    # Color (6)
    hsv = cv2.cvtColor(cropped, cv2.COLOR_RGB2HSV)
    color_feats = [np.mean(hsv[:,:,i]) for i in range(3)] + [np.std(hsv[:,:,i]) for i in range(3)]

    # GLCM (5)
    g = (gray * 255).astype('uint8')
    glcm = graycomatrix(g, [1], [0], levels=256, symmetric=True, normed=True)
    props = ['contrast','dissimilarity','homogeneity','energy','correlation']
    texture_feats = [graycoprops(glcm, p)[0,0] for p in props]

    # LBP (10)
    lbp = local_binary_pattern(g, 8, 2, 'uniform')  # R=2 for fuzzy/velvety spots
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0,10), density=True)

    # Shape (5)
    mask = (gray > 0.1).astype('uint8')
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape_feats = [0,0,0,0,0]
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True) or 1
        circ = 4*np.pi*area/(peri**2)
        hull_area = cv2.contourArea(cv2.convexHull(c)) or 1
        solidity = area/hull_area
        shape_feats = [area, peri, circ, solidity, len(c)]

    feats = np.hstack([color_feats, texture_feats, lbp_hist, shape_feats])

    # NEW 4 FEATURES (total 30)
    # 1. Spot density
    contours, _ = cv2.findContours((gray * 255).astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_spots = [c for c in contours if 5 < cv2.contourArea(c) < 50]
    spot_density = len(small_spots) / (gray.shape[0] * gray.shape[1])

    # 2. Zonation variance
    sobel_x = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    zonation_var = np.std(edge_mag)

    # 3. Low-saturation
    low_sat = np.sum(hsv[:,:,1] < 50) / hsv[:,:,1].size

    # 4. Gloss
    high_v = np.sum(hsv[:,:,2] > 200) / hsv[:,:,2].size

    feats = np.hstack([feats, [spot_density, zonation_var, low_sat, high_v]])
    return feats

# UI
st.set_page_config(page_title="Tea Leaf AI", layout="wide")
st.title("Tea Leaf Disease Classifier")
st.write("Upload any tea leaf image — auto-crops & predicts with 90%+ accuracy!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    temp_path = "temp.jpg"
    Image.open(uploaded_file).save(temp_path)
    
    # Original
    st.image(uploaded_file, caption="Original Image", use_container_width=True)  # FIXED
    
    with st.spinner("Auto-cropping & analyzing..."):
        feats = extract_features(temp_path)
        if feats is None:
            st.error("Image load failed.")
            st.stop()
        
        # Show cropped
        cropped_img = cv2.imread(temp_path)
        cropped_img = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
        cropped = auto_crop_leaf(cropped_img)
        st.image(cropped, caption="Auto-Cropped Leaf", use_container_width=True)  # FIXED + SHOW CROPPED
        
        feats = feats.reshape(1, -1)
        probas = rf.predict_proba(feats)[0]
        pred_idx = np.argmax(probas)
        confidence = probas[pred_idx]

    st.success(f"**Disease:** {class_names[pred_idx]} | **Confidence:** {confidence:.1%}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(class_names, probas, color='lightblue')
    bars[pred_idx].set_color('green')
    ax.set_xlim(0, 1)
    ax.set_title("Disease Probabilities")
    for i, v in enumerate(probas):
        ax.text(v + 0.01, i, f"{v:.1%}", va='center')
    st.pyplot(fig)

st.info("**Tip:** Google 'Red leaf spot tea leaf' → upload → 90%+ confidence!")