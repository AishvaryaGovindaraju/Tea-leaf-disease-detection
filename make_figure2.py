# make_figure2.py - Creates Figure 2 for IEEE paper (NO CHANGES TO PROJECT)
import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern  # FIXED: skimage

# CHANGE THIS: Your test image (Google brown blight saved here)
input_image = "test_red_leaf_spot.jpg"  # Save image in folder first

# Load model
rf = joblib.load("tea_disease_model.pkl")
class_names = joblib.load("class_names.pkl")

# Load image
orig = cv2.imread(input_image)
orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)

# 1. Auto-crop
def auto_crop(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return img
    largest = max(contours, key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(largest)
    pad = 30
    x = max(0, x-pad); y = max(0, y-pad)
    w = min(img.shape[1]-x, w+2*pad)
    h = min(img.shape[0]-y, h+2*pad)
    return img[y:y+h, x:x+w]

cropped = auto_crop(orig.copy())

# 2. Spot density heatmap
gray_crop = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
edges = cv2.Canny(gray_crop, 50, 150)
spot_heatmap = cv2.applyColorMap(edges, cv2.COLORMAP_HOT)

# 3. Full feature extraction (copy from your rebuild_features.py)
def extract_features(img):
    img = cv2.resize(img, (224, 224))
    norm = img / 255.0
    gray = np.mean(norm, axis=2)

    # Color
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    color = [np.mean(hsv[:,:,i]) for i in range(3)] + [np.std(hsv[:,:,i]) for i in range(3)]

    # GLCM (FIXED: skimage)
    g = (gray * 255).astype('uint8')
    glcm = graycomatrix(g, [1], [0], 256, True, True)
    props = ['contrast','dissimilarity','homogeneity','energy','correlation']
    texture = [graycoprops(glcm, p)[0,0] for p in props]

    # LBP
    lbp = local_binary_pattern(g, 8, 2, 'uniform')
    hist, _ = np.histogram(lbp, bins=10, range=(0,10), density=True)

    # Shape
    mask = (gray > 0.1).astype('uint8')
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape = [0,0,0,0,0]
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True) or 1
        circ = 4*np.pi*area/(peri**2)
        hull_area = cv2.contourArea(cv2.convexHull(c)) or 1
        solidity = area/hull_area
        shape = [area, peri, circ, solidity, len(c)]

    # New features (spot, zonation, low-sat, gloss)
    contours, _ = cv2.findContours((gray * 255).astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_spots = [c for c in contours if 5 < cv2.contourArea(c) < 50]
    spot_density = len(small_spots) / (gray.shape[0] * gray.shape[1])

    sobel_x = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    zonation_var = np.std(edge_mag)

    low_sat = np.sum(hsv[:,:,1] < 50) / hsv[:,:,1].size
    high_v = np.sum(hsv[:,:,2] > 200) / hsv[:,:,2].size

    return np.hstack([color, texture, hist, shape, [spot_density, zonation_var, low_sat, high_v]])

# 4. Prediction
feats = extract_features(cropped).reshape(1, -1)
proba = rf.predict_proba(feats)[0]
pred = class_names[np.argmax(proba)]
conf = np.max(proba)

# 4-Panel Figure
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
axs[0,0].imshow(orig)
axs[0,0].set_title("(a) Original Image")
axs[0,0].axis('off')

axs[0,1].imshow(cropped)
axs[0,1].set_title("(b) Auto-Cropped ROI")
axs[0,1].axis('off')

axs[1,0].imshow(spot_heatmap)
axs[1,0].set_title("(c) Spot Density Heatmap")
axs[1,0].axis('off')

axs[1,1].text(0.5, 0.5, f"Prediction: {pred}\nConfidence: {conf:.1%}", ha='center', va='center', fontsize=18, bbox=dict(boxstyle="round", facecolor="lightgreen"))
axs[1,1].set_title("(d) Prediction + Confidence")
axs[1,1].axis('off')

plt.tight_layout()
plt.savefig("figure2_qualitative.png", dpi=300, bbox_inches='tight')
print("Figure 2 saved as figure2_qualitative.png - READY FOR PAPER!")