# rebuild_features.py
import os
import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from pathlib import Path

def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None: return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    norm = img / 255.0
    gray = np.mean(norm, axis=2)

    # Color (HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    color_feats = [np.mean(hsv[:,:,i]) for i in range(3)] + [np.std(hsv[:,:,i]) for i in range(3)]

    # Texture GLCM
    g = (gray * 255).astype('uint8')
    glcm = graycomatrix(g, [1], [0], 256, True, True)
    props = ['contrast','dissimilarity','homogeneity','energy','correlation']
    texture_feats = [graycoprops(glcm, p)[0,0] for p in props]

    # Texture LBP
    lbp = local_binary_pattern(g, 8, 2, 'uniform')  # Increased R=2 for fuzzy/velvety
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0,10), density=True)

    # Shape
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

    # New Features for Selection
    # 1. Spot density (for Red/Algal circles)
    contours, _ = cv2.findContours((gray * 255).astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_spots = [c for c in contours if 5 < cv2.contourArea(c) < 50]
    spot_density = len(small_spots) / (gray.shape[0] * gray.shape[1])

    # 2. Zonation variance (for Brown/Gray rings)
    sobel_x = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    zonation_var = np.std(edge_mag)

    # 3. Low-saturation score (for Gray bleach)
    low_sat = np.sum(hsv[:,:,1] < 50) / hsv[:,:,1].size

    # 4. Gloss score (for Healthy shine)
    high_v = np.sum(hsv[:,:,2] > 200) / hsv[:,:,2].size

    feats = np.hstack([feats, [spot_density, zonation_var, low_sat, high_v]])

    return feats

# Check balance
data_dir = r"D:\tea_leaf_ieee\data"
class_names = sorted([d.name for d in Path(data_dir).iterdir() if d.is_dir()])
print("Class balance:")
for cls in class_names:
    cls_path = Path(data_dir) / cls
    count = len(list(cls_path.glob("*.jpg"))) + len(list(cls_path.glob("*.png")))
    print(f"{cls}: {count} images")

# Rebuild features
X, y = [], []
for idx, cls in enumerate(class_names):
    cls_path = Path(data_dir) / cls
    for img_path in cls_path.glob("*.jpg"):
        feats = extract_features(str(img_path))
        if feats is not None:
            X.append(feats)
            y.append(idx)
    for img_path in cls_path.glob("*.png"):
        feats = extract_features(str(img_path))
        if feats is not None:
            X.append(feats)
            y.append(idx)

X = np.array(X)
y = np.array(y)

joblib.dump(X, "X_features.pkl")
joblib.dump(y, "y_labels.pkl")
joblib.dump(class_names, "class_names.pkl")

print(f"\nRebuilt: {X.shape[0]} images → {X.shape[1]} features")
print("Files saved: X_features.pkl, y_labels.pkl, class_names.pkl")