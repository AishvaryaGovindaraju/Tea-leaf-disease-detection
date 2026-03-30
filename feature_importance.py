# feature_importance.py - Generates Fig. 7 for your IEEE paper
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Check if model exists; if not, quick train
try:
    rf = joblib.load("tea_disease_model.pkl")
    print("Model loaded!")
except FileNotFoundError:
    print("Model missing—quick training...")
    X = joblib.load("X_features.pkl")
    y = joblib.load("y_labels.pkl")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    joblib.dump(rf, "tea_disease_model.pkl")
    print("Model trained & saved!")

# Feature names (your 30 features)
feature_names = [
    'HSV Hue Mean', 'HSV Sat Mean', 'HSV Val Mean', 'HSV Hue Std', 'HSV Sat Std', 'HSV Val Std',
    'GLCM Contrast', 'GLCM Dissimilarity', 'GLCM Homogeneity', 'GLCM Energy', 'GLCM Correlation',
    'LBP Bin 1', 'LBP Bin 2', 'LBP Bin 3', 'LBP Bin 4', 'LBP Bin 5', 'LBP Bin 6', 'LBP Bin 7', 'LBP Bin 8', 'LBP Bin 9', 'LBP Bin 10',
    'Area', 'Perimeter', 'Circularity', 'Solidity', 'Contour Length',
    'Spot Density', 'Zonation Var', 'Low-Sat Score', 'Gloss Score'
]

# Get importance
importance = rf.feature_importances_

# Top 15 for bar plot (sorted)
top_indices = np.argsort(importance)[-15:][::-1]
top_importance = importance[top_indices]
top_names = [feature_names[i] for i in top_indices]

# Plot
plt.figure(figsize=(10, 8))
sns.barplot(x=top_importance, y=top_names, palette='viridis')
plt.title("Top 15 Feature Importance (Random Forest Gini)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("fig7_importance.png", dpi=300, bbox_inches='tight')
plt.show()
print("fig7_importance.png saved! Ready for paper.")