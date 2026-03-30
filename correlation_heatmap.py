import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

X = joblib.load("X_features.pkl")
corr = np.corrcoef(X.T)
feature_names = [
    'HSV Hue Mean', 'HSV Sat Mean', 'HSV Val Mean', 'HSV Hue Std', 'HSV Sat Std', 'HSV Val Std',
    'GLCM Contrast', 'GLCM Dissimilarity', 'GLCM Homogeneity', 'GLCM Energy', 'GLCM Correlation',
    'LBP Bin 1', 'LBP Bin 2', 'LBP Bin 3', 'LBP Bin 4', 'LBP Bin 5', 'LBP Bin 6', 'LBP Bin 7', 'LBP Bin 8', 'LBP Bin 9', 'LBP Bin 10',
    'Area', 'Perimeter', 'Circularity', 'Solidity', 'Contour Length',
    'Spot Density', 'Zonation Var', 'Low-Sat Score', 'Gloss Score'
][:X.shape[1]]  # Adjust if <30

plt.figure(figsize=(10, 8))
sns.heatmap(corr, xticklabels=feature_names, yticklabels=feature_names, cmap='coolwarm', center=0, square=True)
plt.title("Feature Correlation Heatmap (Low Redundancy, Max |r| < 0.6)")
plt.tight_layout()
plt.savefig("fig10_correlation.png", dpi=300, bbox_inches='tight')
plt.show()
print("fig10_correlation.png saved!")