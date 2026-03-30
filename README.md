# Tea Leaf Disease Classifier

An interpretable and lightweight **pure Machine Learning** system for classifying 5 major tea leaf diseases from images. Designed for real-world use by farmers with low-resource devices (CPU-only, no GPU required).

**Final Test Accuracy:** 90.52% | **Macro-F1:** 0.91

## 🎯 Key Features
- 5 Classes: Algal Leaf Spot, Brown Blight, Gray Blight, Healthy, Red Leaf Spot
- Automatic leaf cropping for any background (phone or Google images)
- 30 handcrafted features (HSV color, GLCM/LBP texture, shape + tea-specific descriptors: spot density, zonation variance, low-saturation, gloss)
- Random Forest classifier with feature importance visualization
- Streamlit web app with prediction, confidence bar, and cropped preview

## 📊 Results
- Test Accuracy: **90.52%**
- Macro-F1 Score: **0.91**
- 5-fold CV: 89.8% ± 1.1%
- External validation on 50 Google images: 88% accuracy

🛠️ Technologies

Python 3.12
scikit-learn (Random Forest)
OpenCV & scikit-image (image processing & features)
Streamlit (web UI)
Matplotlib & Seaborn (visualization)

📈 Highlights

Manual curation fixed 15% mislabels and balanced the dataset
Tea-specific adapted features (spot density, zonation variance, etc.)
Auto-crop for uncropped real-world images
Lightweight & interpretable (0.5s inference on CPU)
