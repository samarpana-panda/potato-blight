# 🥔 Potato Leaf Disease Classification with Uncertainty Quantification

A deep learning pipeline that classifies potato leaf images as **Healthy**, **Early Blight**, or **Late Blight** using transfer learning, while also quantifying *how confident* each prediction really is using **Monte Carlo Dropout**, and visualizing *what the model is looking at* using **Grad-CAM**.

> ⚠️ **Status: Prototype / Not production-ready.** See [Limitations](#-known-limitations) below — most notably, poor recall on the Healthy class due to dataset imbalance.

---

## 📖 Overview

Early Blight (*Alternaria solani*) and Late Blight (*Phytophthora infestans*) are two of the most damaging potato diseases, and they require different treatments — misdiagnosis wastes money and crops. This project builds an image classifier to automate diagnosis, and goes a step further by telling you when it *isn't sure*, so uncertain cases can be flagged for human review instead of trusted blindly.

**Three components:**
1. **Classification** — MobileNetV2 (transfer learning) fine-tuned on the PlantVillage potato leaf dataset
2. **Uncertainty Quantification** — Monte Carlo Dropout (30 stochastic forward passes at inference) to estimate prediction confidence
3. **Interpretability** — Grad-CAM heatmaps to visualize which leaf regions drove each prediction

---

## ✨ Features

- 🧠 Transfer learning with a frozen MobileNetV2 backbone + lightweight custom head
- 🎲 MC Dropout uncertainty estimation with a configurable confidence threshold
- 🔥 Grad-CAM visual explanations overlaid on the original leaf image
- 📊 Full classification report, training curves, and per-sample uncertainty breakdown
- 🚦 Automatic flagging of low-confidence predictions for expert review

---

## 📊 Results

| Metric | Value |
|---|---|
| Validation Accuracy | **94%** |
| Precision (weighted avg) | 0.94 |
| Recall (weighted avg) | 0.94 |
| F1-score (weighted avg) | 0.93 |

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Early Blight | 0.99 | 0.96 | 0.98 | 200 |
| Late Blight | 0.89 | 0.99 | 0.94 | 200 |
| Healthy | 1.00 | **0.42** | 0.59 | 31 |

**MC Dropout example** (Early Blight sample, 30 stochastic passes):
- Prediction: Early Blight ✅ (correct)
- Confidence: 99.95%
- Uncertainty (Std Dev): ±0.09%
- Status: **CONFIDENT** (below the 15% flagging threshold)

---

## 🗂️ Dataset

- **Source:** [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) (Kaggle)
- **Classes:** `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`
- **Size:** ~2,000 images
- **Split:** 80% train / 20% validation
- **Note:** Images are studio-quality — single leaf, uniform background, controlled lighting. This does **not** reflect real field conditions (see limitations).

---

## 🏗️ Methodology

### Preprocessing & Augmentation
- Resized to 224×224, normalized to [0,1]
- Augmentation on training data: rotation (±30°), width/height shift (±20%), shear (±20%), zoom (±20%), horizontal flip

### Model Architecture
```
MobileNetV2 (frozen, ImageNet weights)
    → GlobalAveragePooling2D
    → Dense(128, activation='relu')
    → Dropout(0.3)          # kept active at inference for MC Dropout
    → Dense(3, activation='softmax')
```

### Training
- Optimizer: Adam (lr=0.001)
- Loss: Categorical cross-entropy
- Epochs: 12, Batch size: 32

### Uncertainty Quantification (MC Dropout)
Dropout is kept active at inference (`training=True`), and the model runs **30 stochastic forward passes** per image. The mean prediction is the final output; the standard deviation across passes is the uncertainty score. Predictions with std dev **> 15%** are flagged as uncertain and recommended for human review.

### Interpretability (Grad-CAM)
Gradients from the final convolutional layer (`Conv_1`) are used to generate a heatmap highlighting the image regions most responsible for the prediction, overlaid on the original leaf image.

---

## 🚀 Getting Started

### Requirements
```
tensorflow
numpy
matplotlib
opencv-python
scikit-learn
```

### Running
This project was built and run in **Google Colab** with the dataset mounted from Google Drive.

1. Open `potato_monte_carlo.ipynb` in Colab
2. Mount your Google Drive and set `DRIVE_DATA_PATH` to your dataset folder (expects subfolders `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`)
3. Run all cells — this will organize the data, train the model, evaluate it, and generate MC Dropout + Grad-CAM visualizations

---

## ⚠️ Known Limitations

- **Healthy class recall is only 42%** — the model misclassifies most healthy leaves as diseased, due to severe class imbalance (31 healthy vs. 200 per disease class in validation). **This alone makes the model unsuitable for production use as-is.**
- **Early vs. Late Blight confusion** — Late Blight precision is 0.89; the two diseases produce visually similar lesions and RGB imagery alone may not fully separate them.
- **Lab-to-field generalization gap** — trained only on clean studio images; real farm photos (cluttered backgrounds, variable lighting, multiple leaves) will likely see accuracy drop well below 94%.
- A harmless Keras `UserWarning` appears during MC Dropout inference calls — it does not affect correctness.

---

## 🔭 Roadmap

| Issue | Immediate Fix | Long-Term Solution |
|---|---|---|
| Healthy class recall | Add class weights to the loss function | Collect more healthy samples / oversampling (SMOTE) |
| Early vs. Late Blight confusion | Ensemble of models | Hyperspectral / NIR / thermal imaging |
| Lab-to-field gap | Test on field images | Collect and label a real-world field dataset |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Framework | TensorFlow / Keras |
| Base Model | MobileNetV2 (ImageNet weights) |
| Data Processing | NumPy, Pandas, OpenCV |
| Visualization | Matplotlib, Seaborn |
| Uncertainty | Monte Carlo Dropout |
| Interpretability | Grad-CAM |
| Environment | Google Colab (GPU) |

---

## 📄 Full Report

A detailed write-up with methodology, results, discussion, and references is available in [`Potato_Disease_Classification_Report.docx`](./Potato_Disease_Classification_Report.docx).

---

## 📚 References

- Gal, Y., & Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- Sandler, M., et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- Hughes, D. P., & Salathé, M. (2015). *An Open Access Repository of Images on Plant Health to Enable the Development of Mobile Disease Diagnostics.* arXiv:1511.08060.

---

## 📝 License

Add your license of choice here (e.g. MIT).
