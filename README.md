# 🏗️ Concrete Crack Detection Using MobileNetV2

An AI-powered computer vision application that detects cracks in concrete surfaces using deep learning and transfer learning with **MobileNetV2**.

The project applies machine learning to civil and structural engineering, exploring automated visual inspection of concrete infrastructure.

## 🚀 Project Overview

Concrete cracks can indicate deterioration and potential structural problems. This project explores how deep learning can assist in identifying visible cracks in concrete surfaces.

A pretrained MobileNetV2 architecture is adapted to classify concrete images into two categories:

- **Positive:** Concrete surface contains cracks.
- **Negative:** Concrete surface contains no visible cracks.

The trained model is integrated into an interactive Streamlit application for image-based predictions.

## 📊 Model Performance

The model achieved **99.90% accuracy** on an 8,000-image validation split.

| Metric | Score |
|---|---:|
| Accuracy | 99.90% |
| Positive Precision | 99.95% |
| Positive Recall | 99.85% |
| Positive F1-score | 99.90% |
| Negative Precision | 99.85% |
| Negative Recall | 99.95% |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Negative | 0.9985 | 0.9995 | 0.9990 |
| Positive | 0.9995 | 0.9985 | 0.9990 |

The validation dataset contains:
- 4,000 negative images.
- 4,000 positive images.
- 8,000 total evaluation images.

## 🧠 Model Architecture

**MobileNetV2 Transfer Learning**

The project uses ImageNet-pretrained MobileNetV2 as the feature extraction backbone.

The classification architecture includes:

1. Image input layer (224 × 224 × 3).
2. Data augmentation.
3. MobileNetV2 preprocessing.
4. Frozen pretrained MobileNetV2 feature extractor.
5. Global Average Pooling.
6. Dropout regularization.
7. Dense layer with 128 neurons and ReLU activation.
8. Dropout layer.
9. Softmax output layer with two classes.

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | MobileNetV2 |
| Input dimensions | 224 × 224 |
| Batch size | 32 |
| Epochs | 15 maximum |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Data augmentation | Flip, Rotation, Zoom, Contrast |
| Class balancing | Class Weights |
| Early stopping | Enabled |
| Learning rate scheduling | ReduceLROnPlateau |

## ✨ Features

- AI-powered concrete crack classification.
- Transfer learning using MobileNetV2.
- Image augmentation and class balancing.
- Model checkpointing and early stopping.
- Prediction confidence scores.
- Class probability visualization.
- Interactive Streamlit interface.
- Support for JPG, JPEG and PNG images.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Streamlit
- NumPy
- Matplotlib
- Scikit-learn
- Pillow

## 📁 Project Structure

```text
Crack-detection/
│
├── archive/
│   ├── Negative/
│   └── Positive/
│
├── app.py
├── train.py
├── test_model.py
├── best_crack_mobilenet.keras
├── crack_mobilenet_final.keras
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Vedline2547/Crack-detection.git
```

### 2. Navigate into the project

```bash
cd Crack-detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## 📸 Application Usage

1. Launch the Streamlit application.
2. Upload a concrete surface image.
3. Click the Analyze Image button.
4. View the predicted classification.
5. Examine prediction confidence and class probabilities.

## 🔬 Model Evaluation

The model was evaluated using classification metrics, including precision, recall, F1-score and accuracy.

External concrete images were also used for additional practical prediction checks.

The reported 99.90% accuracy is based on the validation split, not an independent unseen test set.

## 🔮 Future Improvements

- Grad-CAM visualization for model explainability.
- Crack localization using object detection.
- Pixel-level crack segmentation using U-Net.
- Crack width and length estimation.
- Structural damage severity classification.
- Evaluation using larger, independently collected datasets.

## ⚠️ Disclaimer

This application is intended for preliminary visual crack screening and educational research. It does not replace professional structural inspections, engineering assessments or structural safety certification.

## 👨‍💻 Author

**Vedline Ochieng Odhiambo**

Civil Engineering × AI | Machine Learning | Computer Vision

- GitHub: [@Vedline2547](https://github.com/Vedline2547)
- LinkedIn: [Vedline Ochieng](https://www.linkedin.com/in/vedline-ochieng-025146290/)

---

*Exploring the intersection of artificial intelligence, computer vision and structural engineering.*
