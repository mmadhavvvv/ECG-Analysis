# ECG-Analysis 🩺

An advanced 12-lead ECG classification system utilizing Deep Learning to detect cardiovascular conditions from the PTB-XL dataset.

## 🧠 Model Architecture

The core of this project is a **1D Convolutional Neural Network (CNN)** built with TensorFlow/Keras.
- **Layers**: Multiple 1D Conv blocks with Batch Normalization and MaxPooling.
- **Pooling**: Global Average Pooling for variable-length signal support.
- **Classification**: Detects 5 major categories:
  - **NORM**: Normal ECG
  - **MI**: Myocardial Infarction
  - **STTC**: ST/T Change
  - **CD**: Conduction Disturbance
  - **HYP**: Hypertrophy

## 📊 Dataset

Uses the **PTB-XL** dataset, a large clinical ECG dataset containing 21,837 clinical 12-lead ECGs from 18,885 patients.

## 📁 Repository Structure

- `src/`: Deep learning model logic.
  - `model.py`: CNN architecture.
  - `train.py`: Training pipeline.
  - `analyze.py`: Signal analysis utilities.
  - `data_loader_ptbxl.py`: Dataset handling.
- `web/`: Full-stack web application for signal visualization and inference.
  - `backend/`: API for processing ECG data.
  - `frontend/`: User interface for uploading and viewing ECG reports.

## 🚀 Getting Started

1. **Download the Dataset**:
   ```bash
   python src/download_ptbxl.py
   ```
2. **Train the Model**:
   ```bash
   python src/train.py
   ```
3. **Run Web Interface**:
   - Navigate to `web/backend` and start the server.
   - Navigate to `web/frontend` and start the client.

## 🛠️ Tech Stack

- **Machine Learning**: TensorFlow, Keras, NumPy, Pandas, Scikit-learn
- **Data Engineering**: PTB-XL Dataset
- **Web**: Node.js/Python (Backend), React (Frontend)

---
*Disclaimer: This project is for educational and research purposes only and should not be used for medical diagnosis.*
