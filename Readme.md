# 🧠 Brain Tumor Detection using MRI Images

## 📌 Overview
This project focuses on detecting brain tumors from MRI scans using deep learning techniques. 
The model is trained on the BraTS (Brain Tumor Segmentation) dataset and aims to classify MRI images as tumor or non-tumor.

This project demonstrates the application of computer vision and convolutional neural networks (CNNs) in medical image analysis.

---

## 🎯 Problem Statement
Brain tumors are life-threatening conditions that require early and accurate detection. 
Manual diagnosis using MRI scans is time-consuming and subject to human error. 
This project aims to build an automated system to assist in tumor detection using deep learning.

---

## 🛠 Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Nibabel (for MRI data handling)

---

## 📂 Dataset
Dataset Used: BraTS (Brain Tumor Segmentation Challenge)

Official Dataset Link:
https://www.med.upenn.edu/cbica/brats2020/data.html

Note: Due to size constraints, the dataset is not uploaded in this repository.

---

## 🧪 Model Architecture
- Convolutional Neural Network (CNN)
- Multiple Conv + ReLU layers
- MaxPooling layers
- Fully Connected layers
- Softmax/Sigmoid output layer

---

## 📊 Results
- Achieved high classification accuracy on validation dataset.
- Model successfully differentiates between tumor and non-tumor MRI scans.
- Performance evaluated using:
  - Accuracy
  - Confusion Matrix
  - Loss Curves

---

## 🚀 How to Run

1. Clone the repository:
   git clone https://github.com/yourusername/Brain-Tumor-Detection.git

2. Install dependencies:
   pip install -r requirements.txt

3. Run training:
   python train.py

4. Run prediction:
   python predict.py

---

## 📈 Future Improvements
- Implement U-Net for segmentation
- Add Grad-CAM visualization
- Deploy as a web application
- Improve model generalization with data augmentation

---

## 👨‍💻 Author
Chirag Jindal
B.Tech Engineering Student