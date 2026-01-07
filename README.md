# 🚗 Automatic Number Plate Recognition (ANPR) System
### YOLOv8 + EasyOCR | Video-Based License Plate Recognition

This project implements a **complete end-to-end Automatic Number Plate Recognition (ANPR)** system using **YOLOv8** for license plate detection and **EasyOCR** for text recognition.  
The system is designed to work efficiently on **CPU-based environments**.

---

## 📌 Overview

Given a vehicle video as input, the system:
1. Detects license plates using a fine-tuned YOLOv8 model
2. Crops detected license plate regions
3. Recognizes alphanumeric text using EasyOCR
4. Corrects common OCR misclassifications
5. Stabilizes predictions across frames
6. Outputs an annotated video with detected license plates

---

## 🎯 Motivation

Automatic Number Plate Recognition has real-world applications in:
- Traffic monitoring systems
- Toll collection
- Parking management
- Law enforcement
- Smart city surveillance

This project focuses not just on detection, but on **building a complete, robust pipeline** suitable for real-world scenarios.

---

## 🧠 System Architecture

Input Video
↓
YOLOv8 (License Plate Detection)
↓
Bounding Box Cropping
↓
OCR Preprocessing (Grayscale + Thresholding)
↓
EasyOCR (Text Recognition)
↓
OCR Error Correction
↓
Temporal Stabilization (Majority Voting)
↓
Annotated Output Video


---

## 🛠️ Technologies Used

| Component | Technology |
|--------|-----------|
Object Detection | YOLOv8 (Ultralytics) |
OCR | EasyOCR |
Image Processing | OpenCV |
Deep Learning Backend | PyTorch |
Programming Language | Python |

---

## 📁 Project Structure

license_plate_recognition/
│── anpr.py # Main ANPR pipeline
│── license_plate_best.pt # YOLOv8 trained weights
│── vehicle_video.mp4 # Input video
│── output_with_license.mp4 # Output video (generated)
│── requirements.txt
│── README.md