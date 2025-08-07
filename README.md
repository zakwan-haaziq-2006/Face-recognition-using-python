# 📁 Face Dataset Creation & Recognition System

This project contains two main Python scripts designed for facial dataset creation and facial recognition. It utilizes OpenCV's `haarcascade` model for face detection.

---

## 📌 1. Dataset Creator Script

**Filename:** `face_dataset_creator.py`

**Purpose:**  
Captures images from the webcam, detects faces using Haar Cascade, and stores them in a specified folder. This creates the dataset required for training/recognition.

### 🔧 How It Works:
- Uses OpenCV to access the webcam.
- Loads the Haar Cascade XML file (`haarcascade_frontalface_default.xml`) to detect faces.
- Saves 50 face images of a subject (e.g., "Virat") into a directory under `Datasets/`.

### 📁 Folder Structure:
```
Datasets/
└── Virat/
    ├── 1.png
    ├── 2.png
    └── ... up to 50 images
```

### 🧠 Key Functions:
- `cv2.CascadeClassifier()` – loads the face detection algorithm.
- `cv2.VideoCapture(0)` – opens the webcam.
- `cv2.imwrite()` – saves each detected and resized face image.
- Press `ESC (Esc key)` to exit early.

### ⚙️ Parameters:
- Image Size: `130x100` pixels
- Detection Scale Factor: `1.3`
- Minimum Neighbors: `6`

---

## 📌 2. Face Recognition or Processing Script

**Purpose:**  
Performs real-time face recognition by capturing webcam video and comparing the faces against stored training data.

### 🔍 What It Does:
- Loads training data from previously saved `.npz` file (NumPy format).
- Captures webcam feed, detects faces, and resizes them.
- Uses the Euclidean distance to match detected faces with training samples.
- Displays the recognized name or marks it as unknown.

### 🔧 Technologies:
- Uses **NumPy** arrays for storing and comparing faces.
- Uses the **Haar Cascade** classifier for detection.

### 🧠 Core Logic:
- Face detection → resizing → flattening → distance calculation → name display.

---

## 📦 Requirements

Install dependencies using pip:
```bash
pip install opencv-python numpy
```

---

## 🚀 How to Run

### Step 1: Create Dataset
```bash
python face_dataset_creator.py
```

### Step 2: Run Recognition Script
```bash
python face_recognition.py
```

---

## 📄 Notes:
- Ensure `haarcascade_frontalface_default.xml` is in the same directory as the script.
- The folder `Datasets` must be present or will be created by the script.
- The scripts assume you're using a connected webcam.