# 😷 Face Mask Detection AI

Face Mask Detection AI is a **Computer Vision and Deep Learning project** that detects whether a person is wearing a face mask using a **Convolutional Neural Network (CNN)**.

The system uses **OpenCV** for real-time face detection and a **TensorFlow/Keras CNN model** trained on a dataset of masked and unmasked faces.

The trained model predicts whether a detected face is wearing a mask and displays the result in real time using the system webcam.

This project demonstrates how **deep learning models can be integrated with computer vision pipelines to build real-time AI applications.**

---

# 🚀 Features

• Real-time face detection using webcam
• CNN-based mask classification
• Deep learning model trained using TensorFlow/Keras
• Confidence score prediction
• Image preprocessing and normalization
• Real-time prediction overlay on webcam video
• Modular project structure suitable for scaling

---

# 🧠 How the System Works

The application follows a **computer vision inference pipeline**.

User opens the webcam → faces are detected → each face is passed to the CNN model → the model predicts whether a mask is present.

### AI Pipeline

```
Webcam Input
      │
      ▼
OpenCV Face Detection
      │
      ▼
Face Cropping
      │
      ▼
Image Preprocessing
(Resize + Normalize)
      │
      ▼
CNN Model Prediction
      │
      ▼
Mask / No Mask Classification
      │
      ▼
Display Result with Confidence Score
```

---

# 🧱 Project Architecture

```
face-mask-detection-ai
│
├── dataset
│   ├── with_mask
│   └── without_mask
│
├── src
│   ├── train.py
│   ├── model.py
│   └── detect.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 📂 Dataset

The dataset contains two categories of images:

| Class        | Description          |
| ------------ | -------------------- |
| with_mask    | Faces wearing a mask |
| without_mask | Faces without a mask |

Images are resized to **128 × 128 pixels** before training.

Dataset preprocessing steps:

• Image loading using OpenCV
• Image resizing
• Pixel normalization
• Train-test split

Example structure:

```
dataset
│
├── with_mask
│   ├── image1.jpg
│   ├── image2.jpg
│
└── without_mask
    ├── image1.jpg
    ├── image2.jpg
```

---

# 🧠 Deep Learning Model

The model used in this project is a **Convolutional Neural Network (CNN)** designed for binary image classification.

### CNN Architecture

```
Input Image (128x128x3)

Conv2D (32 filters)
ReLU Activation
MaxPooling

Conv2D (64 filters)
ReLU Activation
MaxPooling

Conv2D (128 filters)
ReLU Activation
MaxPooling

Flatten Layer

Dense Layer (128 neurons)
Dropout Layer

Output Layer (Sigmoid)
```

---

# ⚙️ Training Process

The training pipeline performs the following steps:

1. Load dataset images
2. Resize images to 128×128
3. Normalize pixel values (0–1)
4. Split dataset into training and testing sets
5. Train CNN model using TensorFlow/Keras
6. Evaluate model performance
7. Save trained model for inference

Example training output:

```
Training samples: 6042
Testing samples: 1511

Test Accuracy: 0.95
```

The trained model is saved as:

```
mask_detector_model.keras
```

---

# 🖥️ Real-Time Face Mask Detection

The application uses **OpenCV Haar Cascade Face Detection** to detect faces in webcam frames.

For each detected face:

1. Face is cropped from the frame
2. Image is resized to 128×128
3. Pixel values are normalized
4. The CNN model predicts mask presence
5. A bounding box and label are displayed

Example output:

```
Mask 97.45%
No Mask 92.31%
```

Green box → Mask detected
Red box → No mask detected

---

# 📦 Installation

Clone the repository:

```
git clone https://github.com/YOUR_USERNAME/face-mask-detection-ai.git
```

Navigate to the project folder:

```
cd face-mask-detection-ai
```

Create virtual environment (optional):

```
python -m venv venv
```

Activate environment:

Windows

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# ▶️ Training the Model

Run:

```
python src/train.py
```

The script will:

• preprocess dataset
• train CNN model
• evaluate accuracy
• save the trained model

---

# 🎥 Run Real-Time Detection

Run:

```
python src/detect.py
```

The webcam will start and display predictions for detected faces.

Press **Q** to exit.

---

# 🧰 Tech Stack

Programming Language

Python

Deep Learning Framework

TensorFlow / Keras

Computer Vision

OpenCV

Data Processing

NumPy

Machine Learning Utilities

Scikit-learn

---

# 📊 Model Performance

Test Accuracy achieved:

**~95–96%**

This performance is achieved using a basic CNN architecture without advanced techniques such as transfer learning.

---

# 🔮 Future Improvements

Possible upgrades for the project:

• Use MobileNetV2 or ResNet for higher accuracy
• Deploy as a web application using Streamlit
• Add multi-face tracking
• Optimize for edge devices
• Deploy using Docker or cloud platforms

---

# 👨‍💻 Author

**Khan Hammad Abdul Wahab**

AI / Machine Learning Enthusiast
Focused on building real-world AI applications using Python, Deep Learning, and modern AI frameworks.