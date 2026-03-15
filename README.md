# Face Mask Detection AI

This project trains a Convolutional Neural Network (CNN) to classify face images into two classes:

- `with_mask`
- `without_mask`

It also includes a real-time webcam app that detects faces with OpenCV and runs the trained model on each detected face.

## Project Structure

```text
face-mask-detection-ai/
├── dataset/
│   ├── with_mask/
│   └── without_mask/
├── src/
│   ├── model.py
│   ├── train.py
│   └── detect.py
├── mask_detector_model.keras
├── requirements.txt
└── README.md
```

## How It Works

### Training pipeline

1. Load images from the dataset.
2. Resize every image to `128x128`.
3. Normalize pixel values to the range `0-1`.
4. Split the dataset into training and testing sets.
5. Apply data augmentation to training images.
6. Train the CNN model.
7. Save the best trained model as `mask_detector_model.keras`.

### Real-time detection pipeline

1. Open the webcam.
2. Detect faces using OpenCV Haar Cascade.
3. Crop each face from the frame.
4. Resize and normalize the face image.
5. Pass it to the trained model.
6. Show `Mask` or `No Mask` with confidence on the screen.

## Model Improvements in This Version

Compared to the original version, the model and training script now include:

- `BatchNormalization`
- `GlobalAveragePooling2D`
- `Dropout`
- `ImageDataGenerator` augmentation
- `EarlyStopping`
- `ReduceLROnPlateau`
- `ModelCheckpoint`

These changes help training become more stable and reduce overfitting.

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python src/train.py
```

What the script does:

- loads the dataset
- prints class counts
- trains the model
- evaluates on the test set
- saves the trained model
- shows training graphs

## Run Real-Time Detection

```bash
python src/detect.py
```

Press `q` to close the webcam window.

If the webcam does not open, change this line in `src/detect.py`:

```python
cap = cv2.VideoCapture(0)
```

to:

```python
cap = cv2.VideoCapture(1)
```

## Next Learning Steps

After you understand this version, a good next step is transfer learning with:

- `MobileNetV2`
- `ResNet50`
- `EfficientNet`
