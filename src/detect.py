import cv2
import numpy as np
from tensorflow.keras.models import load_model


MODEL_PATH = "mask_detector_model.keras"
IMAGE_SIZE = (128, 128)
THRESHOLD = 0.5


def preprocess_face(face):
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, IMAGE_SIZE)
    face = face.astype("float32") / 255.0
    return np.expand_dims(face, axis=0)


model = load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Try changing VideoCapture(0) to VideoCapture(1).")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame from webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        face = frame[y:y + h, x:x + w]
        face_input = preprocess_face(face)

        prediction = model.predict(face_input, verbose=0)[0][0]
        confidence = prediction if prediction > THRESHOLD else 1 - prediction

        if prediction < THRESHOLD:
            label = f"Mask {confidence * 100:.2f}%"
            color = (0, 255, 0)
        else:
            label = f"No Mask {confidence * 100:.2f}%"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

    cv2.imshow("Face Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
