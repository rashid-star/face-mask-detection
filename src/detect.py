import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("mask_detector_model.keras")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(1)

while True:

    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(face, (128,128))

        face = face / 255.0

        face = np.reshape(face, (1,128,128,3))

        prediction = model.predict(face)[0][0]

        confidence = prediction if prediction > 0.5 else 1 - prediction

        if prediction < 0.5:
            label = f"Mask {confidence*100:.2f}%"
            color = (0,255,0)
        else:
            label = f"No Mask {confidence*100:.2f}%"
            color = (0,0,255)

        cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)

        cv2.putText(frame,label,(x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,color,2)

    cv2.imshow("Face Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()