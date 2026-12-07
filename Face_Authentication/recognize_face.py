
import cv2
import numpy as np
import os

# =====================================
# 1. LOAD TRAINED MODEL
# =====================================

MODEL_PATH = os.path.join(
    "trainer",
    "face_model.yml"
)

LABEL_PATH = os.path.join(
    "trainer",
    "labels.npz"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Face model not found!")

if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError("Labels file not found!")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

# Load registered names
data = np.load(LABEL_PATH)

registered_ids = data["ids"]
registered_names = data["names"]

name_map = {
    int(person_id): str(name)
    for person_id, name in zip(
        registered_ids,
        registered_names
    )
}

# =====================================
# 2. INITIALIZE FACE DETECTOR
# =====================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Face detector could not load!")

# Lower LBPH distance means a closer match.
# This is an initial testing threshold, not a
# guaranteed identity or security boundary.
CONFIDENCE_THRESHOLD = 52.9

# =====================================
# 3. OPEN WEBCAM
# =====================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam!")

print("VISIONMOUSE FACE RECOGNITION")
print("Press Q to exit.")

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera error!")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100)
        )

        # =====================================
        # 4. RECOGNIZE DETECTED FACES
        # =====================================

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face,
                (200, 200)
            )

            person_id, confidence = recognizer.predict(face)

            if (
                person_id in name_map
                and confidence < CONFIDENCE_THRESHOLD
            ):

                name = name_map[person_id]
                status = "ACCESS GRANTED"
                color = (0, 255, 0)

            else:

                name = "Unknown"
                status = "ACCESS DENIED"
                color = (0, 0, 255)

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            # Display recognized name
            cv2.putText(
                frame,
                name,
                (x, y-35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            # Display access status
            cv2.putText(
                frame,
                status,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            # Display LBPH distance for calibration
            cv2.putText(
                frame,
                f"Distance: {confidence:.1f}",
                (x, y+h+25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )

        # =====================================
        # 5. DISPLAY CAMERA
        # =====================================

        cv2.imshow(
            "VisionMouse - Face Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

print("Face recognition stopped!")
