
import cv2
import os

# =====================================
# 1. INITIALIZATION
# =====================================

NAME = "Janami"

DATASET_PATH = os.path.join("dataset", NAME)

os.makedirs(DATASET_PATH, exist_ok=True)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Face detector could not be loaded!")

# =====================================
# 2. OPEN WEBCAM
# =====================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam!")

count = 0

print("VISIONMOUSE FACE REGISTRATION")
print("Press SPACE to capture your face.")
print("Press Q to finish.")
print("Capture 30-50 images.")

# =====================================
# 3. FACE CAPTURE
# =====================================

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

        for (x, y, w, h) in faces:

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"Images captured: {count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "SPACE = CAPTURE | Q = EXIT",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "VisionMouse - Face Registration",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):

            if len(faces) == 1:

                x, y, w, h = faces[0]

                face = gray[y:y+h, x:x+w]

                face = cv2.resize(
                    face,
                    (200, 200)
                )

                count += 1

                image_path = os.path.join(
                    DATASET_PATH,
                    f"{count}.jpg"
                )

                cv2.imwrite(
                    image_path,
                    face
                )

                print(f"Image {count} saved!")

            elif len(faces) == 0:

                print("No face detected!")

            else:

                print("Only one person should be in the frame!")

        if key == ord('q'):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

print("\nRegistration completed!")
print("Total images captured:", count)
