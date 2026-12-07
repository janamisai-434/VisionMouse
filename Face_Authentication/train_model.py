
import cv2
import os
import numpy as np

# =====================================
# 1. INITIALIZATION
# =====================================

DATASET_PATH = "dataset"
TRAINER_PATH = "trainer"

os.makedirs(TRAINER_PATH, exist_ok=True)

# Create LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []

# Assign ID to registered person
PERSON_ID = 1

PERSON_NAME = "Janami"

PERSON_FOLDER = os.path.join(
    DATASET_PATH,
    PERSON_NAME
)

# =====================================
# 2. LOAD FACE IMAGES
# =====================================

if not os.path.exists(PERSON_FOLDER):
    raise FileNotFoundError(
        "Registered face folder not found!"
    )

image_files = [
    file for file in os.listdir(PERSON_FOLDER)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

if not image_files:
    raise ValueError("No face images found!")

print("Loading registered face images...")

for image_file in image_files:

    image_path = os.path.join(
        PERSON_FOLDER,
        image_file
    )

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        print("Skipping invalid image:", image_file)
        continue

    image = cv2.resize(
        image,
        (200, 200)
    )

    faces.append(image)
    labels.append(PERSON_ID)

# =====================================
# 3. TRAIN MODEL
# =====================================

if len(faces) < 2:
    raise ValueError(
        "At least two valid face images are required!"
    )

print("\nTraining facial recognition model...")

recognizer.train(
    faces,
    np.array(labels, dtype=np.int32)
)

# =====================================
# 4. SAVE MODEL
# =====================================

MODEL_PATH = os.path.join(
    TRAINER_PATH,
    "face_model.yml"
)

recognizer.save(MODEL_PATH)

# Save registered person details
np.savez(
    os.path.join(TRAINER_PATH, "labels.npz"),
    ids=np.array([PERSON_ID]),
    names=np.array([PERSON_NAME])
)

print("\n================================")
print("FACE MODEL TRAINED SUCCESSFULLY!")
print("================================")
print("Registered person:", PERSON_NAME)
print("Images used:", len(faces))
print("Person ID:", PERSON_ID)
print("Model saved at:", MODEL_PATH)
print("================================")
