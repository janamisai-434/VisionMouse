import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import os
import urllib.request
import math

# Resolve project files relative to this script.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# 1. DOWNLOAD HAND DETECTION MODEL
# ==========================================

MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


# ==========================================
# 2. INITIALIZE MEDIAPIPE
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)


# ==========================================
# 2A. INITIALIZE FACE AUTHENTICATION
# ==========================================

FACE_TRAINER_DIR = os.path.join(
    BASE_DIR, "Face_Authentication", "trainer"
)
FACE_MODEL_PATH = os.path.join(FACE_TRAINER_DIR, "face_model.yml")
FACE_LABEL_PATH = os.path.join(FACE_TRAINER_DIR, "labels.npz")

if not os.path.exists(FACE_MODEL_PATH):
    raise FileNotFoundError("Face model not found: " + FACE_MODEL_PATH)

if not os.path.exists(FACE_LABEL_PATH):
    raise FileNotFoundError("Face labels not found: " + FACE_LABEL_PATH)

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read(FACE_MODEL_PATH)

face_data = np.load(FACE_LABEL_PATH)
face_name_map = {
    int(person_id): str(name)
    for person_id, name in zip(face_data["ids"], face_data["names"])
}

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if face_detector.empty():
    raise RuntimeError("Could not load Haar face detector!")

# Provisional threshold based on the initial calibration tests.
FACE_THRESHOLD = 52.9
REQUIRED_FACE_FRAMES = 5
face_match_frames = 0
face_authorized = False
face_status = "SHOW YOUR FACE"
face_distance = None


# ==========================================
# 3. INITIALIZE CAMERA AND MOUSE
# ==========================================

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

screen_width, screen_height = pyautogui.size()

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    detector.close()
    raise RuntimeError("Could not open webcam!")

# Cursor smoothing
previous_x = None
previous_y = None
smoothing = 5

# Left-click settings
pinch_active = False
pinch_frames = 0
release_frames = 0

PINCH_THRESHOLD = 0.045
RELEASE_THRESHOLD = 0.065
REQUIRED_FRAMES = 3

# Scrolling settings
SCROLL_AMOUNT = 3
SCROLL_COOLDOWN = 0.30
last_scroll_time = 0

# Downward scissor gesture
SCISSOR_OPEN_THRESHOLD = 0.105
SCISSOR_CLOSE_THRESHOLD = 0.065

scissor_was_open = False

# Upward finger bending gesture
THUMB_RING_THRESHOLD = 0.12
THUMB_LITTLE_THRESHOLD = 0.14

BEND_ANGLE_THRESHOLD = 172
STRAIGHT_ANGLE_THRESHOLD = 174

bend_was_detected = False

# Current gesture
gesture = "NO HAND DETECTED"


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def calculate_distance(point1, point2):
    """Calculate 3D distance between two landmarks."""

    return math.sqrt(
        (point1.x - point2.x) ** 2 +
        (point1.y - point2.y) ** 2 +
        (point1.z - point2.z) ** 2
    )


def calculate_finger_angle(mcp, pip, dip):
    """
    Calculate the 3D angle at the PIP joint.

    A straighter finger has an angle closer to 180.
    A bent finger has a smaller angle.
    """

    vector1 = np.array([
        mcp.x - pip.x,
        mcp.y - pip.y,
        mcp.z - pip.z
    ])

    vector2 = np.array([
        dip.x - pip.x,
        dip.y - pip.y,
        dip.z - pip.z
    ])

    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    if norm1 == 0 or norm2 == 0:
        return 180

    cosine = np.dot(vector1, vector2) / (norm1 * norm2)

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return angle


# ==========================================
# 5. START VISIONMOUSE
# ==========================================

print("\n===================================")
print("   VISIONMOUSE V4 - AUTHENTICATED")
print("===================================")
print("INDEX FINGER       : MOVE CURSOR")
print("THUMB + INDEX      : LEFT CLICK")
print("SCISSOR ACTION     : SCROLL DOWN")
print("BEND + STRAIGHTEN  : SCROLL UP")
print("-----------------------------------")
print("FACE AUTHENTICATION REQUIRED")
print("PRESS Q TO EXIT")
print("===================================")


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read camera!")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # ==================================
        # 6A. FACE AUTHENTICATION GATE
        # ==================================

        gray_face = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected_faces = face_detector.detectMultiScale(
            gray_face,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100)
        )

        face_authorized = False
        face_distance = None

        if len(detected_faces) == 1:
            fx, fy, fw, fh = detected_faces[0]
            face_crop = gray_face[fy:fy + fh, fx:fx + fw]
            face_crop = cv2.resize(face_crop, (200, 200))

            predicted_id, face_distance = face_recognizer.predict(face_crop)

            if (
                predicted_id in face_name_map
                and face_distance < FACE_THRESHOLD
            ):
                face_match_frames += 1

                if face_match_frames >= REQUIRED_FACE_FRAMES:
                    face_authorized = True
                    face_status = "ACCESS GRANTED: " + face_name_map[predicted_id]
                else:
                    face_status = "VERIFYING FACE..."

            else:
                face_match_frames = 0
                face_status = "ACCESS DENIED"

        elif len(detected_faces) == 0:
            face_match_frames = 0
            face_status = "SHOW YOUR FACE"

        else:
            face_match_frames = 0
            face_status = "MULTIPLE FACES - ACCESS DENIED"

        for (fx, fy, fw, fh) in detected_faces:

            face_color = (0, 255, 0) if face_authorized else (0, 0, 255)

            cv2.rectangle(
                frame,
                (fx, fy),
                (fx + fw, fy + fh),
                face_color,
                2
            )

            if face_distance is not None:
                cv2.putText(
                    frame,
                    f"LBPH distance: {face_distance:.1f}",
                    (fx, fy + fh + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    face_color,
                    2
                )

        # Hand tracking and mouse actions run only after face authorization.
        if face_authorized:

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_frame)
            )

            timestamp = time.monotonic_ns() // 1_000_000

            result = detector.detect_for_video(
                mp_image,
                timestamp
            )

            gesture = "NO HAND DETECTED"

            # ==================================
            # 7. HAND DETECTION
            # ==================================

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                # Important landmarks
                thumb = hand[4]
                index = hand[8]
                middle = hand[12]
                ring = hand[16]
                little = hand[20]

                # ==================================
                # 8. FINGER POSITION DETECTION
                # ==================================

                index_extended = hand[8].y < hand[6].y

                middle_extended = hand[12].y < hand[10].y

                # Thumb-index distance
                pinch_distance = calculate_distance(
                    thumb,
                    index
                )

                # Thumb-ring distance
                thumb_ring_distance = calculate_distance(
                    thumb,
                    ring
                )

                # Thumb-little distance
                thumb_little_distance = calculate_distance(
                    thumb,
                    little
                )

                # ==================================
                # 9. UPWARD SCROLL GESTURE
                # ==================================

                # Thumb must touch ring and little fingers
                upward_pose = (
                    thumb_ring_distance < THUMB_RING_THRESHOLD
                    and
                    thumb_little_distance < THUMB_LITTLE_THRESHOLD
                )

                # Calculate index and middle finger angles
                index_angle = calculate_finger_angle(
                    hand[5],
                    hand[6],
                    hand[7]
                )

                middle_angle = calculate_finger_angle(
                    hand[9],
                    hand[10],
                    hand[11]
                )

                # Both fingers bent towards camera
                fingers_bent = (
                    index_angle < BEND_ANGLE_THRESHOLD
                    and
                    middle_angle < BEND_ANGLE_THRESHOLD
                )

                # Both fingers straightened
                fingers_straight = (
                    index_angle > STRAIGHT_ANGLE_THRESHOLD
                    and
                    middle_angle > STRAIGHT_ANGLE_THRESHOLD
                )

                # ==================================
                # 10. DOWNWARD SCROLL GESTURE
                # ==================================

                # Distance between index and middle fingertips
                scissor_distance = calculate_distance(
                    index,
                    middle
                )

                # Detect an open V gesture
                scissor_open = (
                    index_extended
                    and middle_extended
                    and scissor_distance > SCISSOR_OPEN_THRESHOLD
                )

                # Detect fingers coming together
                scissor_closed = (
                    index_extended
                    and middle_extended
                    and scissor_distance < SCISSOR_CLOSE_THRESHOLD
                )

                # ==================================
                # 11. GESTURE PRIORITY
                # ==================================

                # UPWARD SCROLL
                if upward_pose:

                    gesture = "UPWARD SCROLL GESTURE"

                    # Detect bending first
                    if fingers_bent:
                        bend_was_detected = True

                    # Then detect straightening
                    if (
                        bend_was_detected
                        and fingers_straight
                    ):

                        current_time = time.monotonic()

                        if (
                            current_time - last_scroll_time
                            >= SCROLL_COOLDOWN
                        ):

                            pyautogui.scroll(SCROLL_AMOUNT)

                            last_scroll_time = current_time

                            gesture = "SCROLLING UP"

                        bend_was_detected = False

                    # Prevent other gestures from activating
                    scissor_was_open = False
                    pinch_frames = 0
                    release_frames = 0
                    pinch_active = False

                # DOWNWARD SCROLL
                elif (
                    index_extended
                    and middle_extended
                    and not upward_pose
                ):

                    if scissor_open:

                        scissor_was_open = True

                        gesture = "SCISSOR OPEN"

                    elif scissor_closed:

                        if scissor_was_open:

                            current_time = time.monotonic()

                            if (
                                current_time - last_scroll_time
                                >= SCROLL_COOLDOWN
                            ):

                                pyautogui.scroll(-SCROLL_AMOUNT)

                                last_scroll_time = current_time

                                gesture = "SCROLLING DOWN"

                            scissor_was_open = False

                        else:

                            gesture = "SCISSOR CLOSED"

                    else:

                        gesture = "SCISSOR READY"

                    # Prevent accidental clicks
                    pinch_frames = 0
                    release_frames = 0
                    pinch_active = False

                    bend_was_detected = False

                # ==================================
                # 12. LEFT CLICK
                # ==================================

                elif pinch_distance < PINCH_THRESHOLD:

                    pinch_frames += 1
                    release_frames = 0

                    if pinch_frames >= REQUIRED_FRAMES:

                        if not pinch_active:

                            pyautogui.click(button="left")

                            pinch_active = True

                        gesture = "LEFT CLICK"

                    scissor_was_open = False
                    bend_was_detected = False

                elif pinch_distance > RELEASE_THRESHOLD:

                    release_frames += 1
                    pinch_frames = 0

                    if release_frames >= REQUIRED_FRAMES:

                        pinch_active = False

                # ==================================
                # 13. CURSOR MOVEMENT
                # ==================================

                if (
                    not upward_pose
                    and not (
                        index_extended
                        and middle_extended
                    )
                    and pinch_distance > RELEASE_THRESHOLD
                    and index_extended
                ):

                    gesture = "MOVE CURSOR"

                    # Index fingertip position
                    x = int(index.x * width)
                    y = int(index.y * height)

                    # Convert camera coordinates to screen
                    target_x = np.interp(
                        x,
                        [0, width],
                        [0, screen_width - 1]
                    )

                    target_y = np.interp(
                        y,
                        [0, height],
                        [0, screen_height - 1]
                    )

                    # Smooth cursor movement
                    if previous_x is None:

                        current_x = target_x
                        current_y = target_y

                    else:

                        current_x = previous_x + (
                            target_x - previous_x
                        ) / smoothing

                        current_y = previous_y + (
                            target_y - previous_y
                        ) / smoothing

                    pyautogui.moveTo(
                        int(current_x),
                        int(current_y)
                    )

                    previous_x = current_x
                    previous_y = current_y

                # ==================================
                # 14. DRAW HAND LANDMARKS
                # ==================================

                for point in [
                    thumb,
                    index,
                    middle,
                    ring,
                    little
                ]:

                    px = int(point.x * width)
                    py = int(point.y * height)

                    cv2.circle(
                        frame,
                        (px, py),
                        7,
                        (0, 255, 0),
                        -1
                    )

                # Draw index-middle connection
                cv2.line(
                    frame,
                    (int(index.x * width), int(index.y * height)),
                    (int(middle.x * width), int(middle.y * height)),
                    (255, 255, 0),
                    2
                )

                # ==================================
                # 15. DISPLAY DIAGNOSTIC INFORMATION
                # ==================================

                cv2.putText(
                    frame,
                    f"Gesture: {gesture}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Thumb-Ring: {thumb_ring_distance:.3f}",
                    (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Thumb-Little: {thumb_little_distance:.3f}",
                    (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Index Angle: {index_angle:.1f}",
                    (15, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Middle Angle: {middle_angle:.1f}",
                    (15, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

            else:

                # Reset gesture states when hand disappears
                pinch_frames = 0
                release_frames = 0
                pinch_active = False

                scissor_was_open = False
                bend_was_detected = False

                previous_x = None
                previous_y = None

        else:
            # Lock mouse controls whenever authorization is absent.
            gesture = "MOUSE LOCKED - FACE NOT AUTHORIZED"
            pinch_frames = 0
            release_frames = 0
            pinch_active = False
            scissor_was_open = False
            bend_was_detected = False
            previous_x = None
            previous_y = None

        # ==================================
        # 16. DISPLAY WEBCAM
        # ==================================

        cv2.putText(
            frame,
            "Q = EXIT",
            (15, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            face_status,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if face_authorized else (0, 0, 255),
            2
        )

        if not face_authorized:
            cv2.putText(
                frame,
                "HAND CONTROLS LOCKED",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "VisionMouse V4 - Face Authentication",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()

    print("\nVisionMouse stopped!")