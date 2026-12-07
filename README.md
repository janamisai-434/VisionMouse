# VisionMouse 🖱️

### AI-Powered Virtual Mouse Using Hand Gestures and Face Authentication

VisionMouse is a computer vision-based virtual mouse application that allows users to control their computer cursor using hand gestures. It combines hand tracking and facial recognition to provide an additional authentication layer before enabling mouse controls.

## 🚀 Features

- **Face Authentication:** Recognises the registered user before enabling mouse controls.
- **Cursor Movement:** Move the cursor using your index finger.
- **Left Click:** Touch your thumb and index finger together.
- **Scroll Down:** Use an index and middle finger scissor gesture.
- **Scroll Up:** Use the thumb-ring-little finger pose followed by bending and straightening the index and middle fingers.
- **Access Control:** Mouse gestures remain disabled when the registered face is not recognised.

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- PyAutoGUI
- Haar Cascade Face Detection
- LBPH Face Recognition

## 📂 Project Structure

```text
VisionMouse/
│
├── Face_Authentication/
│   ├── capture_faces.py
│   ├── train_model.py
│   └── recognize_face.py
│
├── hand_landmarker.task
├── virtual_mouse_authenticated.py
├── requirements.txt
├── README.md
└── .gitignore
```

Personal face datasets and trained models are excluded from this public repository.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd VisionMouse
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Set up face authentication

Capture your own face images:

```bash
python Face_Authentication/capture_faces.py
```

Train the face recognition model:

```bash
python Face_Authentication/train_model.py
```

Make sure the training script saves `face_model.yml` and `labels.npz` in:

```text
Face_Authentication/trainer/
```

### 6. Run VisionMouse

```bash
python virtual_mouse_authenticated.py
```

Keep your face visible to the webcam to enable gesture controls.

Press **Q** to exit.

## 🧠 How It Works

1. The webcam captures live video.
2. Face detection identifies the face in the frame.
3. LBPH face recognition checks whether the detected face belongs to the registered user.
4. After successful authentication, MediaPipe detects and tracks hand landmarks.
5. Hand gestures are interpreted as mouse commands.
6. PyAutoGUI performs cursor movement, clicking, and scrolling.

## 🔮 Future Improvements

- Add support for multiple registered users.
- Implement stronger authentication and liveness detection.
- Add right-click and drag-and-drop gestures.
- Improve cursor accuracy and gesture customisation.
- Develop a graphical user interface.

## ⚠️ Limitations

This is an academic prototype. LBPH face recognition with Haar Cascade detection does not provide spoof-resistant authentication. A photograph or video may bypass basic face recognition.

## 👩‍💻 Author

Developed as a computer vision project using Python and machine learning technologies.

---

⭐ If you find this project interesting, consider giving the repository a star!