# Lab Assignment 06: Siamese Neural Network-Based Face Recognition System

An end-to-end face recognition and authentication system developed with **Python, TensorFlow/Keras, OpenCV, and SQLite**. Instead of traditional closed-set CNN classification, this project employs a **Siamese Neural Network (SNN)** with shared convolutional weights to learn metric facial similarities using Euclidean distance and Contrastive Loss.

---

## 1. Project Architecture & Modular Breakdown

The project follows the mandatory modular architecture specified in the assignment:

| File / Module | Responsibility |
| :--- | :--- |
| `Lab_Assignment_06_Siamese_Face_Recognition.ipynb` | Comprehensive Jupyter Notebook containing all implementation tasks, markdown explanations, visualizations, model training, evaluation, and test cases. |
| `run_all.py` | Single-command Python runner script that executes the complete implementation pipeline end-to-end (Steps 1 to 10). |
| `utils.py` | Dataset loading, grayscale preprocessing ($112 \times 92 \times 1$), balanced positive/negative pair generation, CNN architecture definition, Euclidean distance, and contrastive loss function. |
| `siamese_nn.py` | Construction of Siamese Functional API model, compilation with Adam and custom accuracy, model training loop, saving `models/siamese_nn.h5` and `models/feature_extractor.h5`, and plotting loss/accuracy curves. |
| `face_detection.py` | Viola–Jones face detection using two independent OpenCV Haar cascades; detections are accepted only when both classifiers agree. Also handles face cropping, bounding box rendering, and normalization. |
| `database.py` | Persistent storage using SQLite (`registered_users.db`) for user IDs, names, 128-dimensional embedding vectors, photos, and timestamps. |
| `onboarding.py` | User registration module: captures reference face images from webcam or files, extracts 128-d embeddings using the trained shared CNN, and persists user records. |
| `face_recognition_system.py` | Real-time face recognition and authentication engine: extracts live embeddings, computes Euclidean distances against registered users, applies decision thresholding, and draws real-time bounding boxes. |
| `app.py` | Unified graphical user interface (GUI) with 6 core options: Home, Register User, Face Recognition, View Registered Users, Delete User, and Exit. |
| `download_dataset.py` | Automated downloader and extractor for the AT&T Database of Faces (40 subjects, 400 images). |
| `demo.py` | Automated demonstration script covering all 4 required evaluation scenarios (two registered users, verification, unknown person, and no-face condition). |
| `test_cases/test_modules.py`| Automated test suite verifying all 13 test cases (**TC01 - TC13**). |

---

## 2. Directory Structure

```text
lab_assignment_6/
│
├── dataset/
│   └── att_faces/                 # 40 subject folders (s1 to s40), 10 images each
│
├── models/
│   ├── siamese_nn.h5              # Trained full Siamese Neural Network
│   ├── feature_extractor.h5       # Shared 128-d CNN feature extractor
│   └── training_history.png       # Loss and accuracy curves across epochs
│
├── registered_users/              # Stored facial thumbnails of enrolled users
├── demo_results/                  # Visual output images from system demonstration
├── screenshots/
│   ├── face-recognition-result.png # Local webcam recognition result
│   └── registered-user-montage.png # Six-angle enrollment samples
│
├── utils.py
├── siamese_nn.py
├── face_detection.py
├── database.py
├── onboarding.py
├── face_recognition_system.py
├── app.py
├── download_dataset.py
├── demo.py
├── requirements.txt
├── README.md
└── test_cases/
    ├── test_modules.py            # TC01 - TC13 automated validation suite
    └── eval_threshold.py          # Decision threshold optimization utility
```

---

## 3. Live Webcam Recognition Result

The GUI recognized the enrolled face during a live webcam test. At a threshold of **0.70**, the observed distance was **0.68**, so the enrolled user was recognized and displayed with a green bounding box.

![Live webcam recognition result](screenshots/face-recognition-result.png)

### Six-Angle Enrollment Montage

The montage below shows the six reference samples captured during user registration.

![Six-angle registration montage](screenshots/registered-user-montage.png)
