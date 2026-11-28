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
│   └── face-recognition-result.png # Local webcam recognition result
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

## 3. Installation & Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd lab_assignment_6
   ```

2. **Activate Python Virtual Environment (or install dependencies):**
   ```bash
   pip install -r requirements.txt
   ```
   *Required packages: `numpy<2.0.0`, `tensorflow>=2.13.0`, `opencv-python>=4.8.0`, `matplotlib`, `scikit-learn`, `pillow`.*

3. **Verify or download the AT&T Faces Dataset:**
   ```bash
   python download_dataset.py
   ```

---

## 4. Execution Guide

### Option A: Run the Unified GUI Application
Launch the complete application providing all 6 functionalities:
```bash
python app.py
```

### Option B: Run the Full End-to-End Pipeline Script
Executes the entire implementation pipeline (Tasks 1 through 9 and test cases TC01–TC13) in sequence:
```bash
python run_all.py
```

### Option C: Open and Run the Jupyter Notebook
Open the interactive step-by-step notebook in JupyterLab, VS Code, or Jupyter Notebook:
```bash
jupyter notebook Lab_Assignment_06_Siamese_Face_Recognition.ipynb
```
**Features:**
- **Tab 1 (Home):** System overview and registered user counter.
- **Tab 2 (Register User):** Live webcam enrollment or file upload.
- **Tab 3 (Face Recognition):** Real-time webcam authentication with customizable threshold slider.
- **Tab 4 (View Users):** Searchable table showing all enrolled users and photo paths.
- **Tab 5 (Delete User):** Record deletion with confirmation prompt.
- **Option 6 (Exit):** Clean shutdown and webcam resource release.

### Option B: Retrain the Siamese Neural Network
Train the shared CNN extractor and Siamese model:
```bash
python siamese_nn.py
```
Saves model weights to `models/siamese_nn.h5` and visualizes training in `models/training_history.png`.

### Option C: User Enrolment (CLI)
```bash
python onboarding.py <user_id> <user_name>
```

### Option D: Real-Time Recognition (CLI)
```bash
python face_recognition_system.py
```

### Option E: Run Full Demonstration
Executes the mandatory 4-scenario demonstration and writes annotated output images to `demo_results/`:
```bash
python demo.py
```

### Option F: Run Test Cases (TC01 - TC13)
```bash
python test_cases/test_modules.py
```

---

## 5. Functional Testing Results (TC01 - TC13)

| Test ID | Test Description | Input / Action | Expected Result | Actual Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TC01** | Load face dataset | `utils.get_data()` | 400 images loaded, shape $(112, 92, 1)$ | 400 images, shape $(112, 92, 1)$ loaded | **PASS** |
| **TC02** | Generate positive pairs | Same-class images | Label = 1.0 | 400 pairs with Label = 1.0 | **PASS** |
| **TC03** | Generate negative pairs | Different-class images | Label = 0.0 | 400 pairs with Label = 0.0 | **PASS** |
| **TC04** | Generate feature vectors | Input face tensor | 128-dimensional vector produced | Shape $(128,)$ float32 vector | **PASS** |
| **TC05** | Calculate Euclidean distance | Vector pair $(v_1, v_2)$ | Single distance score per image pair | Distance calculated correctly | **PASS** |
| **TC06** | Train Siamese model | 15 Epochs, batch size 128 | Loss & accuracy recorded, `.h5` saved | `siamese_nn.h5` saved successfully | **PASS** |
| **TC07** | Detect a face | Face portrait | Verified Haar Cascade bounding box generated | Bounding box $(x, y, w, h)$ returned | **PASS** |
| **TC08** | Register a new user | Face embedding & user info | Record stored in database | User record and vector saved in SQLite | **PASS** |
| **TC09** | Recognise registered user | Registered user image | User recognised successfully ($d < T$) | User identified ($d=0.0034 < T$) | **PASS** |
| **TC10** | Test an unknown user | Unregistered face image | Unknown user displayed ($d \ge T$) | Unknown user displayed ($d=3.506 \ge T$) | **PASS** |
| **TC11** | No face in webcam frame | Blank / uniform frame | Appropriate message displayed | Zero faces detected, message shown | **PASS** |
| **TC12** | Multiple faces in frame | Dual-face stitched frame | System handles multiple detections | Both faces detected and boxed | **PASS** |
| **TC13** | Reject repetitive pattern | Wall-like repeating pattern | No face box is returned | Pattern rejected by dual-cascade verification | **PASS** |

---

## 6. Live Webcam Recognition Result

The GUI recognized the enrolled face during a live webcam test. At a threshold of **0.70**, the observed distance was **0.68**, so the enrolled user was recognized and displayed with a green bounding box.

![Live webcam recognition result](screenshots/face-recognition-result.png)
