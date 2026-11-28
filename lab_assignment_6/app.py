"""
=============================================================================
app.py - Graphical User Interface (GUI) for Face Recognition System
=============================================================================
Purpose:
  Task 9: An intuitive, beginner-friendly desktop application built with
  Tkinter and OpenCV that allows any user to operate the entire system
  without writing terminal commands.

Provides the 6 required options from the lab syllabus:
  1. Home Page: System status overview & quick actions
  2. Register New User: Live webcam enrollment (5 samples) or file upload
  3. Start Face Recognition: Live webcam recognition with threshold slider
  4. View Registered Users: Interactive table displaying all enrolled users
  5. Delete Registered User: Safe deletion of records and reference photos
  6. Exit Application: Graceful shutdown and camera resource cleanup
=============================================================================
"""

import os
import sys

# Ensure local virtual environment packages are found first
_venv_pkgs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np

from database import init_db, register_user, get_all_users, delete_user, count_users
from face_detection import load_face_detector, detect_faces, crop_and_preprocess_face, draw_face_box
from onboarding import (
    get_feature_extractor, extract_embedding,
    ENROLLMENT_ANGLES, create_montage
)
from face_recognition_system import identify_face, DEFAULT_THRESHOLD

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTERED_DIR = os.path.join(BASE_DIR, "registered_users")
os.makedirs(REGISTERED_DIR, exist_ok=True)


class FaceRecognitionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognition System - Siamese Neural Network (Lab 06)")
        self.geometry("980x720")
        self.minsize(850, 600)
        self.configure(bg="#1e1e2e")

        init_db()

        self.detector = None
        self.extractor = None
        self.is_camera_running = False

        self.setup_styles()
        self.create_widgets()
        self.load_models_in_background()

    def setup_styles(self):
        """Sets a clean, modern dark visual theme."""
        style = ttk.Style(self)
        style.theme_use("clam")

        # Tabs styling
        style.configure("TNotebook", background="#181825", borderwidth=0)
        style.configure("TNotebook.Tab", background="#313244", foreground="#cdd6f4",
                        padding=[15, 8], font=("Helvetica", 10, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", "#89b4fa")],
                  foreground=[("selected", "#11111b")])

        # Table (Treeview) styling
        style.configure("Treeview", background="#1e1e2e", foreground="#cdd6f4",
                        fieldbackground="#1e1e2e", rowheight=28, font=("Helvetica", 10))
        style.configure("Treeview.Heading", background="#313244", foreground="#89b4fa",
                        font=("Helvetica", 10, "bold"))
        style.map("Treeview", background=[("selected", "#45475a")])

    def load_models_in_background(self):
        """Pre-loads the neural network and face detector asynchronously."""
        def _loader():
            try:
                self.detector = load_face_detector()
                self.extractor = get_feature_extractor()
                self.lbl_model_status.config(text="Models: Loaded (Ready)", fg="#a6e3a1")
            except Exception as err:
                self.lbl_model_status.config(text=f"Models: Not Loaded ({err})", fg="#f38ba8")
        threading.Thread(target=_loader, daemon=True).start()

    def create_widgets(self):
        """Constructs the navigation layout and tab pages."""
        # Top Header Banner
        banner = tk.Frame(self, bg="#11111b", height=60)
        banner.pack(fill=tk.X, side=tk.TOP)

        title_lbl = tk.Label(banner, text="Siamese Neural Network Face Recognition",
                             font=("Helvetica", 16, "bold"), fg="#89b4fa", bg="#11111b")
        title_lbl.pack(side=tk.LEFT, padx=20, pady=12)

        self.lbl_model_status = tk.Label(banner, text="Models: Initializing...",
                                         font=("Helvetica", 10), fg="#f9e2af", bg="#11111b")
        self.lbl_model_status.pack(side=tk.RIGHT, padx=20, pady=12)

        # Tab Navigation Notebook
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)

        # The 5 primary tab views
        self.tab_home = tk.Frame(self.notebook, bg="#1e1e2e")
        self.tab_register = tk.Frame(self.notebook, bg="#1e1e2e")
        self.tab_recognition = tk.Frame(self.notebook, bg="#1e1e2e")
        self.tab_users = tk.Frame(self.notebook, bg="#1e1e2e")
        self.tab_delete = tk.Frame(self.notebook, bg="#1e1e2e")

        self.notebook.add(self.tab_home, text="  1. Home  ")
        self.notebook.add(self.tab_register, text="  2. Register User  ")
        self.notebook.add(self.tab_recognition, text="  3. Face Recognition  ")
        self.notebook.add(self.tab_users, text="  4. View Users  ")
        self.notebook.add(self.tab_delete, text="  5. Delete User  ")

        self.build_home_tab()
        self.build_register_tab()
        self.build_recognition_tab()
        self.build_users_tab()
        self.build_delete_tab()

        # Bottom Bar with Option 6: Exit Application
        bottom_bar = tk.Frame(self, bg="#11111b", height=45)
        bottom_bar.pack(fill=tk.X, side=tk.BOTTOM)

        btn_exit = tk.Button(bottom_bar, text="6. Exit Application", font=("Helvetica", 10, "bold"),
                             bg="#f38ba8", fg="#11111b", activebackground="#eba0ac",
                             command=self.exit_app, relief=tk.FLAT, padx=15, pady=5)
        btn_exit.pack(side=tk.RIGHT, padx=15, pady=8)

        self.status_var = tk.StringVar(value="System Ready.")
        lbl_status = tk.Label(bottom_bar, textvariable=self.status_var,
                              font=("Helvetica", 9), fg="#a6adc8", bg="#11111b")
        lbl_status.pack(side=tk.LEFT, padx=15, pady=8)

    # -------------------------------------------------------------
    # TAB 1: HOME PAGE
    # -------------------------------------------------------------
    def build_home_tab(self):
        container = tk.Frame(self.tab_home, bg="#1e1e2e")
        container.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        lbl_welcome = tk.Label(container, text="Face Recognition & Authentication System",
                               font=("Helvetica", 18, "bold"), fg="#cdd6f4", bg="#1e1e2e")
        lbl_welcome.pack(pady=10)

        lbl_desc = tk.Label(container,
                            text="Powered by Siamese Neural Networks with Contrastive Loss & OpenCV Face Detection\n"
                                 "Developed for Lab Assignment 06",
                            font=("Helvetica", 11), fg="#bac2de", bg="#1e1e2e", justify=tk.CENTER)
        lbl_desc.pack(pady=5)

        # Statistics Card
        stats_frame = tk.Frame(container, bg="#313244", padx=25, pady=15, relief=tk.RIDGE, bd=1)
        stats_frame.pack(pady=20)

        self.lbl_stats_users = tk.Label(stats_frame, text=f"Registered Users in Database: {count_users()}",
                                        font=("Helvetica", 12, "bold"), fg="#89b4fa", bg="#313244")
        self.lbl_stats_users.pack(pady=5)

        lbl_stats_dim = tk.Label(stats_frame, text="Model: Shared CNN Extractor (112x92x1 -> 128-d Embedding)",
                                 font=("Helvetica", 10), fg="#a6adc8", bg="#313244")
        lbl_stats_dim.pack(pady=3)

        # Navigation shortcuts
        btn_frame = tk.Frame(container, bg="#1e1e2e")
        btn_frame.pack(pady=15)

        btn_go_reg = tk.Button(btn_frame, text="Register New User", font=("Helvetica", 11, "bold"),
                               bg="#a6e3a1", fg="#11111b", padx=15, pady=8, relief=tk.FLAT,
                               command=lambda: self.notebook.select(self.tab_register))
        btn_go_reg.grid(row=0, column=0, padx=10)

        btn_go_rec = tk.Button(btn_frame, text="Start Face Recognition", font=("Helvetica", 11, "bold"),
                               bg="#89b4fa", fg="#11111b", padx=15, pady=8, relief=tk.FLAT,
                               command=lambda: self.notebook.select(self.tab_recognition))
        btn_go_rec.grid(row=0, column=1, padx=10)

    # -------------------------------------------------------------
    # TAB 2: REGISTER NEW USER (MULTI-ANGLE ENROLMENT)
    # -------------------------------------------------------------
    def build_register_tab(self):
        left_panel = tk.Frame(self.tab_register, bg="#181825", width=360, padx=20, pady=15)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        tk.Label(left_panel, text="Multi-Angle Enrolment", font=("Helvetica", 14, "bold"),
                 fg="#89b4fa", bg="#181825").pack(anchor=tk.W, pady=(0, 10))

        tk.Label(left_panel, text="User ID / Student ID:", font=("Helvetica", 10),
                 fg="#cdd6f4", bg="#181825").pack(anchor=tk.W)
        self.ent_user_id = tk.Entry(left_panel, font=("Helvetica", 11), bg="#313244",
                                    fg="#cdd6f4", insertbackground="#cdd6f4", relief=tk.FLAT)
        self.ent_user_id.pack(fill=tk.X, pady=(3, 10))

        tk.Label(left_panel, text="Full Name:", font=("Helvetica", 10),
                 fg="#cdd6f4", bg="#181825").pack(anchor=tk.W)
        self.ent_user_name = tk.Entry(left_panel, font=("Helvetica", 11), bg="#313244",
                                      fg="#cdd6f4", insertbackground="#cdd6f4", relief=tk.FLAT)
        self.ent_user_name.pack(fill=tk.X, pady=(3, 12))

        # Start Registration Button
        self.btn_capture_reg = tk.Button(left_panel, text="Start 6-Angle Registration (Webcam)",
                                         font=("Helvetica", 10, "bold"), bg="#a6e3a1", fg="#11111b",
                                         relief=tk.FLAT, pady=7, command=self.start_webcam_enrollment)
        self.btn_capture_reg.pack(fill=tk.X, pady=4)

        # Trigger Capture Button (used during active registration session)
        self.btn_trigger_angle = tk.Button(left_panel, text="[SPACE] Capture Current Angle",
                                           font=("Helvetica", 10, "bold"), bg="#f9e2af", fg="#11111b",
                                           relief=tk.FLAT, pady=6, state=tk.DISABLED,
                                           command=self.trigger_capture_angle)
        self.btn_trigger_angle.pack(fill=tk.X, pady=4)

        # File Upload Button
        self.btn_upload_reg = tk.Button(left_panel, text="Or Select Multi-Angle Photos...",
                                        font=("Helvetica", 9), bg="#45475a", fg="#cdd6f4",
                                        relief=tk.FLAT, pady=5, command=self.enroll_from_file_dialog)
        self.btn_upload_reg.pack(fill=tk.X, pady=4)

        # Current Angle Step Guide Card
        self.card_angle = tk.LabelFrame(left_panel, text="Current Angle Guide", font=("Helvetica", 9, "bold"),
                                        bg="#181825", fg="#89b4fa", padx=10, pady=8)
        self.card_angle.pack(fill=tk.X, pady=10)

        self.lbl_angle_step = tk.Label(self.card_angle, text="Step 1/6: Frontal View",
                                       font=("Helvetica", 10, "bold"), fg="#a6e3a1", bg="#181825")
        self.lbl_angle_step.pack(anchor=tk.W)

        self.lbl_angle_desc = tk.Label(self.card_angle, text="Look straight at the camera.",
                                       font=("Helvetica", 9), fg="#cdd6f4", bg="#181825", wraplength=300, justify=tk.LEFT)
        self.lbl_angle_desc.pack(anchor=tk.W, pady=2)

        self.lbl_reg_info = tk.Label(left_panel, text="Ready. Enter ID & Name and click Start.",
                                     font=("Helvetica", 9), fg="#a6adc8", bg="#181825",
                                     wraplength=320, justify=tk.LEFT)
        self.lbl_reg_info.pack(anchor=tk.W, pady=8)

        # Right Panel: Camera preview & live angle instructions
        right_panel = tk.Frame(self.tab_register, bg="#11111b")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.lbl_reg_preview = tk.Label(right_panel, bg="#11111b", text="Camera Preview / Face Photos",
                                        font=("Helvetica", 12), fg="#585b70")
        self.lbl_reg_preview.pack(fill=tk.BOTH, expand=True)

        # Flag for manual capture trigger
        self.manual_capture_requested = False

    def trigger_capture_angle(self):
        """Called when user clicks '[SPACE] Capture Current Angle' button."""
        self.manual_capture_requested = True

    def start_webcam_enrollment(self):
        u_id = self.ent_user_id.get().strip()
        u_name = self.ent_user_name.get().strip()
        if not u_id or not u_name:
            messagebox.showwarning("Input Required", "Please enter both User ID and Full Name.")
            return

        self.btn_capture_reg.config(state=tk.DISABLED)
        self.btn_trigger_angle.config(state=tk.NORMAL)

        def _worker():
            self.lbl_reg_info.config(text="Opening webcam... Please position your face.", fg="#f9e2af")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                self.lbl_reg_info.config(text="Error: Could not open webcam.", fg="#f38ba8")
                self.btn_capture_reg.config(state=tk.NORMAL)
                self.btn_trigger_angle.config(state=tk.DISABLED)
                return

            captured_tensors = []
            sample_crops = []
            current_step = 0
            total_steps = len(ENROLLMENT_ANGLES)

            user_folder = os.path.join(REGISTERED_DIR, str(u_id))
            os.makedirs(user_folder, exist_ok=True)

            flash_until = 0
            flash_msg = ""

            while current_step < total_steps:
                ret, frame = cap.read()
                if not ret:
                    break

                step_info = ENROLLMENT_ANGLES[current_step]
                self.lbl_angle_step.config(text=step_info["title"])
                self.lbl_angle_desc.config(text=f"{step_info['instruction']}\n{step_info['guide']}")

                boxes, _ = detect_faces(frame, self.detector)
                display_frame = frame.copy()
                h_f, w_f = display_frame.shape[:2]

                # Top on-screen guidance banner
                cv2.rectangle(display_frame, (0, 0), (w_f, 75), (25, 25, 35), cv2.FILLED)
                cv2.putText(display_frame, step_info["title"].upper(), (15, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(display_frame, f"-> {step_info['instruction']}", (15, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Quality checks on face
                can_capture = False
                if len(boxes) == 0:
                    status_str = "No face detected - Center your face"
                    b_color = (0, 0, 255)
                elif len(boxes) > 1:
                    status_str = "Multiple faces detected - 1 person only"
                    b_color = (0, 165, 255)
                else:
                    bx, by, bw, bh = boxes[0]
                    if bw < 70 or bh < 70:
                        status_str = "Move closer to camera for better accuracy"
                        b_color = (0, 255, 255)
                    else:
                        status_str = f"Pose ready! Press 'Capture Angle' or SPACE"
                        b_color = (0, 255, 0)
                        can_capture = True
                    cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), b_color, 2)

                cv2.putText(display_frame, status_str, (15, 105),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, b_color, 2)

                # Show capture flash banner if active
                if time.time() < flash_until:
                    cv2.rectangle(display_frame, (w_f // 2 - 180, h_f // 2 - 30),
                                  (w_f // 2 + 180, h_f // 2 + 30), (0, 200, 0), cv2.FILLED)
                    cv2.putText(display_frame, flash_msg, (w_f // 2 - 150, h_f // 2 + 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                self.display_image_on_label(display_frame, self.lbl_reg_preview)

                # Capture trigger
                if self.manual_capture_requested and can_capture:
                    self.manual_capture_requested = False
                    tensor, crop = crop_and_preprocess_face(frame, boxes[0])
                    captured_tensors.append(tensor)
                    sample_crops.append(crop)

                    # Save photo file
                    cv2.imwrite(os.path.join(user_folder, step_info["filename"]), crop)

                    flash_msg = f"CAPTURED {current_step+1}/{total_steps}!"
                    flash_until = time.time() + 0.6
                    current_step += 1
                elif self.manual_capture_requested and not can_capture:
                    self.manual_capture_requested = False

                time.sleep(0.03)

            cap.release()
            self.btn_capture_reg.config(state=tk.NORMAL)
            self.btn_trigger_angle.config(state=tk.DISABLED)

            if len(captured_tensors) == total_steps:
                self.lbl_reg_info.config(text="Computing 128-d multi-angle embeddings...", fg="#89b4fa")
                embeddings = [extract_embedding(t, self.extractor) for t in captured_tensors]
                avg_emb = np.mean(embeddings, axis=0)

                ref_path = os.path.join(user_folder, "reference_face.png")
                cv2.imwrite(ref_path, sample_crops[0])

                montage_path = os.path.join(user_folder, "reference_montage.png")
                montage = create_montage(sample_crops)
                cv2.imwrite(montage_path, montage)

                # Register with centroid + all 6 angle embeddings
                register_user(u_id, u_name, avg_emb, ref_path, angles=embeddings)
                self.lbl_reg_info.config(text=f"User '{u_name}' successfully enrolled with 6 angle poses!", fg="#a6e3a1")
                messagebox.showinfo("Success", f"User '{u_name}' (ID: {u_id}) enrolled with all 6 facial angles!")
                self.refresh_users_table()
            else:
                self.lbl_reg_info.config(text="Enrolment incomplete.", fg="#f38ba8")

        threading.Thread(target=_worker, daemon=True).start()

    def enroll_from_file_dialog(self):
        u_id = self.ent_user_id.get().strip()
        u_name = self.ent_user_name.get().strip()
        if not u_id or not u_name:
            messagebox.showwarning("Input Required", "Please enter both User ID and Full Name.")
            return

        file_paths = filedialog.askopenfilenames(
            title="Select Face Photos",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.pgm *.bmp")]
        )
        if not file_paths:
            return

        from onboarding import enroll_user_from_images
        try:
            enroll_user_from_images(u_id, u_name, file_paths)
            self.lbl_reg_info.config(text=f"User '{u_name}' enrolled from files!", fg="#a6e3a1")
            messagebox.showinfo("Success", f"User '{u_name}' enrolled successfully from {len(file_paths)} image(s)!")
            self.refresh_users_table()
        except Exception as err:
            messagebox.showerror("Enrollment Error", str(err))

    # -------------------------------------------------------------
    # TAB 3: START FACE RECOGNITION
    # -------------------------------------------------------------
    def build_recognition_tab(self):
        top_ctrls = tk.Frame(self.tab_recognition, bg="#181825", padx=15, pady=10)
        top_ctrls.pack(fill=tk.X, side=tk.TOP)

        self.btn_toggle_cam = tk.Button(top_ctrls, text="Start Webcam Recognition",
                                        font=("Helvetica", 10, "bold"), bg="#a6e3a1", fg="#11111b",
                                        relief=tk.FLAT, padx=12, pady=6, command=self.toggle_camera)
        self.btn_toggle_cam.pack(side=tk.LEFT, padx=5)

        tk.Label(top_ctrls, text="  Threshold: ", font=("Helvetica", 10),
                 fg="#cdd6f4", bg="#181825").pack(side=tk.LEFT)
        self.slider_thresh = tk.Scale(top_ctrls, from_=0.20, to=0.90, resolution=0.02, orient=tk.HORIZONTAL,
                                      bg="#181825", fg="#cdd6f4", highlightthickness=0, length=180)
        self.slider_thresh.set(DEFAULT_THRESHOLD)
        self.slider_thresh.pack(side=tk.LEFT, padx=5)

        self.lbl_rec_stats = tk.Label(top_ctrls, text="Status: Idle",
                                      font=("Helvetica", 10), fg="#a6adc8", bg="#181825")
        self.lbl_rec_stats.pack(side=tk.RIGHT, padx=10)

        # Video stream frame
        vid_frame = tk.Frame(self.tab_recognition, bg="#11111b")
        vid_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.lbl_video = tk.Label(vid_frame, bg="#11111b",
                                  text="Camera stream inactive.\nClick 'Start Webcam Recognition' above.",
                                  font=("Helvetica", 12), fg="#585b70")
        self.lbl_video.pack(fill=tk.BOTH, expand=True)

    def toggle_camera(self):
        if self.is_camera_running:
            self.is_camera_running = False
            self.btn_toggle_cam.config(text="Start Webcam Recognition", bg="#a6e3a1")
            self.lbl_video.config(image="", text="Camera stream stopped.")
        else:
            self.is_camera_running = True
            self.btn_toggle_cam.config(text="Stop Recognition", bg="#f38ba8")
            threading.Thread(target=self.recognition_video_loop, daemon=True).start()

    def recognition_video_loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open webcam.")
            self.is_camera_running = False
            self.btn_toggle_cam.config(text="Start Webcam Recognition", bg="#a6e3a1")
            return

        users = get_all_users()
        while self.is_camera_running:
            ret, frame = cap.read()
            if not ret:
                break

            thresh = self.slider_thresh.get()
            boxes, _ = detect_faces(frame, self.detector)
            display_frame = frame.copy()

            if len(boxes) == 0:
                cv2.putText(display_frame, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            for bbox in boxes:
                face_tensor, _ = crop_and_preprocess_face(frame, bbox)
                matched_user, min_dist, _ = identify_face(face_tensor, users, self.extractor, thresh)

                if matched_user is not None:
                    label = f"{matched_user['name']}"
                    color = (0, 255, 0)
                else:
                    label = "Unknown User"
                    color = (0, 0, 255)

                draw_face_box(display_frame, bbox, label=label, score=min_dist, color=color)

            self.display_image_on_label(display_frame, self.lbl_video)
            time.sleep(0.03)

        cap.release()

    def display_image_on_label(self, cv_img, label_widget):
        w = max(label_widget.winfo_width(), 640)
        h = max(label_widget.winfo_height(), 480)

        img_h, img_w = cv_img.shape[:2]
        ratio = min(w / img_w, h / img_h, 1.0)
        new_w, new_h = int(img_w * ratio), int(img_h * ratio)

        resized = cv2.resize(cv_img, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tk_img = ImageTk.PhotoImage(image=pil_img)

        label_widget.config(image=tk_img, text="")
        label_widget.image = tk_img

    # -------------------------------------------------------------
    # TAB 4: VIEW REGISTERED USERS
    # -------------------------------------------------------------
    def build_users_tab(self):
        top_bar = tk.Frame(self.tab_users, bg="#1e1e2e", pady=10)
        top_bar.pack(fill=tk.X)

        tk.Label(top_bar, text="Registered Users Directory", font=("Helvetica", 14, "bold"),
                 fg="#89b4fa", bg="#1e1e2e").pack(side=tk.LEFT, padx=10)

        btn_refresh = tk.Button(top_bar, text="Refresh List", font=("Helvetica", 9, "bold"),
                                bg="#89b4fa", fg="#11111b", relief=tk.FLAT, padx=10,
                                command=self.refresh_users_table)
        btn_refresh.pack(side=tk.RIGHT, padx=10)

        cols = ("user_id", "name", "registered_at", "photo_path")
        self.tree_users = ttk.Treeview(self.tab_users, columns=cols, show="headings", height=15)
        self.tree_users.heading("user_id", text="User ID")
        self.tree_users.heading("name", text="Full Name")
        self.tree_users.heading("registered_at", text="Registered Timestamp")
        self.tree_users.heading("photo_path", text="Reference Photo Path")

        self.tree_users.column("user_id", width=140, anchor=tk.CENTER)
        self.tree_users.column("name", width=220, anchor=tk.W)
        self.tree_users.column("registered_at", width=180, anchor=tk.CENTER)
        self.tree_users.column("photo_path", width=360, anchor=tk.W)

        self.tree_users.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.refresh_users_table()

    def refresh_users_table(self):
        if not hasattr(self, "tree_users"):
            return
        for item in self.tree_users.get_children():
            self.tree_users.delete(item)

        users = get_all_users()
        for u in users:
            self.tree_users.insert("", tk.END, values=(u["user_id"], u["name"], u["registered_at"], u["photo_path"]))

        if hasattr(self, "lbl_stats_users"):
            self.lbl_stats_users.config(text=f"Registered Users in Database: {len(users)}")

        self.populate_delete_dropdown()

    # -------------------------------------------------------------
    # TAB 5: DELETE REGISTERED USER
    # -------------------------------------------------------------
    def build_delete_tab(self):
        container = tk.Frame(self.tab_delete, bg="#1e1e2e", padx=30, pady=30)
        container.pack(fill=tk.BOTH, expand=True)

        tk.Label(container, text="Delete Registered User Record", font=("Helvetica", 14, "bold"),
                 fg="#f38ba8", bg="#1e1e2e").pack(anchor=tk.W, pady=(0, 15))

        tk.Label(container, text="Select user to remove from database and recognition system:",
                 font=("Helvetica", 10), fg="#cdd6f4", bg="#1e1e2e").pack(anchor=tk.W, pady=(0, 10))

        self.combo_delete_user = ttk.Combobox(container, state="readonly", font=("Helvetica", 11), width=45)
        self.combo_delete_user.pack(anchor=tk.W, pady=10)

        btn_confirm_del = tk.Button(container, text="Confirm Delete User", font=("Helvetica", 10, "bold"),
                                    bg="#f38ba8", fg="#11111b", relief=tk.FLAT, padx=15, pady=8,
                                    command=self.confirm_delete_user)
        btn_confirm_del.pack(anchor=tk.W, pady=15)

    def populate_delete_dropdown(self):
        if not hasattr(self, "combo_delete_user"):
            return
        users = get_all_users()
        options = [f"{u['user_id']} - {u['name']}" for u in users]
        self.combo_delete_user["values"] = options
        if options:
            self.combo_delete_user.current(0)
        else:
            self.combo_delete_user.set("")

    def confirm_delete_user(self):
        selected = self.combo_delete_user.get()
        if not selected:
            messagebox.showwarning("Selection Missing", "Please select a user to delete.")
            return

        u_id = selected.split(" - ")[0]
        if messagebox.askyesno("Confirm Deletion", f"Are you sure you want to delete user ID '{u_id}'?"):
            delete_user(u_id)
            messagebox.showinfo("Deleted", f"User {u_id} removed successfully.")
            self.refresh_users_table()

    # -------------------------------------------------------------
    # TAB SWITCHING & EXIT
    # -------------------------------------------------------------
    def on_tab_changed(self, event):
        selected_idx = self.notebook.index(self.notebook.select())
        if selected_idx != 2 and self.is_camera_running:
            self.toggle_camera()

        if selected_idx == 3:
            self.refresh_users_table()
        elif selected_idx == 4:
            self.populate_delete_dropdown()

    def exit_app(self):
        """Option 6: Exit application cleanly."""
        if messagebox.askokcancel("Exit Application", "Are you sure you want to exit?"):
            self.is_camera_running = False
            self.destroy()


if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()
