import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import Xu_ly_anh
from giao_dien import BienSoApp


class VideoPlateApp(BienSoApp):
    KNN_METHODS = {
        "KNN - k=1": 1,
        "KNN - k=3": 3,
        "KNN - k=5": 5,
        "KNN - k=7": 7,
        "KNN - k=9": 9,
    }
    SVM_CONFIGURATIONS = (
        ("SVM - Linear", cv2.ml.SVM_LINEAR, 1.0),
        ("SVM - RBF", cv2.ml.SVM_RBF, 1.0),
        ("SVM - Polynomial", cv2.ml.SVM_POLY, 1.0),
        ("SVM - Sigmoid", cv2.ml.SVM_SIGMOID, 1.0),
        ("SVM - RBF (C=10)", cv2.ml.SVM_RBF, 10.0),
    )

    def __init__(self, root):
        self.root = root
        self.root.title("Hệ Thống Nhận Diện Biển Số Xe")
        self.root.geometry("1200x760")
        self.root.minsize(1000, 650)

        self.media_path = None
        self.is_video = False
        self.is_camera = False
        self.recognition_method = tk.StringVar(value="SVM - Linear")
        self.capture = None
        self.after_id = None
        self.frame_index = 0
        self.fps = 25.0
        self.detection_interval = 5
        self.plate_groups = []
        self.video_crops = {}
        self.video_photo = None
        self.last_video_frame = None
        self.is_playing = False
        self.debug_dir = "debug_steps"
        os.makedirs(self.debug_dir, exist_ok=True)

        if not self._load_recognition_models():
            return
        self._build_interface()

    def _load_recognition_models(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        classifications_path = os.path.join(base_dir, "tim_chu.txt")
        images_path = os.path.join(base_dir, "hinh_chu.txt")

        try:
            classifications = np.loadtxt(classifications_path, np.float32)
            flattened_images = np.loadtxt(images_path, np.float32)
            classifications = classifications.reshape((classifications.size, 1))
            self.kNearest = cv2.ml.KNearest_create()
            self.kNearest.train(
                flattened_images, cv2.ml.ROW_SAMPLE, classifications
            )

            self.feature_mean = flattened_images.mean(axis=0)
            self.feature_scale = flattened_images.std(axis=0)
            self.feature_scale[self.feature_scale < 1e-6] = 1.0
            normalized_images = (
                flattened_images - self.feature_mean
            ) / self.feature_scale

            self.character_models = {}
            for name, kernel, c_value in self.SVM_CONFIGURATIONS:
                model = cv2.ml.SVM_create()
                model.setType(cv2.ml.SVM_C_SVC)
                model.setKernel(kernel)
                model.setC(c_value)
                model.setGamma(1.0 / normalized_images.shape[1])
                model.setDegree(3.0)
                model.setCoef0(1.0)
                model.train(
                    normalized_images.astype(np.float32),
                    cv2.ml.ROW_SAMPLE,
                    np.rint(classifications).astype(np.int32),
                )
                self.character_models[name] = model
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror(
                "Lỗi Model",
                f"Không thể tải dữ liệu huấn luyện KNN/SVM:\n{error}",
                parent=self.root,
            )
            self.root.destroy()
            return False
        return True

    def recognize_character(self, char_image):
        sample = cv2.resize(char_image, (20, 30)).reshape((1, 20 * 30))
        sample = np.float32(sample)
        method = self.recognition_method.get()

        if method in self.KNN_METHODS:
            neighbor_count = self.KNN_METHODS[method]
            _, prediction, _, distances = self.kNearest.findNearest(
                sample, k=neighbor_count
            )
        else:
            normalized_sample = np.float32(
                (sample - self.feature_mean) / self.feature_scale
            )
            _, prediction = self.character_models[method].predict(
                normalized_sample
            )
            _, _, _, distances = self.kNearest.findNearest(sample, k=1)

        recognized_char = str(chr(int(prediction[0][0])))
        distance = float(distances[0][0])
        return self.correct_b_d_confusion(char_image, recognized_char), distance

    def _build_interface(self):
        title = tk.Label(
            self.root,
            text="HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE THÔNG MINH",
            font=("Arial", 18, "bold"),
            fg="#1E88E5",
        )
        title.pack(pady=(10, 5))

        model_frame = tk.Frame(self.root, padx=10, pady=4)
        model_frame.pack()
        tk.Label(
            model_frame,
            text="Phương pháp nhận diện",
            font=("Arial", 10, "bold"),
            fg="#334155",
        ).pack(side="left", padx=(0, 10))
        self.method_picker = ttk.Combobox(
            model_frame,
            textvariable=self.recognition_method,
            values=self.available_methods,
            state="readonly",
            width=28,
            font=("Arial", 10),
        )
        self.method_picker.pack(side="left")

        toolbar = tk.Frame(self.root, padx=10, pady=5)
        toolbar.pack(fill="x")
        self._make_toolbar_button(
            toolbar, "Chọn ảnh", self.select_image, "#16A34A", "#15803D"
        ).pack(side="left", padx=4)
        self._make_toolbar_button(
            toolbar, "Chọn video", self.select_video, "#2563EB", "#1D4ED8"
        ).pack(side="left", padx=4)
        self._make_toolbar_button(
            toolbar, "Camera", self.select_camera, "#0891B2", "#0E7490"
        ).pack(side="left", padx=4)
        self.check_button = self._make_toolbar_button(
            toolbar, "Kiểm tra", self.run_check, "#7C3AED", "#6D28D9"
        )
        self.check_button.pack(side="left", padx=4)
        self.stop_button = self._make_toolbar_button(
            toolbar,
            "Dừng",
            lambda: self.stop_video(finalize=True),
            "#64748B",
            "#475569",
            state="disabled",
        )
        self.stop_button.pack(side="left", padx=4)
        self._make_toolbar_button(
            toolbar, "Xem quá trình", self.open_debug_window, "#D97706", "#B45309"
        ).pack(side="left", padx=4)
        self._make_toolbar_button(
            toolbar, "Xóa tất cả", self.clear_all, "#DC2626", "#B91C1C"
        ).pack(side="left", padx=4)

        content = tk.Frame(self.root, padx=10, pady=5)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=2)
        content.rowconfigure(0, weight=1)

        image_frame = tk.LabelFrame(content, text="Ảnh / Video / Camera", padx=6, pady=6)
        image_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        image_frame.rowconfigure(0, weight=1)
        image_frame.columnconfigure(0, weight=1)
        self.video_label = tk.Label(
            image_frame,
            text="Chưa chọn Ảnh, Video hoặc Camera",
            bg="#E0E0E0",
            font=("Arial", 14),
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")
        self.lbl_image = self.video_label
        image_frame.bind("<Configure>", self._resize_video_frame)

        results_frame = tk.Frame(content)
        results_frame.grid(row=0, column=1, sticky="nsew")
        results_frame.rowconfigure(1, weight=1)
        results_frame.columnconfigure(0, weight=1)

        tk.Label(
            results_frame,
            text="Biển số phát hiện và thời gian",
            font=("Arial", 11, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", pady=(0, 5))

        columns = ("time", "frame", "plate")
        self.tree = ttk.Treeview(
            results_frame, columns=columns, show="headings", height=12
        )
        self.tree.heading("time", text="Thời gian")
        self.tree.heading("frame", text="Frame")
        self.tree.heading("plate", text="Biển số")
        self.tree.column("time", width=85, anchor="center")
        self.tree.column("frame", width=75, anchor="center")
        self.tree.column("plate", width=130, anchor="center")
        self.tree.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(
            results_frame, orient="vertical", command=self.tree.yview
        )
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self.show_video_crop)

        result_frame = tk.LabelFrame(
            results_frame,
            text="Kết Quả Nhận Diện Trực Tiếp",
            padx=8,
            pady=6,
        )
        result_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.lbl_result = tk.Label(
            result_frame,
            text="---",
            font=("Consolas", 14, "bold"),
            fg="#D32F2F",
            wraplength=400,
        )
        self.lbl_result.pack()
        self.status_label = tk.Label(
            self.root, text="Chưa chọn ảnh, video hoặc camera", anchor="w", padx=12
        )
        self.status_label.pack(fill="x", pady=(0, 8))

    @property
    def available_methods(self):
        return tuple(self.KNN_METHODS) + tuple(
            name for name, _, _ in self.SVM_CONFIGURATIONS
        )

    @staticmethod
    def _make_toolbar_button(
        parent, text, command, background, hover_background, state="normal"
    ):
        button = tk.Button(
            parent,
            text=text,
            command=command,
            state=state,
            font=("Arial", 10, "bold"),
            fg="white",
            bg=background,
            activeforeground="white",
            activebackground=hover_background,
            disabledforeground="#E2E8F0",
            relief="flat",
            bd=0,
            padx=14,
            pady=9,
            cursor="hand2" if state == "normal" else "arrow",
        )
        button.bind(
            "<Enter>",
            lambda event: button.configure(
                bg=hover_background
            ) if button["state"] == "normal" else None,
        )
        button.bind(
            "<Leave>",
            lambda event: button.configure(
                bg=background
            ) if button["state"] == "normal" else None,
        )
        return button

    def select_image(self):
        file_path = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[
                ("Image Files", "*.jpg *.png *.jpeg *.bmp"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        if not file_path:
            return

        self.stop_video()
        self.media_path = file_path
        self.is_camera = False
        self.is_video = False
        self.last_video_frame = None
        self.video_photo = None
        self._clear_results()
        self.show_image_preview(file_path)
        self.lbl_result.configure(text=f"Đã chọn ảnh: {os.path.basename(file_path)}")
        self.status_label.configure(text=f"Đã chọn ảnh: {os.path.basename(file_path)}")

    def select_video(self):
        file_path = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[
                ("Video", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        if not file_path:
            return

        self.stop_video()
        self.media_path = file_path
        self.is_video = True
        self.is_camera = False
        self.last_video_frame = None
        self.video_photo = None
        self._clear_results()
        self.video_label.configure(
            image="",
            text=f"Đã chọn Video:\n{os.path.basename(file_path)}\n\nBấm Kiểm tra để phát và nhận diện",
        )
        self.status_label.configure(text=f"Đã chọn: {os.path.basename(file_path)}")
        self.lbl_result.configure(text="Sẵn sàng kiểm tra video...")

    def select_camera(self):
        self.stop_video()
        self.media_path = None
        self.is_video = True
        self.is_camera = True
        self.last_video_frame = None
        self.video_photo = None
        self._clear_results()
        self.video_label.configure(
            image="",
            text="Đã chọn Camera\n\nBấm Kiểm tra để bắt đầu nhận diện trực tiếp",
        )
        self.status_label.configure(text="Camera sẵn sàng")
        self.lbl_result.configure(text="Sẵn sàng kiểm tra camera...")

    def run_check(self):
        if self.is_camera or self.is_video:
            self.start_video_check()
        elif self.media_path:
            self.lbl_result.configure(text="Đang nhận diện ảnh...")
            self.root.update_idletasks()
            super().run_image_recognition()
        else:
            messagebox.showwarning(
                "Chưa chọn dữ liệu",
                "Vui lòng chọn ảnh, video hoặc camera trước.",
                parent=self.root,
            )

    def start_video_check(self):
        if not self.is_camera and not self.media_path:
            messagebox.showwarning(
                "Chưa chọn video", "Vui lòng chọn video trước.", parent=self.root
            )
            return
        if self.is_playing:
            return

        capture = cv2.VideoCapture(0) if self.is_camera else cv2.VideoCapture(self.media_path)
        if not capture.isOpened():
            capture.release()
            messagebox.showerror(
                "Không mở được nguồn video",
                "Không thể kết nối camera." if self.is_camera
                else f"Không thể mở tệp:\n{self.media_path}",
                parent=self.root,
            )
            return

        self.capture = capture
        self.fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.fps = 25.0
        self.detection_interval = max(1, int(round(self.fps / 5)))
        self.frame_index = 0
        self.plate_groups = []
        self._clear_results()
        self.is_playing = True
        self.check_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_label.configure(
            text="Camera đang phát và được kiểm tra..." if self.is_camera
            else "Video đang phát và được kiểm tra..."
        )
        self.lbl_result.configure(text="Đang chờ phát hiện biển số...")
        self._process_next_frame()

    def _process_next_frame(self):
        self.after_id = None
        if not self.is_playing or self.capture is None:
            return

        started_at = time.perf_counter()
        success, frame = self.capture.read()
        if not success:
            if self.is_camera:
                messagebox.showerror(
                    "Lỗi camera",
                    "Không nhận được hình ảnh từ camera.",
                    parent=self.root,
                )
            self._finish_video()
            return

        self.frame_index += 1
        timestamp = (self.frame_index - 1) / self.fps
        try:
            detections = (
                self._detect_plates(frame)
                if (self.frame_index - 1) % self.detection_interval == 0
                else []
            )
        except (cv2.error, ValueError, ZeroDivisionError) as error:
            self.stop_video()
            messagebox.showerror(
                "Lỗi nhận diện",
                f"Không thể xử lý frame {self.frame_index}:\n{error}",
                parent=self.root,
            )
            return

        display_frame = frame.copy()
        for detection in detections:
            x, y, width, height = detection["box"]
            color = (255, 0, 0)
            cv2.rectangle(
                display_frame, (x, y), (x + width, y + height), color, 3
            )
            label = detection["plate"]
            font_scale = 1.2
            text_thickness = 3
            text_y = max(y - 14, 38)
            cv2.putText(
                display_frame,
                label,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                text_thickness,
                cv2.LINE_AA,
            )

        self._show_video_frame(display_frame)
        for detection in detections:
            self._record_detection(detection, timestamp, display_frame)

        elapsed_ms = (time.perf_counter() - started_at) * 1000
        delay_ms = max(1, int(1000 / self.fps - elapsed_ms))
        self.after_id = self.root.after(delay_ms, self._process_next_frame)

    def _detect_plates(self, frame):
        frame_height, frame_width = frame.shape[:2]
        scale = min(1.5, 1920 / frame_width, 1080 / frame_height)
        if scale != 1.0:
            interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            processed_frame = cv2.resize(
                frame,
                (
                    max(1, int(frame_width * scale)),
                    max(1, int(frame_height * scale)),
                ),
                interpolation=interpolation,
            )
        else:
            processed_frame = frame

        _, threshold = Xu_ly_anh.preprocess(processed_frame)
        plate_reads = self._read_video_plate_candidates(
            processed_frame, threshold
        )

        if not plate_reads:
            gray = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
            enhanced = cv2.createCLAHE(
                clipLimit=2.0, tileGridSize=(8, 8)
            ).apply(gray)
            blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
            sharpened = cv2.addWeighted(enhanced, 1.4, blurred, -0.4, 0)
            enhanced_threshold = cv2.adaptiveThreshold(
                sharpened,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                19,
                9,
            )
            plate_reads = self._read_video_plate_candidates(
                processed_frame, enhanced_threshold
            )

        detections = []
        for result in plate_reads:
            x, y, width, height = result["box"]
            original_x = max(0, int(x / scale))
            original_y = max(0, int(y / scale))
            original_right = min(
                frame_width, int((x + width) / scale)
            )
            original_bottom = min(
                frame_height, int((y + height) / scale)
            )
            original_width = original_right - original_x
            original_height = original_bottom - original_y
            if original_width <= 0 or original_height <= 0:
                continue

            detections.append(
                {
                    "plate": result["plate"],
                    "distance": result["distance"],
                    "sharpness": result["sharpness"],
                    "box": (
                        original_x,
                        original_y,
                        original_width,
                        original_height,
                    ),
                    "crop": frame[
                        original_y:original_bottom,
                        original_x:original_right,
                    ].copy(),
                }
            )

        return self._remove_overlapping_detections(detections)

    @staticmethod
    def _remove_overlapping_detections(detections):
        selected = []
        for detection in sorted(detections, key=lambda item: item["distance"]):
            x, y, width, height = detection["box"]
            duplicate = False
            for existing in selected:
                other_x, other_y, other_width, other_height = existing["box"]
                left = max(x, other_x)
                top = max(y, other_y)
                right = min(x + width, other_x + other_width)
                bottom = min(y + height, other_y + other_height)
                intersection = max(0, right - left) * max(0, bottom - top)
                smaller_area = min(width * height, other_width * other_height)
                if smaller_area and intersection / smaller_area >= 0.5:
                    duplicate = True
                    break
            if not duplicate:
                selected.append(detection)
        return selected

    def _record_detection(self, detection, timestamp, frame_image):
        plate = detection["plate"]
        group = next(
            (
                candidate
                for candidate in reversed(self.plate_groups)
                if timestamp - candidate["last_seen"] <= 2.0
                and self._box_overlap_ratio(
                    detection["box"], candidate["last_box"]
                )
                >= 0.25
            ),
            None,
        )
        if group is None:
            group = {
                "variants": {},
                "last_seen": timestamp,
                "last_box": detection["box"],
                "item_id": None,
            }
            self.plate_groups.append(group)
        else:
            group["last_seen"] = timestamp
            group["last_box"] = detection["box"]

        variant = group["variants"].get(plate)
        if variant is None:
            variant = {
                "count": 0,
                "sharpness": 0.0,
                "best_sharpness": -1.0,
                "timestamp": timestamp,
                "frame": self.frame_index,
                "frame_image": frame_image.copy(),
                "box": detection["box"],
            }
            group["variants"][plate] = variant
        variant["count"] += 1
        variant["sharpness"] += detection["sharpness"]
        if detection["sharpness"] > variant["best_sharpness"]:
            variant["best_sharpness"] = detection["sharpness"]
            variant["timestamp"] = timestamp
            variant["frame"] = self.frame_index
            variant["frame_image"] = frame_image.copy()
            variant["box"] = detection["box"]

        best_plate, best_variant = max(
            group["variants"].items(),
            key=lambda item: (item[1]["count"], item[1]["sharpness"]),
        )
        values = (
            f"{best_variant['timestamp']:.2f}s",
            best_variant["frame"],
            best_plate,
        )
        if group["item_id"] is None:
            group["item_id"] = self.tree.insert("", "end", values=values)
        else:
            self.tree.item(group["item_id"], values=values)
        self.video_crops[group["item_id"]] = {
            "frame": best_variant["frame_image"],
            "box": best_variant["box"],
        }
        self.lbl_result.configure(
            text=f"Đang kiểm tra — phát hiện {len(self.plate_groups)} biển số."
        )

    def _show_video_frame(self, frame):
        self.last_video_frame = frame
        self._resize_video_frame()

    def _resize_video_frame(self, event=None):
        if self.last_video_frame is None:
            return

        rgb_frame = cv2.cvtColor(self.last_video_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        max_width = self.video_label.winfo_width()
        max_height = self.video_label.winfo_height()
        if max_width <= 1 or max_height <= 1:
            return

        scale = min(max_width / image.width, max_height / image.height)
        size = (
            max(1, int(image.width * scale)),
            max(1, int(image.height * scale)),
        )
        image = image.resize(size, Image.LANCZOS)
        self.video_photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.video_photo, text="")

    def _finish_video(self):
        self._release_capture()
        self.is_playing = False
        self.check_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

        for group in self.plate_groups:
            best_plate, best_variant = max(
                group["variants"].items(),
                key=lambda item: (
                    item[1]["count"],
                    item[1]["sharpness"],
                ),
            )
            values = (
                f"{best_variant['timestamp']:.2f}s",
                best_variant["frame"],
                best_plate,
            )
            item_id = group["item_id"]
            if item_id is None:
                item_id = self.tree.insert("", "end", values=values)
                group["item_id"] = item_id
            else:
                self.tree.item(item_id, values=values)
            self.video_crops[item_id] = {
                "frame": best_variant["frame_image"],
                "box": best_variant["box"],
            }

        if self.is_camera:
            self.status_label.configure(
                text=f"Đã dừng camera. Tìm thấy {len(self.plate_groups)} biển số."
            )
            result_prefix = "Đã dừng camera"
        else:
            self.status_label.configure(
                text=f"Đã kiểm tra xong. Tìm thấy {len(self.plate_groups)} biển số."
            )
            result_prefix = "Đã kiểm tra xong"
        self.lbl_result.configure(
            text=f"{result_prefix}. Tìm thấy {len(self.plate_groups)} biển số."
        )

    def stop_video(self, finalize=False):
        was_playing = self.is_playing
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self._release_capture()
        self.is_playing = False
        if finalize and was_playing:
            self._finish_video()
            return
        if hasattr(self, "check_button"):
            self.check_button.configure(state="normal")
        if hasattr(self, "stop_button"):
            self.stop_button.configure(state="disabled")

    def _release_capture(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _clear_results(self):
        if hasattr(self, "tree"):
            self.tree.delete(*self.tree.get_children())
        self.video_crops.clear()
        self.plate_groups = []

    def show_video_crop(self, event=None):
        selected_items = self.tree.selection()
        if not selected_items:
            return
        selected = self.video_crops.get(selected_items[0])
        if selected is None:
            return

        frame = selected["frame"].copy()
        x, y, width, height = selected["box"]
        cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 0, 0), 3)
        self._show_video_frame(frame)

    def clear_all(self):
        self.stop_video()
        self.is_camera = False
        self.last_video_frame = None
        self.video_photo = None
        super().clear_all()
        self.status_label.configure(text="Chưa chọn ảnh, video hoặc camera")


if __name__ == "__main__":
    root = tk.Tk()
    app = VideoPlateApp(root)
    if hasattr(app, "check_button"):
        root.protocol("WM_DELETE_WINDOW", lambda: (app.stop_video(), root.destroy()))
        root.mainloop()