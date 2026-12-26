import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from difflib import SequenceMatcher
import os
import Xu_ly_anh

class BienSoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE (ẢNH & VIDEO)")
        self.root.geometry("1100x750")
        self.root.resizable(False, False)

        self.media_path = None
        self.is_video = False
        self.video_crops = {}
        self.recognition_method = tk.StringVar(value="SVM")
        
        self.debug_dir = "debug_steps"
        os.makedirs(self.debug_dir, exist_ok=True)

        self.load_recognition_models()

        title_label = tk.Label(root, text="HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE THÔNG MINH", font=("Arial", 18, "bold"), fg="#1E88E5")
        title_label.pack(pady=10)

        model_frame = tk.LabelFrame(root, text="Phương pháp nhận diện", padx=8, pady=3)
        model_frame.pack(pady=(0, 5))
        ttk.Radiobutton(
            model_frame, text="KNN", variable=self.recognition_method, value="KNN"
        ).pack(side="left", padx=8)
        ttk.Radiobutton(
            model_frame, text="SVM", variable=self.recognition_method, value="SVM"
        ).pack(side="left", padx=8)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=5)

        tk.Button(btn_frame, text="Chọn Ảnh", font=("Arial", 10, "bold"), bg="#4CAF50", fg="white", width=14, height=2, command=self.select_image).grid(row=0, column=0, padx=5)
        tk.Button(btn_frame, text="Chọn Video", font=("Arial", 10, "bold"), bg="#FF9800", fg="white", width=14, height=2, command=self.select_video).grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text="Nhận diện ảnh", font=("Arial", 10, "bold"), bg="#2196F3", fg="white", width=15, height=2, command=self.run_image_recognition).grid(row=0, column=2, padx=5)
        tk.Button(btn_frame, text="Nhận diện video", font=("Arial", 10, "bold"), bg="#009688", fg="white", width=15, height=2, command=self.run_video_recognition).grid(row=0, column=3, padx=5)
        tk.Button(btn_frame, text="Xem Quá Trình Ảnh", font=("Arial", 10, "bold"), bg="#9C27B0", fg="white", width=18, height=2, command=self.open_debug_window).grid(row=0, column=4, padx=5)
        tk.Button(btn_frame, text="Xóa Tất Cả", font=("Arial", 10, "bold"), bg="#f44336", fg="white", width=14, height=2, command=self.clear_all).grid(row=0, column=5, padx=5)

        main_content_frame = tk.Frame(root)
        main_content_frame.pack(pady=10, fill="both", expand=True, padx=20)

        img_frame = tk.Frame(main_content_frame, bd=2, relief="groove")
        img_frame.pack(side="left", padx=5)

        self.lbl_image = tk.Label(img_frame, text="Chưa chọn Ảnh hoặc Video", font=("Arial", 12), width=55, height=22, bg="#E0E0E0")
        self.lbl_image.pack()

        log_frame = tk.Frame(main_content_frame)
        log_frame.pack(side="right", padx=5, fill="both", expand=True)

        tk.Label(log_frame, text="Lịch Sử Nhận Diện Video & Thời Gian", font=("Arial", 11, "bold")).pack(anchor="w")
        
        self.tree = ttk.Treeview(log_frame, columns=("Time", "Frame", "Plate"), show="headings", height=13)
        self.tree.heading("Time", text="Thời gian (s)")
        self.tree.heading("Frame", text="Frame số")
        self.tree.heading("Plate", text="Biển số phát hiện")
        self.tree.column("Time", width=90, anchor="center")
        self.tree.column("Frame", width=80, anchor="center")
        self.tree.column("Plate", width=140, anchor="center")
        self.tree.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self.show_video_crop)

        result_frame = tk.LabelFrame(root, text=" Kết Quả Nhận Diện Trực Tiếp ", font=("Arial", 11, "bold"), fg="#333", padx=10, pady=5)
        result_frame.pack(fill="x", padx=20, pady=5)

        self.lbl_result = tk.Label(result_frame, text="---", font=("Consolas", 18, "bold"), fg="#D32F2F")
        self.lbl_result.pack()

    def load_recognition_models(self):
        try:
            npaClassifications = np.loadtxt("tim_chu.txt", np.float32)
            npaFlattenedImages = np.loadtxt("hinh_chu.txt", np.float32)
            npaClassifications = npaClassifications.reshape((npaClassifications.size, 1))

            self.kNearest = cv2.ml.KNearest_create()
            self.kNearest.train(npaFlattenedImages, cv2.ml.ROW_SAMPLE, npaClassifications)

            self.feature_mean = npaFlattenedImages.mean(axis=0)
            self.feature_scale = npaFlattenedImages.std(axis=0)
            self.feature_scale[self.feature_scale < 1e-6] = 1.0
            normalized_images = (npaFlattenedImages - self.feature_mean) / self.feature_scale

            self.character_model = cv2.ml.SVM_create()
            self.character_model.setType(cv2.ml.SVM_C_SVC)
            self.character_model.setKernel(cv2.ml.SVM_LINEAR)
            self.character_model.setC(1.0)
            self.character_model.train(
                normalized_images.astype(np.float32),
                cv2.ml.ROW_SAMPLE,
                np.rint(npaClassifications).astype(np.int32)
            )
        except Exception as e:
            messagebox.showerror("Lỗi Model", f"Không thể tải dữ liệu huấn luyện KNN/SVM:\n{e}")

    def recognize_character(self, char_image):
        sample = cv2.resize(char_image, (20, 30)).reshape((1, 20 * 30))
        sample = np.float32(sample)
        _, knn_result, _, distance = self.kNearest.findNearest(sample, k=1)

        if self.recognition_method.get() == "KNN":
            prediction = knn_result
        else:
            normalized_sample = np.float32(
                (sample - self.feature_mean) / self.feature_scale
            )
            _, prediction = self.character_model.predict(normalized_sample)

        recognized_char = str(chr(int(prediction[0][0])))
        return self.correct_b_d_confusion(char_image, recognized_char), float(distance[0][0])

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg *.bmp")])
        if file_path:
            self.media_path = file_path
            self.is_video = False
            self.show_image_preview(file_path)
            self.lbl_result.config(text=f"Đã chọn ảnh: {os.path.basename(file_path)}")
            self.tree.delete(*self.tree.get_children())
            self.video_crops.clear()

    def select_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if file_path:
            self.media_path = file_path
            self.is_video = True
            self.lbl_image.config(image="", text=f"Đã chọn Video:\n{os.path.basename(file_path)}\n\nBấm 'Nhận diện video' để quét.", bg="#FFF3E0", width=55, height=22)
            self.lbl_result.config(text="Sẵn sàng quét video...")
            self.tree.delete(*self.tree.get_children())
            self.video_crops.clear()

    def show_image_preview(self, path):
        img = Image.open(path)
        img.thumbnail((450, 320))
        self.tk_img = ImageTk.PhotoImage(img)
        self.lbl_image.config(image=self.tk_img, text="", width=0, height=0)

    def show_video_crop(self, event=None):
        selected_items = self.tree.selection()
        if not selected_items:
            return

        crop = self.video_crops.get(selected_items[0])
        if crop is None:
            return

        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop)
        image.thumbnail((450, 320))
        self.tk_img = ImageTk.PhotoImage(image)
        self.lbl_image.config(image=self.tk_img, text="", width=0, height=0)

    @staticmethod
    def plates_are_similar(first, second):
        if first == second:
            return True
        if min(len(first), len(second)) < 7 or abs(len(first) - len(second)) > 1:
            return False
        return SequenceMatcher(None, first, second).ratio() >= 0.85

    @staticmethod
    def sort_char_boxes_reading_order(char_boxes, plate_height):
        boxes_by_row = sorted(char_boxes, key=lambda box: box[1] + box[3] / 2)
        if len(boxes_by_row) < 2:
            return boxes_by_row

        row_gaps = [
            (boxes_by_row[index + 1][1] + boxes_by_row[index + 1][3] / 2)
            - (boxes_by_row[index][1] + boxes_by_row[index][3] / 2)
            for index in range(len(boxes_by_row) - 1)
        ]
        split_index = max(range(len(row_gaps)), key=row_gaps.__getitem__)
        if row_gaps[split_index] <= plate_height * 0.2:
            return sorted(char_boxes, key=lambda box: box[0])

        top_row = sorted(boxes_by_row[:split_index + 1], key=lambda box: box[0])
        bottom_row = sorted(boxes_by_row[split_index + 1:], key=lambda box: box[0])
        return top_row + bottom_row

    @staticmethod
    def filter_char_boxes(char_boxes, plate_width):
        left_margin = max(2, int(plate_width * 0.02))
        return [
            box for box in char_boxes
            if box[0] > left_margin and 0.17 <= box[2] / box[3] <= 0.85
        ]

    @staticmethod
    def _box_overlap_ratio(first, second):
        x, y, width, height = first
        other_x, other_y, other_width, other_height = second
        intersection_width = max(
            0, min(x + width, other_x + other_width) - max(x, other_x)
        )
        intersection_height = max(
            0, min(y + height, other_y + other_height) - max(y, other_y)
        )
        intersection = intersection_width * intersection_height
        smaller_area = min(width * height, other_width * other_height)
        return intersection / smaller_area if smaller_area else 0

    def _extract_character_boxes(self, roi):
        plate_height, plate_width = roi.shape[:2]
        if plate_height == 0 or plate_width == 0:
            return []

        eroded_roi = cv2.erode(roi, np.ones((2, 2), np.uint8), iterations=1)
        box_variants = []
        for binary in (roi, eroded_roi):
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            char_boxes = []
            for contour in contours:
                x, y, width, height = cv2.boundingRect(contour)
                if (
                    height / plate_height > 0.25
                    and width / plate_width < 0.4
                ):
                    char_boxes.append((x, y, width, height))

            char_boxes = self.filter_char_boxes(char_boxes, plate_width)
            char_boxes = self.sort_char_boxes_reading_order(
                char_boxes, plate_height
            )
            box_variants.append(char_boxes)

        return min(
            box_variants,
            key=lambda boxes: (
                0 if 7 <= len(boxes) <= 9 else 1,
                abs(len(boxes) - 8),
            ),
        )

    def _find_plate_regions(self, canny_image):
        frame_height, frame_width = canny_image.shape[:2]
        frame_area = frame_height * frame_width
        dilated = cv2.dilate(
            canny_image, np.ones((3, 3), np.uint8), iterations=1
        )
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:100]

        plate_regions = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            area = width * height
            if (
                height == 0
                or width < 24
                or height < 16
                or area < max(250, int(frame_area * 0.0003))
                or area > frame_area * 0.18
                or not 0.65 <= width / height <= 7.5
            ):
                continue

            region = (x, y, width, height)
            if not any(
                self._box_overlap_ratio(region, existing) >= 0.85
                for existing in plate_regions
            ):
                plate_regions.append(region)

        return plate_regions

    def _read_video_plate_candidates(self, frame, threshold):
        plate_reads = []
        for x, y, width, height in self._find_plate_regions(
            cv2.Canny(threshold, 250, 255)
        ):
            roi = threshold[y:y + height, x:x + width]
            char_boxes = self._extract_character_boxes(roi)
            if not 7 <= len(char_boxes) <= 9:
                continue

            characters = []
            distances = []
            for char_x, char_y, char_width, char_height in char_boxes:
                char_image = roi[
                    char_y:char_y + char_height,
                    char_x:char_x + char_width,
                ]
                character, distance = self.recognize_character(char_image)
                characters.append(character)
                distances.append(distance)

            gray_crop = cv2.cvtColor(
                frame[y:y + height, x:x + width], cv2.COLOR_BGR2GRAY
            )
            sharpness = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
            plate_reads.append(
                {
                    "plate": "".join(characters).strip().upper(),
                    "distance": sum(distances) / len(distances),
                    "sharpness": sharpness,
                    "box": (x, y, width, height),
                }
            )

        return plate_reads

    @staticmethod
    def correct_b_d_confusion(char_image, recognized_char):
        if recognized_char != "D":
            return recognized_char

        binary = np.where(char_image > 127, 255, 0).astype(np.uint8)
        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            return recognized_char

        small_holes = sum(
            1
            for index, contour_info in enumerate(hierarchy[0])
            if contour_info[3] >= 0
            and 40 <= cv2.contourArea(contours[index]) <= 130
        )
        return "B" if small_holes >= 2 else recognized_char

    def run_recognition(self):
        if not self.media_path:
            messagebox.showwarning("Cảnh Báo", "Vui lòng chọn Ảnh hoặc Video trước!")
            return

        if self.is_video:
            self.process_video()
        else:
            self.process_single_image()

    def run_image_recognition(self):
        if not self.media_path or self.is_video:
            messagebox.showwarning("Cảnh Báo", "Vui lòng chọn ảnh trước khi nhận diện!")
            return
        self.process_single_image()

    def run_video_recognition(self):
        if not self.media_path or not self.is_video:
            messagebox.showwarning("Cảnh Báo", "Vui lòng chọn video trước khi nhận diện!")
            return
        self.process_video()

    def process_single_image(self):
        img = cv2.imread(self.media_path)
        if img is None:
            return

        height, width = img.shape[:2]
        scale = min(1920 / width, 1080 / height)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        height, width = img.shape[:2]

        plate_crop_path = os.path.join(self.debug_dir, "5_bienso_cat.jpg")
        if os.path.exists(plate_crop_path):
            os.remove(plate_crop_path)
        
        cv2.imwrite(os.path.join(self.debug_dir, "1_goc.jpg"), img)
        
        imgGrayscaleplate, imgThreshplate = Xu_ly_anh.preprocess(img)
        cv2.imwrite(os.path.join(self.debug_dir, "2_anhxam.jpg"), imgGrayscaleplate)
        cv2.imwrite(os.path.join(self.debug_dir, "3_nhiphan.jpg"), imgThreshplate)

        canny_image = cv2.Canny(imgThreshplate, 250, 255)
        cv2.imwrite(os.path.join(self.debug_dir, "4_canny.jpg"), canny_image)

        plate_regions = self._find_plate_regions(canny_image)

        if not plate_regions:
            self.lbl_result.config(text="Không tìm thấy biển số xe!")
            return

        recognition_candidates = []
        crop_candidates = []
        for x, y, w, h in plate_regions:
            roi = imgThreshplate[y:y + h, x:x + w]
            char_boxes = self._extract_character_boxes(roi)
            padding_x = max(2, int(w * 0.03))
            padding_y = max(2, int(h * 0.03))
            crop_x1 = max(0, x - padding_x)
            crop_y1 = max(0, y - padding_y)
            crop_x2 = min(width, x + w + padding_x)
            crop_y2 = min(height, y + h + padding_y)
            plate_crop = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
            crop_candidates.append(
                (
                    0 if len(char_boxes) >= 4 else 1,
                    abs(len(char_boxes) - 8),
                    plate_crop,
                )
            )

            plate_chars = ""
            character_distances = []
            for (cx, cy, cw, ch) in char_boxes:
                char_img = roi[cy:cy+ch, cx:cx+cw]
                recognized_char, distance = self.recognize_character(char_img)
                plate_chars += recognized_char
                character_distances.append(distance)

            if 7 <= len(plate_chars) <= 9:
                average_distance = sum(character_distances) / len(character_distances)
                recognition_candidates.append(
                    (plate_chars, average_distance, plate_crop)
                )

        if recognition_candidates:
            recognized_text, _, plate_crop = min(
                recognition_candidates,
                key=lambda candidate: candidate[1]
            )
            if not cv2.imwrite(plate_crop_path, plate_crop):
                messagebox.showerror(
                    "Lỗi lưu ảnh",
                    f"Không thể lưu ảnh biển số:\n{plate_crop_path}",
                    parent=self.root,
                )
                return
            self.lbl_result.config(text=f"BIỂN SỐ: {recognized_text}")
            messagebox.showinfo("Thành công", f"Đã nhận diện thành công biển số: {recognized_text}\nBạn có thể bấm 'Xem Quá Trình Ảnh' để kiểm tra các bước xử lý.")
        else:
            _, _, plate_crop = min(
                crop_candidates, key=lambda candidate: candidate[:2]
            )
            if not cv2.imwrite(plate_crop_path, plate_crop):
                messagebox.showerror(
                    "Lỗi lưu ảnh",
                    f"Không thể lưu ảnh biển số:\n{plate_crop_path}",
                    parent=self.root,
                )
                return
            self.lbl_result.config(
                text="Đã cắt vùng nghi là biển số nhưng chưa đọc đủ ký tự."
            )

    def process_video(self):
        cap = cv2.VideoCapture(self.media_path)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror(
                "Không mở được video",
                f"Không thể mở tệp:\n{self.media_path}",
                parent=self.root,
            )
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        sample_interval = max(1, int(round(fps / 5)))

        self.tree.delete(*self.tree.get_children())
        self.video_crops.clear()
        frame_count = 0
        plate_groups = []

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if (frame_count - 1) % sample_interval != 0:
                    continue

                frame_height, frame_width = frame.shape[:2]
                scale = min(
                    1.5,
                    1920 / frame_width,
                    1080 / frame_height,
                )
                if scale != 1.0:
                    interpolation = (
                        cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
                    )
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
                    sharpened = cv2.addWeighted(
                        enhanced, 1.4, blurred, -0.4, 0
                    )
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

                if not plate_reads:
                    continue

                best_read = min(
                    plate_reads,
                    key=lambda result: (
                        result["distance"],
                        -result["sharpness"],
                    ),
                )
                normalized_plate = best_read["plate"]
                timestamp = (frame_count - 1) / fps
                group = next(
                    (
                        candidate_group
                        for candidate_group in reversed(plate_groups)
                        if timestamp - candidate_group["last_seen"] <= 2.0
                        and self._box_overlap_ratio(
                            best_read["box"], candidate_group["last_box"]
                        ) >= 0.25
                    ),
                    None,
                )
                if group is None:
                    group = {
                        "variants": {},
                        "last_seen": timestamp,
                        "last_box": best_read["box"],
                    }
                    plate_groups.append(group)
                else:
                    group["last_seen"] = timestamp
                    group["last_box"] = best_read["box"]

                variant = group["variants"].get(normalized_plate)
                if variant is None:
                    variant = {
                        "count": 0,
                        "sharpness": 0.0,
                        "best_sharpness": -1.0,
                        "frame": frame_count,
                        "timestamp": timestamp,
                        "crop": None,
                    }
                    group["variants"][normalized_plate] = variant

                variant["count"] += 1
                variant["sharpness"] += best_read["sharpness"]
                if best_read["sharpness"] > variant["best_sharpness"]:
                    x, y, width, height = best_read["box"]
                    left = max(0, int(x / scale))
                    top = max(0, int(y / scale))
                    right = min(frame_width, int((x + width) / scale))
                    bottom = min(frame_height, int((y + height) / scale))
                    variant["best_sharpness"] = best_read["sharpness"]
                    variant["frame"] = frame_count
                    variant["timestamp"] = timestamp
                    variant["crop"] = frame[top:bottom, left:right].copy()
        finally:
            cap.release()

        for group in plate_groups:
            best_plate, best_variant = max(
                group["variants"].items(),
                key=lambda item: (
                    item[1]["count"],
                    item[1]["sharpness"],
                ),
            )
            item_id = self.tree.insert(
                "", "end",
                values=(
                    f"{best_variant['timestamp']}s",
                    f"Frame {best_variant['frame']}",
                    best_plate
                )
            )
            self.video_crops[item_id] = best_variant["crop"]
        detected_count = len(plate_groups)

        if detected_count:
            result_text = (
                f"Đã quét xong video. Tìm thấy {detected_count} nhóm biển số."
            )
        else:
            result_text = "Đã quét xong video nhưng chưa nhận diện được biển số."
        self.lbl_result.config(text=result_text)
        messagebox.showinfo(
            "Hoàn Tất",
            f"Đã quét xong video!\nTìm thấy {detected_count} nhóm biển số.",
            parent=self.root,
        )

    def open_debug_window(self):
        """Mở cửa sổ mới hiển thị tất cả các ảnh trong quá trình xử lý"""
        debug_win = tk.Toplevel(self.root)
        debug_win.title("Quá Trình Xử Lý Ảnh Biển Số Xe")
        debug_win.geometry("900x600")

        steps = [
            ("1. Ảnh Gốc", "1_goc.jpg"),
            ("2. Ảnh Xám", "2_anhxam.jpg"),
            ("3. Ảnh Nhị Phân", "3_nhiphan.jpg"),
            ("4. Phát Hiện Canny", "4_canny.jpg"),
            ("5. Vùng Biển Số Cắt Được", "5_bienso_cat.jpg")
        ]

        canvas = tk.Canvas(debug_win)
        scrollbar = ttk.Scrollbar(debug_win, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        for title, filename in steps:
            img_path = os.path.join(self.debug_dir, filename)
            lbl_title = tk.Label(scrollable_frame, text=title, font=("Arial", 12, "bold"), fg="#1565C0")
            lbl_title.pack(pady=5)

            if os.path.exists(img_path):
                img = Image.open(img_path)
                img.thumbnail((700, 400))
                tk_img = ImageTk.PhotoImage(img)
                lbl_img = tk.Label(scrollable_frame, image=tk_img)
                lbl_img.image = tk_img
                lbl_img.pack(pady=5)
            else:
                tk.Label(scrollable_frame, text="(Chưa có dữ liệu - Hãy bấm 'Nhận Diện' một bức ảnh trước)", font=("Arial", 10, "italic")).pack(pady=5)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def clear_all(self):
        self.media_path = None
        self.is_video = False
        self.lbl_image.config(image="", text="Chưa chọn Ảnh hoặc Video", bg="#E0E0E0", width=55, height=22)
        self.lbl_result.config(text="---")
        self.tree.delete(*self.tree.get_children())
        self.video_crops.clear()
        
        for f in os.listdir(self.debug_dir):
            try:
                os.remove(os.path.join(self.debug_dir, f))
            except:
                pass
        messagebox.showinfo("Đã Xóa", "Đã dọn dẹp sạch sẽ toàn bộ ảnh tạm và lịch sử quét!")

if __name__ == "__main__":
    root = tk.Tk()
    app = BienSoApp(root)
    root.mainloop()