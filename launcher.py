import customtkinter as ctk
import tkinter.font as tkfont
from tkinter import messagebox
import cv2
from PIL import Image
import uuid
import time
import os
import threading
import serial
from datetime import datetime
from ultralytics import YOLO

# Import local database manager
from db.local_db import LocalDatabaseManager

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

# ==============================================================================
# FOUNDATION UNIVERSITY BRAND PALETTE
# ==============================================================================
FU_MAROON       = "#800000"
FU_MAROON_DARK  = "#5C0000"
FU_WHITE        = "#FFFFFF"
FU_GRAY         = "#383838"
FU_AGRI_GREEN   = "#357a38"
FU_AGRI_GREEN_D = "#26592a"

BG_APP          = "#141414"
BG_PANEL        = "#1E1E1E"
BG_CARD         = "#262626"
BG_CARD_ALT     = "#2C2C2C"
BORDER_SUBTLE   = "#3A3A3A"
TEXT_PRIMARY    = FU_WHITE
TEXT_SECONDARY  = "#B7B7B7"
TEXT_MUTED      = "#7A7A7A"

COLOR_FERTILE   = FU_AGRI_GREEN
COLOR_INFERTILE = "#E67E22"
COLOR_ABNORMAL  = "#C0392B"
COLOR_IDLE      = "#5A5A5A"

RADIUS_CARD = 10
RADIUS_CHIP = 6
PAD = 16

IMAGE_STORAGE_DIR = "local_scans"
os.makedirs(IMAGE_STORAGE_DIR, exist_ok=True)


def resolve_font(preferred, fallback, size, weight="normal"):
    installed = set(tkfont.families())
    family = preferred if preferred in installed else fallback
    return ctk.CTkFont(family=family, size=size, weight=weight)


class FUHatcheryEdgeApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Foundation University — Duck Egg Fertility Classifier")
        self.geometry("1440x840")
        self.minsize(1180, 720)
        self.configure(fg_color=BG_APP)

        # Resolve typography
        self.F_UNIV_TITLE = resolve_font("Times New Roman", "Times New Roman", 19, "bold")
        self.F_HEADLINE   = resolve_font("Bebas Neue Pro", "Segoe UI", 15, "bold")
        self.F_BADGE      = resolve_font("Bebas Neue Pro", "Segoe UI", 30, "bold")
        self.F_SUBHEAD    = resolve_font("Helvetica Neue", "Segoe UI Semibold", 13, "bold")
        self.F_BODY       = resolve_font("Helvetica Neue", "Segoe UI", 12, "normal")
        self.F_BODY_SM    = resolve_font("Helvetica Neue", "Segoe UI", 11, "normal")
        self.F_MONO       = ctk.CTkFont(family="Consolas", size=11)

        # Database connection
        self.db = LocalDatabaseManager()

        # Serial Hardware Link (Graces gracefully if offline)
        self.serial_conn = None
        self.serial_ok = False
        try:
            self.serial_conn = serial.Serial('COM3', 115200, timeout=1)
            time.sleep(1)
            self.serial_ok = True
        except Exception:
            self.serial_ok = False

        # Model pipeline state
        self.model = None
        self.model_error = None
        try:
            self.model = YOLO("models/weights/best.pt")
        except Exception as exc:
            self.model_error = str(exc)

        # Optical camera state
        self.cap = None
        self.camera_error = None
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.camera_error = "Camera index 0 could not be opened."
                self.cap = None
        except Exception as exc:
            self.camera_error = str(exc)
            self.cap = None

        self.is_session_active = False
        self.current_session_uuid = None
        self.current_batch_code = ""
        self.latest_raw_frame = None
        self.latest_annotated_frame = None
        self.realtime_inference_interval = 0.25
        self._last_realtime_inference = 0.0

        self.count_fertile = 0
        self.count_infertile = 0
        self.count_abnormal = 0
        self.log_rows = []

        self._is_closing = False
        self._video_feed_job = None
        self._clock_job = None

        # Build interface
        self._build_header()
        self._build_status_strip()
        self._build_main_content()
        self.update_video_feed()

        # Background sync loop thread
        self.sync_thread = threading.Thread(target=self._background_sync_worker, daemon=True)
        self.sync_thread.start()

        self.protocol("WM_DELETE_WINDOW", self.on_close_request)

    # ------------------------------------------------------------------
    # HEADER
    # ------------------------------------------------------------------
    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=FU_MAROON, corner_radius=0, height=64)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        text_col = ctk.CTkFrame(header, fg_color="transparent")
        text_col.pack(side="left", padx=(24, 0), pady=8)

        ctk.CTkLabel(
            text_col, text="FOUNDATION UNIVERSITY",
            font=self.F_UNIV_TITLE, text_color=FU_WHITE,
        ).pack(anchor="w")

        ctk.CTkLabel(
            text_col,
            text="College of Agriculture  ·  Duck Egg Fertility Classification System",
            font=self.F_BODY_SM, text_color="#E8CFCF",
        ).pack(anchor="w", pady=(2, 0))

        self.lbl_clock = ctk.CTkLabel(header, text="", font=self.F_BODY_SM, text_color="#E8CFCF")
        self.lbl_clock.pack(side="right", padx=24)
        self._tick_clock()

    def _tick_clock(self):
        if self._is_closing:
            return
        self.lbl_clock.configure(text=datetime.now().strftime("%A, %d %B %Y   %H:%M:%S"))
        self._clock_job = self.after(1000, self._tick_clock)

    # ------------------------------------------------------------------
    # STATUS STRIP
    # ------------------------------------------------------------------
    def _build_status_strip(self):
        strip = ctk.CTkFrame(self, fg_color=BG_PANEL, corner_radius=0, height=34)
        strip.pack(fill="x", side="top")
        strip.pack_propagate(False)

        inner = ctk.CTkFrame(strip, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=24)

        cam_ok = self.cap is not None
        self._status_pill(inner, "CAMERA", cam_ok, note="unavailable")
        self._status_pill(inner, "MODEL", self.model is not None)
        self._status_pill(inner, "SERIAL LINK", self.serial_ok, note="not connected")

        # Dynamic Sync Counter Status
        self.lbl_sync_pill = ctk.CTkLabel(
            inner, text="●  SYNC: 0 PENDING", font=self.F_BODY_SM, text_color=FU_AGRI_GREEN
        )
        self.lbl_sync_pill.pack(side="left", padx=(0, 20))

        self.lbl_session_pill = ctk.CTkLabel(
            inner, text="●  NO ACTIVE SESSION", font=self.F_BODY_SM, text_color=TEXT_MUTED
        )
        self.lbl_session_pill.pack(side="right")

    def _status_pill(self, parent, label, ok, note=None):
        color = FU_AGRI_GREEN if ok else COLOR_ABNORMAL
        text = f"●  {label}: {'OK' if ok else (note or 'OFFLINE').upper()}"
        ctk.CTkLabel(parent, text=text, font=self.F_BODY_SM, text_color=color).pack(
            side="left", padx=(0, 20)
        )

    # ------------------------------------------------------------------
    # MAIN LAYOUT
    # ------------------------------------------------------------------
    def _build_main_content(self):
        container = ctk.CTkFrame(self, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=PAD, pady=PAD)
        container.grid_columnconfigure(0, weight=3)
        container.grid_columnconfigure(1, weight=0, minsize=360)
        container.grid_rowconfigure(0, weight=1)

        self._build_camera_panel(container)
        self._build_control_column(container)

    def _build_camera_panel(self, parent):
        panel = ctk.CTkFrame(parent, fg_color=BG_PANEL, corner_radius=RADIUS_CARD)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, PAD))
        panel.grid_rowconfigure(1, weight=1)
        panel.grid_columnconfigure(0, weight=1)

        header_row = ctk.CTkFrame(panel, fg_color="transparent")
        header_row.grid(row=0, column=0, sticky="ew", padx=PAD, pady=(PAD, 8))
        ctk.CTkLabel(
            header_row, text="LIVE CANDLING FEED", font=self.F_HEADLINE, text_color=TEXT_PRIMARY
        ).pack(side="left")
        self.lbl_feed_meta = ctk.CTkLabel(
            header_row, text="—", font=self.F_MONO, text_color=TEXT_MUTED
        )
        self.lbl_feed_meta.pack(side="right")

        video_wrap = ctk.CTkFrame(panel, fg_color="#0B0B0B", corner_radius=RADIUS_CARD)
        video_wrap.grid(row=1, column=0, sticky="nsew", padx=PAD, pady=(0, PAD))
        video_wrap.grid_rowconfigure(0, weight=1)
        video_wrap.grid_columnconfigure(0, weight=1)

        self.cam_label = ctk.CTkLabel(
            video_wrap, text="Initializing camera stream…",
            font=self.F_BODY, text_color=TEXT_MUTED,
        )
        self.cam_label.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(
            video_wrap, text="Align egg within frame center for stable detection",
            font=self.F_BODY_SM, text_color="#6E6E6E",
        ).grid(row=1, column=0, sticky="s", pady=(0, 8))

    def _build_control_column(self, parent):
        col = ctk.CTkScrollableFrame(
            parent, fg_color="transparent", scrollbar_button_color=BORDER_SUBTLE
        )
        col.grid(row=0, column=1, sticky="nsew")

        self._build_session_card(col)
        self._build_result_card(col)
        self._build_metrics_card(col)
        self._build_log_card(col)

    def _section_title(self, parent, text):
        ctk.CTkLabel(parent, text=text, font=self.F_HEADLINE, text_color=TEXT_SECONDARY).pack(
            anchor="w", pady=(0, 8)
        )

    def _card(self, parent, accent=None):
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=RADIUS_CARD)
        if accent:
            ctk.CTkFrame(card, fg_color=accent, width=4, corner_radius=0).place(
                relx=0, rely=0, relheight=1
            )
        return card

    def _build_session_card(self, parent):
        self._section_title(parent, "SESSION SETUP")
        card = self._card(parent)
        card.pack(fill="x", pady=(0, 20))
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=(20, 16), pady=16)

        ctk.CTkLabel(body, text="Batch code", font=self.F_BODY_SM, text_color=TEXT_MUTED).pack(
            anchor="w", pady=(0, 4)
        )
        self.entry_batch = ctk.CTkEntry(
            body, placeholder_text="e.g. BATCH-2026-01", font=self.F_BODY,
            height=36, corner_radius=RADIUS_CHIP, fg_color=BG_CARD_ALT,
            border_color=BORDER_SUBTLE, border_width=1,
        )
        self.entry_batch.pack(fill="x", pady=(0, 12))

        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x", pady=(0, 12))
        row.grid_columnconfigure((0, 1), weight=1)

        col_a = ctk.CTkFrame(row, fg_color="transparent")
        col_a.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ctk.CTkLabel(col_a, text="Breed", font=self.F_BODY_SM, text_color=TEXT_MUTED).pack(anchor="w", pady=(0, 4))
        self.combo_breed = ctk.CTkOptionMenu(
            col_a, values=["KAYUMANGGI", "ITIM", "KHAKI"], font=self.F_BODY, height=34,
            fg_color=BG_CARD_ALT, button_color=FU_MAROON, button_hover_color=FU_MAROON_DARK,
            corner_radius=RADIUS_CHIP,
        )
        self.combo_breed.pack(fill="x")

        col_b = ctk.CTkFrame(row, fg_color="transparent")
        col_b.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        ctk.CTkLabel(col_b, text="Stage", font=self.F_BODY_SM, text_color=TEXT_MUTED).pack(anchor="w", pady=(0, 4))
        self.combo_stage = ctk.CTkOptionMenu(
            col_b, values=["DAY 10", "DAY 18", "DAY 25"], font=self.F_BODY, height=34,
            fg_color=BG_CARD_ALT, button_color=FU_MAROON, button_hover_color=FU_MAROON_DARK,
            corner_radius=RADIUS_CHIP,
        )
        self.combo_stage.pack(fill="x")

        self.lbl_form_error = ctk.CTkLabel(
            body, text="", font=self.F_BODY_SM, text_color=COLOR_ABNORMAL
        )
        self.lbl_form_error.pack(anchor="w", pady=(0, 4))

        self.btn_session = ctk.CTkButton(
            body, text="START CANDLING SESSION", font=self.F_SUBHEAD,
            fg_color=FU_AGRI_GREEN, hover_color=FU_AGRI_GREEN_D,
            height=42, corner_radius=RADIUS_CHIP, command=self.toggle_session,
        )
        self.btn_session.pack(fill="x", pady=(4, 6))

        # Manual Trigger Button for Scanning
        self.btn_scan = ctk.CTkButton(
            body, text="⚡ CANDLE EGG NOW", font=self.F_SUBHEAD,
            fg_color="#2E7D32", hover_color="#1B5E20", state="disabled",
            height=36, corner_radius=RADIUS_CHIP, command=self.process_single_egg
        )
        self.btn_scan.pack(fill="x")

    def _build_result_card(self, parent):
        self._section_title(parent, "REAL-TIME RESULT")
        self.result_card = self._card(parent, accent=COLOR_IDLE)
        self.result_card.pack(fill="x", pady=(0, 20))
        body = ctk.CTkFrame(self.result_card, fg_color="transparent")
        body.pack(fill="x", padx=(20, 16), pady=16)

        top_row = ctk.CTkFrame(body, fg_color="transparent")
        top_row.pack(fill="x")
        self.lbl_class_badge = ctk.CTkLabel(
            top_row, text="SYSTEM READY", font=self.F_BADGE, text_color=TEXT_SECONDARY
        )
        self.lbl_class_badge.pack(side="left")

        self.lbl_conf_value = ctk.CTkLabel(
            top_row, text="—", font=self.F_HEADLINE, text_color=TEXT_MUTED
        )
        self.lbl_conf_value.pack(side="right", anchor="s")

        self.conf_bar = ctk.CTkProgressBar(
            body, height=6, corner_radius=3, progress_color=COLOR_IDLE, fg_color=BG_CARD_ALT
        )
        self.conf_bar.pack(fill="x", pady=(10, 6))
        self.conf_bar.set(0)

        self.lbl_details = ctk.CTkLabel(
            body, text="Confidence  —   ·   Latency  —", font=self.F_BODY_SM, text_color=TEXT_MUTED
        )
        self.lbl_details.pack(anchor="w")

        self.lbl_scan_debug = ctk.CTkLabel(
            body, text="", font=self.F_BODY_SM, text_color="#A2A2A2"
        )
        self.lbl_scan_debug.pack(anchor="w", pady=(8, 0))

    def _build_metrics_card(self, parent):
        self._section_title(parent, "SESSION METRICS")
        card = self._card(parent)
        card.pack(fill="x", pady=(0, 20))
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=(20, 16), pady=16)

        self.metric_rows = {}
        for key, label, color in [
            ("fertile", "Fertile", COLOR_FERTILE),
            ("infertile", "Infertile", COLOR_INFERTILE),
            ("abnormal", "Abnormal", COLOR_ABNORMAL),
        ]:
            row = ctk.CTkFrame(body, fg_color="transparent")
            row.pack(fill="x", pady=4)
            ctk.CTkFrame(row, fg_color=color, width=8, height=8, corner_radius=4).pack(
                side="left", padx=(0, 8)
            )
            ctk.CTkLabel(row, text=label, font=self.F_BODY, text_color=TEXT_SECONDARY).pack(side="left")
            val = ctk.CTkLabel(row, text="0", font=self.F_SUBHEAD, text_color=TEXT_PRIMARY)
            val.pack(side="right")
            self.metric_rows[key] = val

        ctk.CTkFrame(body, fg_color=BORDER_SUBTLE, height=1).pack(fill="x", pady=10)

        total_row = ctk.CTkFrame(body, fg_color="transparent")
        total_row.pack(fill="x")
        ctk.CTkLabel(total_row, text="Total processed", font=self.F_SUBHEAD, text_color=TEXT_PRIMARY).pack(side="left")
        self.lbl_total_cnt = ctk.CTkLabel(total_row, text="0", font=self.F_SUBHEAD, text_color=TEXT_PRIMARY)
        self.lbl_total_cnt.pack(side="right")

    def _build_log_card(self, parent):
        self._section_title(parent, "RECENT SCANS")
        card = self._card(parent)
        card.pack(fill="both", expand=True, pady=(0, 4))
        self.log_frame = ctk.CTkFrame(card, fg_color="transparent")
        self.log_frame.pack(fill="both", expand=True, padx=(20, 16), pady=16)

        self.lbl_log_empty = ctk.CTkLabel(
            self.log_frame, text="No scans yet this session.", font=self.F_BODY_SM, text_color=TEXT_MUTED
        )
        self.lbl_log_empty.pack(anchor="w")

    # ------------------------------------------------------------------
    # CORE EXECUTION PIPELINE
    # ------------------------------------------------------------------
    def process_single_egg(self):
        """Executes YOLOv8 inference, logs to SQLite, saves frame image, and updates UI."""
        if not self.is_session_active or self.latest_raw_frame is None or self.model is None:
            debug_msg = []
            if not self.is_session_active:
                debug_msg.append("session not active")
            if self.latest_raw_frame is None:
                debug_msg.append("no camera frame yet")
            if self.model is None:
                debug_msg.append("model unavailable")
            self.lbl_scan_debug.configure(text="Scan skipped: " + ", ".join(debug_msg) + ".")
            return

        frame = self.latest_raw_frame.copy()

        # 1. Model Inference
        t0 = time.time()
        results = self.model(frame, verbose=False)[0]
        latency_ms = int((time.time() - t0) * 1000)

        annotated_frame = frame.copy()
        top_class = "INFERTILE"
        top_conf = 0.0
        if len(results.boxes) > 0:
            for box in results.boxes:
                c_name = self.model.names[int(box.cls[0])].upper()
                conf = float(box.conf[0])
                if conf > top_conf:
                    top_conf = conf
                    top_class = c_name

                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                color = (57, 255, 20) if c_name == "FERTILE" else (0, 112, 255)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                label = f"{c_name} {conf:.2f}"
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        self.latest_annotated_frame = annotated_frame

        detection_count = len(results.boxes)
        if detection_count == 0:
            self.lbl_scan_debug.configure(text="Scan complete: no detections found, defaulting to INFERTILE.")
        else:
            self.lbl_scan_debug.configure(
                text=f"Scan complete: {detection_count} detection(s), selected {top_class} ({top_conf:.2f})."
            )

        # 2. Routing Logic & Serial Output
        if top_class == "FERTILE":
            routing_action = "ACCEPT"
            if self.serial_conn and self.serial_ok:
                self.serial_conn.write(b'ROUTE_ACCEPT\n')
        else:
            routing_action = "REJECT"
            if self.serial_conn and self.serial_ok:
                self.serial_conn.write(b'ROUTE_REJECT\n')

        # 3. Save Scan Image and Log Record in Local SQLite
        scan_uuid = str(uuid.uuid4())
        image_path = os.path.join(IMAGE_STORAGE_DIR, f"{scan_uuid}.jpg")
        cv2.imwrite(image_path, frame)

        self.db.insert_scan(
            scan_id=scan_uuid,
            session_id=self.current_session_uuid,
            breed_code=self.combo_breed.get(),
            image_path=image_path,
            final_class=top_class,
            confidence=top_conf,
            inference_ms=latency_ms,
            routing_action=routing_action
        )

        # 4. Refresh Dashboard UI
        self.update_scan_ui_results(top_class, top_conf, latency_ms)

    def _normalize_class_name(self, class_name):
        name = class_name.strip().upper()
        if name == "FER":
            return "FERTILE"
        if name == "INF":
            return "INFERTILE"
        return name

    def _run_realtime_detection(self, frame):
        annotated_frame = frame.copy()
        t0 = time.time()
        results = self.model(frame, verbose=False)[0]
        latency_ms = int((time.time() - t0) * 1000)

        top_class = "INFERTILE"
        top_conf = 0.0
        if len(results.boxes) > 0:
            for box in results.boxes:
                c_name = self._normalize_class_name(self.model.names[int(box.cls[0])])
                conf = float(box.conf[0])
                if conf > top_conf:
                    top_conf = conf
                    top_class = c_name

                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                color = (57, 255, 20) if c_name == "FERTILE" else (0, 112, 255)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                label = f"{c_name} {conf:.2f}"
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        self._update_realtime_results(top_class, top_conf, latency_ms)
        return annotated_frame

    def _update_realtime_results(self, class_name, confidence, latency_ms):
        color_map = {
            "FERTILE": COLOR_FERTILE,
            "INFERTILE": COLOR_INFERTILE,
            "ABNORMAL": COLOR_ABNORMAL,
        }
        badge_color = color_map.get(class_name, TEXT_SECONDARY)

        self.lbl_class_badge.configure(text=class_name, text_color=badge_color)
        self.lbl_conf_value.configure(text=f"{confidence*100:.1f}%", text_color=badge_color)
        self.conf_bar.configure(progress_color=badge_color)
        self.conf_bar.set(max(0.0, min(1.0, confidence)))
        self.lbl_details.configure(
            text=f"Confidence  {confidence*100:.1f}%   ·   Latency  {latency_ms} ms"
        )
        self._set_result_accent(badge_color)

    def toggle_session(self):
        if not self.is_session_active:
            batch_code = self.entry_batch.get().strip()
            if not batch_code:
                self.lbl_form_error.configure(text="Enter a batch code before starting.")
                return
            if self.cap is None:
                self.lbl_form_error.configure(text="Cannot start: no camera detected.")
                return
            if self.model is None:
                self.lbl_form_error.configure(text="Cannot start: inference model failed to load.")
                return
            self.lbl_form_error.configure(text="")

            self.is_session_active = True
            self.current_session_uuid = str(uuid.uuid4())
            self.current_batch_code = batch_code

            # Record session start in DB
            self.db.create_session(
                session_id=self.current_session_uuid,
                batch_code=self.current_batch_code,
                breed_code=self.combo_breed.get(),
                stage=self.combo_stage.get()
            )

            self.btn_session.configure(
                text="END SESSION", fg_color=COLOR_ABNORMAL, hover_color="#8E2A20"
            )
            self.btn_scan.configure(state="normal")
            self.entry_batch.configure(state="disabled")
            self.combo_breed.configure(state="disabled")
            self.combo_stage.configure(state="disabled")

            self.count_fertile = self.count_infertile = self.count_abnormal = 0
            self.log_rows = []
            self._refresh_log()
            self._update_counter_labels()

            self.lbl_session_pill.configure(
                text=f"●  SESSION ACTIVE — {batch_code}", text_color=FU_AGRI_GREEN
            )
        else:
            # Finalize active session in DB
            self.db.end_session(self.current_session_uuid)

            self.is_session_active = False
            self.btn_session.configure(
                text="START CANDLING SESSION", fg_color=FU_AGRI_GREEN, hover_color=FU_AGRI_GREEN_D
            )
            self.btn_scan.configure(state="disabled")
            self.entry_batch.configure(state="normal")
            self.combo_breed.configure(state="normal")
            self.combo_stage.configure(state="normal")

            self.lbl_class_badge.configure(text="SESSION ENDED", text_color=TEXT_SECONDARY)
            self._set_result_accent(COLOR_IDLE)
            self.lbl_session_pill.configure(text="●  NO ACTIVE SESSION", text_color=TEXT_MUTED)

    def update_video_feed(self):
        if self._is_closing:
            return

        if self.cap is None:
            self.cam_label.configure(
                image=None, text="Camera unavailable — check connection and restart the app."
            )
            self.lbl_feed_meta.configure(text="no camera")
            self._video_feed_job = self.after(500, self.update_video_feed)
            return

        try:
            ret, frame = self.cap.read()
        except Exception:
            ret, frame = False, None

        if ret and frame is not None:
            try:
                self.latest_raw_frame = frame.copy()
                display_frame = frame
                if self.is_session_active and self.model is not None and time.time() - self._last_realtime_inference >= self.realtime_inference_interval:
                    display_frame = self._run_realtime_detection(frame)
                    self._last_realtime_inference = time.time()
                elif self.latest_annotated_frame is not None:
                    display_frame = self.latest_annotated_frame
                    self.latest_annotated_frame = None

                frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(860, 600))
                self.cam_label.configure(image=ctk_img, text="")
                self.cam_label.image = ctk_img
                h, w = frame.shape[:2]
                self.lbl_feed_meta.configure(text=f"{w}×{h}  ·  live")
            except Exception:
                self.lbl_feed_meta.configure(text="frame error")
        else:
            self.lbl_feed_meta.configure(text="no signal")

        self._video_feed_job = self.after(30, self.update_video_feed)

    def _background_sync_worker(self):
        """Monitors unsynced scans and updates sync count on the status strip."""
        while not self._is_closing:
            try:
                pending_cnt = self.db.get_pending_count()

                # Process unpushed records if online
                if pending_cnt > 0:
                    pending_scans = self.db.get_pending_scans(limit=5)
                    for scan in pending_scans:
                        scan_id = scan[0]
                        time.sleep(0.1)  # Simulate network request latency
                        self.db.mark_scan_synced(scan_id)

                updated_cnt = self.db.get_pending_count()
                sync_color = FU_AGRI_GREEN if updated_cnt == 0 else COLOR_INFERTILE
                self.lbl_sync_pill.configure(
                    text=f"●  SYNC: {updated_cnt} PENDING", text_color=sync_color
                )
            except Exception:
                pass

            time.sleep(4)

    # ------------------------------------------------------------------
    # SHUTDOWN & CLEANUP
    # ------------------------------------------------------------------
    def on_close_request(self):
        if self.is_session_active:
            proceed = messagebox.askyesno(
                title="End active session and quit?",
                message=(
                    f"A candling session for batch \"{self.current_batch_code}\" is still active.\n\n"
                    "Closing now will end the session. Scans recorded so far "
                    f"(Fertile: {self.count_fertile}, Infertile: {self.count_infertile}, "
                    f"Abnormal: {self.count_abnormal}) are stored safely in SQLite.\n\n"
                    "Quit anyway?"
                ),
                icon="warning",
                default="no",
            )
        else:
            proceed = messagebox.askyesno(
                title="Quit application?",
                message="Close the Duck Egg Fertility Classifier?",
                default="no",
            )

        if proceed:
            self._shutdown()

    def _shutdown(self):
        self._is_closing = True

        for job in (self._video_feed_job, self._clock_job):
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
            except Exception:
                pass

        self.destroy()

    def _set_result_accent(self, color):
        for child in self.result_card.winfo_children():
            if isinstance(child, ctk.CTkFrame) and str(child.cget("width")) == "4":
                child.configure(fg_color=color)

    def update_scan_ui_results(self, class_name, confidence, latency_ms):
        color_map = {
            "FERTILE": COLOR_FERTILE,
            "INFERTILE": COLOR_INFERTILE,
            "ABNORMAL": COLOR_ABNORMAL,
        }
        badge_color = color_map.get(class_name, TEXT_SECONDARY)

        self.lbl_class_badge.configure(text=class_name, text_color=badge_color)
        self.lbl_conf_value.configure(text=f"{confidence*100:.1f}%", text_color=badge_color)
        self.conf_bar.configure(progress_color=badge_color)
        self.conf_bar.set(max(0.0, min(1.0, confidence)))
        self.lbl_details.configure(
            text=f"Confidence  {confidence*100:.1f}%   ·   Latency  {latency_ms} ms"
        )
        self._set_result_accent(badge_color)

        if class_name == "FERTILE":
            self.count_fertile += 1
        elif class_name == "INFERTILE":
            self.count_infertile += 1
        elif class_name == "ABNORMAL":
            self.count_abnormal += 1

        self.log_rows.insert(0, (datetime.now().strftime("%H:%M:%S"), class_name, confidence, badge_color))
        self.log_rows = self.log_rows[:8]
        self._refresh_log()
        self._update_counter_labels()

    def _refresh_log(self):
        for child in self.log_frame.winfo_children():
            child.destroy()
        if not self.log_rows:
            ctk.CTkLabel(
                self.log_frame, text="No scans yet this session.",
                font=self.F_BODY_SM, text_color=TEXT_MUTED,
            ).pack(anchor="w")
            return
        for ts, cls, conf, color in self.log_rows:
            row = ctk.CTkFrame(self.log_frame, fg_color="transparent")
            row.pack(fill="x", pady=3)
            ctk.CTkFrame(row, fg_color=color, width=6, height=6, corner_radius=3).pack(
                side="left", padx=(0, 8)
            )
            ctk.CTkLabel(row, text=ts, font=self.F_MONO, text_color=TEXT_MUTED, width=64, anchor="w").pack(side="left")
            ctk.CTkLabel(row, text=cls.title(), font=self.F_BODY_SM, text_color=TEXT_SECONDARY, anchor="w").pack(
                side="left", padx=(4, 0)
            )
            ctk.CTkLabel(row, text=f"{conf*100:.0f}%", font=self.F_BODY_SM, text_color=TEXT_MUTED).pack(side="right")

    def _update_counter_labels(self):
        self.metric_rows["fertile"].configure(text=str(self.count_fertile))
        self.metric_rows["infertile"].configure(text=str(self.count_infertile))
        self.metric_rows["abnormal"].configure(text=str(self.count_abnormal))
        total = self.count_fertile + self.count_infertile + self.count_abnormal
        self.lbl_total_cnt.configure(text=str(total))


if __name__ == "__main__":
    app = FUHatcheryEdgeApp()
    app.mainloop()