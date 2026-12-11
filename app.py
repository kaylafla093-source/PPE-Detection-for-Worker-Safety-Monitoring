import streamlit as st
import streamlit.components.v1 as components
import cv2
import tempfile
import os
import subprocess
import imageio_ffmpeg
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="AI-Based PPE Detection System",
    page_icon="👷🏻‍♂️",
    layout="wide"
)

st.title("👷🏻‍♂️ AI-Based PPE Detection System")
st.markdown(
    """
    <style>
    .hse-subtitle {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-top: -8px;
        margin-bottom: 22px;
        font-family: "Trebuchet MS", "Segoe UI", sans-serif;
        font-size: 19px;
        font-weight: 600;
        letter-spacing: 0.35px;
        color: #475569;
    }
    .hse-subtitle .accent {
        width: 4px;
        height: 25px;
        border-radius: 8px;
        background: linear-gradient(180deg, #16a34a, #0f766e);
        display: inline-block;
        flex-shrink: 0;
    }
    .hse-subtitle .separator {
        color: #16a34a;
        font-weight: 700;
        padding: 0 2px;
    }
    </style>
    <div class="hse-subtitle">
        <span class="accent"></span>
        <span>HSE Monitoring Dashboard</span>
        <span class="separator">|</span>
        <span>Construction Site</span>
    </div>
    """,
    unsafe_allow_html=True
)

GREEN = (0, 180, 0)
RED = (0, 0, 255)

PPE_CLASSES = {"helmet", "vest"}
MISSING_CLASSES = {"no_helmet", "no_vest"}

PERSON_CONFIDENCE = 0.30
PPE_CONFIDENCE = 0.18
IMAGE_SIZE = 640

BASE_DIR = Path(__file__).resolve().parent
TRACKER_PATH = BASE_DIR / "custom_botsort.yaml"
TRACKER_CONFIG = """tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.10
new_track_thresh: 0.25
track_buffer: 120
match_thresh: 0.85
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: True
model: auto
"""

try:
    TRACKER_PATH.write_text(TRACKER_CONFIG, encoding="utf-8")
except Exception as e:
    st.error(f"Tidak dapat membuat konfigurasi tracker: {e}")
    st.stop()


# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_models():
    return YOLO(str(BASE_DIR / "best.pt")), YOLO(str(BASE_DIR / "best.pt"))


try:
    person_model, ppe_model = load_models()
except Exception as e:
    st.error(f"Gagal memuat model best.pt: {e}")
    st.stop()


def normalize_class_name(name):
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


if isinstance(person_model.names, dict):
    class_names = {
        int(class_id): normalize_class_name(class_name)
        for class_id, class_name in person_model.names.items()
    }
else:
    class_names = {
        class_id: normalize_class_name(class_name)
        for class_id, class_name in enumerate(person_model.names)
    }

person_class_ids = [
    class_id for class_id, name in class_names.items()
    if name == "person"
]

if not person_class_ids:
    st.error(
        "Kelas 'person' tidak ditemukan pada model. "
        f"Kelas model: {list(class_names.values())}"
    )
    st.stop()

PERSON_CLASS_ID = person_class_ids[0]


# ==========================================
# FUNGSI DETEKSI
# ==========================================

def draw_rectangle(frame, box, color, thickness=3):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)


def draw_labeled_box(frame, box, color, label, thickness=2):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame, label, (x1, max(y1 - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
    )


def is_associated_with_person(object_box, person_box):
    x1, y1, x2, y2 = object_box
    px1, py1, px2, py2 = person_box

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    center_inside = px1 <= center_x <= px2 and py1 <= center_y <= py2

    ix1 = max(x1, px1)
    iy1 = max(y1, py1)
    ix2 = min(x2, px2)
    iy2 = min(y2, py2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    object_area = max(1, (x2 - x1) * (y2 - y1))
    return center_inside or intersection / object_area >= 0.5


def get_frame_status(detections, positive_class, missing_class):
    positive_conf = max(
        (d["confidence"] for d in detections if d["class"] == positive_class),
        default=0
    )
    missing_conf = max(
        (d["confidence"] for d in detections if d["class"] == missing_class),
        default=0
    )
    return "YES" if positive_conf > 0 and positive_conf >= missing_conf else "NO"


def get_final_status(yes_count, no_count):
    return "YES" if yes_count > 0 and yes_count > no_count else "NO"


def process_frame(frame, workers):
    """Deteksi satu frame. Tracker dipertahankan antar-frame."""
    person_results = person_model.track(
        frame,
        persist=True,
        tracker=str(TRACKER_PATH),
        classes=[PERSON_CLASS_ID],
        imgsz=IMAGE_SIZE,
        conf=PERSON_CONFIDENCE,
        iou=0.5,
        verbose=False
    )

    ppe_results = ppe_model.predict(
        frame,
        imgsz=IMAGE_SIZE,
        conf=PPE_CONFIDENCE,
        iou=0.5,
        verbose=False
    )

    ppe_detections = []
    ppe_boxes = ppe_results[0].boxes

    for i in range(len(ppe_boxes)):
        class_id = int(ppe_boxes.cls[i].item())
        class_name = class_names.get(class_id, "")
        if class_name not in PPE_CLASSES | MISSING_CLASSES:
            continue

        ppe_detections.append({
            "class": class_name,
            "box": ppe_boxes.xyxy[i].cpu().tolist(),
            "confidence": float(ppe_boxes.conf[i].item())
        })

    annotated_frame = frame.copy()
    person_boxes = person_results[0].boxes
    track_ids = None

    if person_boxes.id is not None:
        track_ids = person_boxes.id.int().cpu().tolist()

    if track_ids is not None:
        for i, worker_id in enumerate(track_ids):
            person_box = person_boxes.xyxy[i].cpu().tolist()
            associated = [
                d for d in ppe_detections
                if is_associated_with_person(d["box"], person_box)
            ]

            helmet_status = get_frame_status(associated, "helmet", "no_helmet")
            vest_status = get_frame_status(associated, "vest", "no_vest")
            compliant = helmet_status == "YES" and vest_status == "YES"

            if worker_id not in workers:
                workers[worker_id] = {
                    "worker_number": len(workers) + 1,
                    "helmet_yes": 0,
                    "helmet_no": 0,
                    "vest_yes": 0,
                    "vest_no": 0
                }

            worker = workers[worker_id]
            worker["helmet_yes" if helmet_status == "YES" else "helmet_no"] += 1
            worker["vest_yes" if vest_status == "YES" else "vest_no"] += 1

            draw_rectangle(annotated_frame, person_box, GREEN if compliant else RED, 3)

            if not compliant:
                for detection in associated:
                    name = detection["class"]
                    if name == "helmet":
                        label, color = "HELMET", GREEN
                    elif name == "vest":
                        label, color = "VEST", GREEN
                    elif name == "no_helmet":
                        label, color = "NO HELMET", RED
                    else:
                        label, color = "NO VEST", RED

                    draw_labeled_box(
                        annotated_frame, detection["box"], color, label, 2
                    )

    return annotated_frame


# ==========================================
# KARTU DETAIL PEKERJA
# ==========================================

def show_worker_cards(workers):
    st.subheader("👷🏻‍♂️ Detail Pekerja")

    if not workers:
        st.info("Belum ada pekerja yang berhasil dilacak.")
        return

    cards_html = """
    <style>
    .worker-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
        gap: 12px;
        font-family: Arial, sans-serif;
    }
    .worker-card {
        border: 1px solid #d1d5db;
        border-radius: 12px;
        padding: 15px;
        background: #ffffff;
        color: #111827;
    }
    .worker-title {
        font-size: 16px;
        font-weight: bold;
        margin-bottom: 14px;
    }
    .ppe-row { margin-top: 12px; font-size: 14px; }
    .yes, .no {
        display: inline-block;
        padding: 7px 12px;
        border-radius: 7px;
        font-weight: bold;
    }
    .yes { background: #DCFCE7; color: #166534; }
    .no { background: #FEE2E2; color: #991B1B; }
    </style>
    <div class="worker-grid">
    """

    # Urutkan berdasarkan nomor Worker yang diberikan saat pertama kali terdeteksi.
    ordered_workers = sorted(
        workers.values(),
        key=lambda data: data["worker_number"]
    )

    for data in ordered_workers:
        helmet = get_final_status(data["helmet_yes"], data["helmet_no"])
        vest = get_final_status(data["vest_yes"], data["vest_no"])

        helmet_text = "HELMET" if helmet == "YES" else "NO HELMET"
        vest_text = "VEST" if vest == "YES" else "NO VEST"
        helmet_class = "yes" if helmet == "YES" else "no"
        vest_class = "yes" if vest == "YES" else "no"

        cards_html += f"""
        <div class="worker-card">
            <div class="worker-title">Worker {data["worker_number"]}</div>
            <div class="ppe-row"><span class="{helmet_class}">{helmet_text}</span></div>
            <div class="ppe-row"><span class="{vest_class}">{vest_text}</span></div>
        </div>
        """

    cards_html += "</div>"
    components.html(
        cards_html,
        height=max(145, ((len(workers) + 1) // 2) * 125 + 20),
        scrolling=False
    )


# ==========================================
# INPUT VIDEO
# ==========================================

st.divider()
st.subheader("📹 Sumber Video")

source_type = st.radio(
    "Pilih sumber input:",
    ["CCTV / IP Camera", "Webcam / Camera", "Upload Video"],
    horizontal=True,
    key="source_type"
)

# Session state untuk kamera real-time
if "camera_active" not in st.session_state:
    st.session_state.camera_active = False
if "camera_workers" not in st.session_state:
    st.session_state.camera_workers = {}
if "camera_frame_count" not in st.session_state:
    st.session_state.camera_frame_count = 0
if "camera_capture" not in st.session_state:
    st.session_state.camera_capture = None
if "camera_source_key" not in st.session_state:
    st.session_state.camera_source_key = None


def close_camera():
    cap = st.session_state.get("camera_capture")
    if cap is not None:
        cap.release()
    st.session_state.camera_capture = None
    st.session_state.camera_active = False


if source_type != "Upload Video":
    if st.session_state.camera_active and st.session_state.camera_source_key != source_type:
        close_camera()
        st.session_state.camera_workers = {}
        st.session_state.camera_frame_count = 0

    if source_type == "CCTV / IP Camera":
        camera_url = st.text_input(
            "Alamat RTSP CCTV",
            placeholder="rtsp://username:password@192.168.1.100:554/stream1",
            help="Masukkan alamat RTSP dari CCTV. Pastikan komputer dapat mengakses jaringan CCTV."
        )
        camera_source = camera_url.strip()
    else:
        camera_index = st.number_input(
            "Nomor kamera",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            help="Biasanya kamera laptop menggunakan nomor 0."
        )
        camera_source = int(camera_index)

    start_col, stop_col = st.columns(2)

    with start_col:
        start_clicked = st.button(
            "▶ Mulai Monitoring",
            type="primary",
            disabled=st.session_state.camera_active,
            use_container_width=True
        )

    with stop_col:
        stop_clicked = st.button(
            "■ Hentikan Monitoring",
            disabled=not st.session_state.camera_active,
            use_container_width=True
        )

    if stop_clicked:
        close_camera()
        st.rerun()

    if start_clicked:
        if source_type == "CCTV / IP Camera" and not camera_source:
            st.warning("Masukkan alamat RTSP CCTV terlebih dahulu.")
        else:
            close_camera()
            cap = cv2.VideoCapture(camera_source)
            if not cap.isOpened():
                cap.release()
                st.error(
                    "Kamera tidak dapat dibuka. Periksa alamat RTSP, "
                    "koneksi jaringan, izin kamera Windows, atau nomor webcam."
                )
            else:
                st.session_state.camera_capture = cap
                st.session_state.camera_active = True
                st.session_state.camera_source_key = source_type
                st.session_state.camera_workers = {}
                st.session_state.camera_frame_count = 0
                st.rerun()

    if st.session_state.camera_active:
        st.markdown("**Status: Monitoring aktif**")
        live_image = st.empty()
        live_status = st.empty()
        live_details = st.empty()

        # Satu frame diproses pada setiap rerun fragment.
        # Tombol stop tetap responsif karena fragment dijalankan berkala.
        @st.fragment(run_every=0.08)
        def live_monitor():
            if not st.session_state.camera_active:
                st.info("Monitoring dihentikan.")
                return

            cap = st.session_state.camera_capture
            if cap is None or not cap.isOpened():
                st.error("Koneksi kamera terputus.")
                close_camera()
                return

            ret, frame = cap.read()
            if not ret:
                live_status.warning(
                    "Frame tidak diterima dari kamera. Periksa koneksi CCTV."
                )
                return

            scale = min(960 / frame.shape[1], 1)
            if scale < 1:
                frame = cv2.resize(
                    frame,
                    (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
                )

            try:
                annotated = process_frame(
                    frame, st.session_state.camera_workers
                )
                st.session_state.camera_frame_count += 1
                live_image.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True
                )
                live_status.caption(
                    f"Monitoring berjalan · Frame diproses: "
                    f"{st.session_state.camera_frame_count} · "
                    f"Pekerja terdeteksi: {len(st.session_state.camera_workers)}"
                )
                with live_details.container():
                    show_worker_cards(st.session_state.camera_workers)
            except Exception as e:
                live_status.error(f"Kesalahan saat memproses frame: {e}")
                close_camera()

        live_monitor()
    else:
        st.info(
            "Pilih CCTV atau webcam, lalu tekan **Mulai Monitoring** "
            "untuk melihat deteksi secara langsung."
        )

else:
    uploaded_video = st.file_uploader(
        "Upload video aktivitas pekerja",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:
        st.video(uploaded_video)

        if st.button("▶ Mulai Deteksi Video", type="primary"):
            input_path = None
            output_path = None
            converted_path = None
            cap = None
            writer = None

            try:
                suffix = os.path.splitext(uploaded_video.name)[1]
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=suffix
                ) as temp_video:
                    temp_video.write(uploaded_video.getvalue())
                    input_path = temp_video.name

                cap = cv2.VideoCapture(input_path)
                if not cap.isOpened():
                    st.error("Video tidak dapat dibaca.")
                    st.stop()

                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                if fps <= 0:
                    fps = 25
                if width <= 0 or height <= 0:
                    st.error("Ukuran video tidak valid.")
                    st.stop()

                scale = min(960 / width, 1)
                new_width = int(width * scale)
                new_height = int(height * scale)
                new_width -= new_width % 2
                new_height -= new_height % 2

                temp_output = tempfile.NamedTemporaryFile(
                    delete=False, suffix=".mp4"
                )
                output_path = temp_output.name
                temp_output.close()

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (new_width, new_height)
                )
                if not writer.isOpened():
                    st.error("Gagal membuat video hasil.")
                    st.stop()

                workers = {}
                progress = st.progress(0)
                status_text = st.empty()
                frame_number = 0

                # Reset tracker untuk video baru.
                person_model.predictor = None

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.resize(frame, (new_width, new_height))
                    annotated = process_frame(frame, workers)
                    writer.write(annotated)
                    frame_number += 1

                    if total_frames > 0:
                        progress.progress(min(frame_number / total_frames, 1.0))
                    status_text.text(
                        f"Memproses frame {frame_number}/{total_frames}"
                    )

                cap.release()
                cap = None
                writer.release()
                writer = None

                progress.progress(1.0)
                status_text.text("Analisis selesai!")

                converted_path = output_path.replace(".mp4", "_h264.mp4")
                ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

                subprocess.run(
                    [
                        ffmpeg_path, "-y", "-i", output_path,
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-an", converted_path
                    ],
                    check=True,
                    capture_output=True
                )

                st.success("Deteksi video selesai!")
                video_col, detail_col = st.columns([2, 1])

                with video_col:
                    st.subheader("🎥 Hasil Deteksi")
                    with open(converted_path, "rb") as video_file:
                        st.video(video_file.read())

                with detail_col:
                    show_worker_cards(workers)

            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

            finally:
                if cap is not None:
                    cap.release()
                if writer is not None:
                    writer.release()
                if input_path and os.path.exists(input_path):
                    os.remove(input_path)
