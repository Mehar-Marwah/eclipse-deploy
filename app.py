"""ECLIPSE: browser-webcam rPPG heart-rate estimation demo."""

from collections import deque
from pathlib import Path
from threading import Lock
import time

import av
import numpy as np
import streamlit as st
from scipy.signal import butter, sosfiltfilt
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer


APP_DIR = Path(__file__).resolve().parent
LANDMARKER_PATH = APP_DIR / "face_landmarker.task"
WINDOW_SECONDS = 15
MIN_SAMPLES_SECONDS = 12
MAX_BUFFER_SECONDS = 90
SAMPLE_RATE = 30.0


def _landmarker_options():
    """Create MediaPipe options lazily, so page startup gives a useful error."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    return vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.55,
        min_face_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )


class ECLIPSEVideoProcessor(VideoProcessorBase):
    """Track one face and retain cheek/central-face RGB means per frame."""

    def __init__(self):
        from mediapipe.tasks.python import vision

        self.landmarker = vision.FaceLandmarker.create_from_options(_landmarker_options())
        self.lock = Lock()
        self.samples = deque(maxlen=int(MAX_BUFFER_SECONDS * SAMPLE_RATE * 2))
        self.last_timestamp_ms = 0
        self.face_seen = False

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        rgb = frame.to_ndarray(format="rgb24")
        height, width = rgb.shape[:2]

        from mediapipe import Image, ImageFormat

        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        timestamp_ms = max(int(time.monotonic() * 1000), self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            xs = np.array([point.x for point in landmarks])
            ys = np.array([point.y for point in landmarks])
            x0 = int(np.clip(xs.min() * width, 0, width - 1))
            x1 = int(np.clip(xs.max() * width, x0 + 1, width))
            y0 = int(np.clip(ys.min() * height, 0, height - 1))
            y1 = int(np.clip(ys.max() * height, y0 + 1, height))

            face_w, face_h = x1 - x0, y1 - y0
            # A broad central-face patch avoids most hair/background pixels.
            rx0 = int(x0 + 0.20 * face_w)
            rx1 = int(x0 + 0.80 * face_w)
            ry0 = int(y0 + 0.38 * face_h)
            ry1 = int(y0 + 0.72 * face_h)
            roi = rgb[ry0:ry1, rx0:rx1]

            if roi.size:
                mean_rgb = roi.reshape(-1, 3).mean(axis=0)
                with self.lock:
                    self.samples.append((time.monotonic(), mean_rgb.astype(float)))
                    self.face_seen = True

                # Draw an unobtrusive gold box around the sampled region.
                rgb[ry0:min(ry0 + 2, height), rx0:rx1] = (214, 168, 59)
                rgb[max(ry1 - 2, 0):ry1, rx0:rx1] = (214, 168, 59)
                rgb[ry0:ry1, rx0:min(rx0 + 2, width)] = (214, 168, 59)
                rgb[ry0:ry1, max(rx1 - 2, 0):rx1] = (214, 168, 59)
        else:
            with self.lock:
                self.face_seen = False

        return av.VideoFrame.from_ndarray(rgb, format="rgb24")

    def snapshot(self):
        with self.lock:
            copied = [(stamp, values.copy()) for stamp, values in self.samples]
            face_seen = self.face_seen
        return copied, face_seen

    def on_ended(self):
        try:
            self.landmarker.close()
        except Exception:
            pass


def _uniform_rgb(samples, duration):
    """Interpolate camera samples onto a regular time grid."""
    now = samples[-1][0]
    start = now - duration
    chosen = [(t, rgb) for t, rgb in samples if t >= start]
    if len(chosen) < 2:
        raise ValueError("Not enough camera frames yet. Keep the camera on longer.")

    times = np.array([row[0] for row in chosen], dtype=float)
    values = np.stack([row[1] for row in chosen]).astype(float)
    if times[-1] - times[0] < duration * 0.9:
        raise ValueError(
            f"Please capture close to the full {duration}-second window before calculating."
        )
    grid = np.arange(times[0], times[-1], 1.0 / SAMPLE_RATE)
    if len(grid) < int(MIN_SAMPLES_SECONDS * SAMPLE_RATE):
        raise ValueError("Keep the camera running for at least 12 seconds first.")

    return np.column_stack(
        [np.interp(grid, times, values[:, channel]) for channel in range(3)]
    )


def _pos_signal(rgb):
    normalized = rgb / np.maximum(np.mean(rgb, axis=0), 1e-6) - 1.0
    r, g, b = normalized.T
    s1 = g - b
    s2 = -2.0 * r + g + b
    scale = np.std(s1) / max(np.std(s2), 1e-8)
    return s1 + scale * s2


def _chrom_signal(rgb):
    normalized = rgb / np.maximum(np.mean(rgb, axis=0), 1e-6) - 1.0
    r, g, b = normalized.T
    x = 3.0 * r - 2.0 * g
    y = 1.5 * r + g - 1.5 * b
    scale = np.std(x) / max(np.std(y), 1e-8)
    return x - scale * y


def _estimate_bpm(signal):
    if len(signal) < int(MIN_SAMPLES_SECONDS * SAMPLE_RATE):
        return None, 0.0

    centered = signal - np.mean(signal)
    try:
        sos = butter(
            3,
            [0.7, 3.0],
            btype="bandpass",
            fs=SAMPLE_RATE,
            output="sos",
        )
        filtered = sosfiltfilt(sos, centered)
    except ValueError:
        return None, 0.0

    windowed = filtered * np.hanning(len(filtered))
    spectrum = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(len(windowed), d=1.0 / SAMPLE_RATE)
    valid = (frequencies >= 0.7) & (frequencies <= 3.0)
    if not np.any(valid):
        return None, 0.0

    valid_indexes = np.flatnonzero(valid)
    peak_index = valid_indexes[int(np.argmax(spectrum[valid]))]
    peak_hz = frequencies[peak_index]
    peak_power = spectrum[peak_index]
    mean_power = np.mean(spectrum[valid]) + 1e-9
    quality = float(np.clip(peak_power / (peak_power + 5.0 * mean_power), 0, 1))
    return float(peak_hz * 60.0), quality


def estimate_hybrid(samples, duration):
    rgb = _uniform_rgb(samples, duration)
    pos_bpm, pos_quality = _estimate_bpm(_pos_signal(rgb))
    chrom_bpm, chrom_quality = _estimate_bpm(_chrom_signal(rgb))

    if pos_bpm is None or chrom_bpm is None:
        raise ValueError("The pulse signal was too weak. Improve lighting and try again.")

    difference = abs(pos_bpm - chrom_bpm)
    if difference > 22:
        raise ValueError(
            "POS and CHROM did not agree closely enough for a stable estimate. "
            "Hold still, face the camera, and try again in steady light."
        )

    bpm = (pos_bpm * pos_quality + chrom_bpm * chrom_quality) / max(
        pos_quality + chrom_quality, 1e-6
    )
    quality = 0.5 * (pos_quality + chrom_quality)
    return round(bpm, 1), round(quality * 100), round(pos_bpm, 1), round(chrom_bpm, 1)


st.set_page_config(
    page_title="ECLIPSE · Camera Pulse Study",
    page_icon="🌙",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg,#edf7ff 0%,#f8fbff 60%,#fffdf7 100%); }
    .hero { background: linear-gradient(115deg,#d9efff,#ffffff 75%); border:1px solid #c7e3f3;
        border-radius:24px; padding:32px 38px; margin:10px 0 22px;
        box-shadow:0 12px 32px rgba(31,83,116,.10); }
    .eyebrow { color:#a77a17; font-size:.82rem; font-weight:800; letter-spacing:.13em; }
    .hero h1 { color:#173b59; font-size:2.6rem; margin:8px 0; }
    .hero p { color:#49677d; font-size:1.08rem; margin:0; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid #d9eaf4;
        border-left:6px solid #d6a83b; border-radius:16px; padding:18px; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🌙 ECLIPSE")
    st.caption("Camera-based pulse signal study")
    st.divider()
    st.markdown("### Before recording")
    st.markdown(
        "- Face the camera directly.\n"
        "- Use steady, even lighting.\n"
        "- Sit still and keep your face in the frame.\n"
        "- Keep the camera running for 15–45 seconds."
    )
    st.divider()
    st.caption(
        "Research prototype only. Webcam pulse estimates can be affected by "
        "lighting, motion, camera quality, and skin tone. Not for diagnosis or "
        "treatment decisions."
    )

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">REMOTE PHOTOPLETHYSMOGRAPHY · POS + CHROM</div>
      <h1>ECLIPSE</h1>
      <p>Explore pulse-related colour changes from a live webcam stream.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "ECLIPSE is an experimental educational demo. Its estimated pulse rate is "
    "not a medical measurement and must not be used for health decisions."
)

if not LANDMARKER_PATH.is_file():
    st.error("The face tracker file is missing. Add `face_landmarker.task` beside `app.py`.")
    st.stop()

duration = st.select_slider(
    "Measurement window",
    options=[15, 20, 30, 45],
    value=45,
    format_func=lambda seconds: f"{seconds} seconds",
)

st.markdown("### Live camera")
st.caption("Press START and allow camera access. The gold rectangle marks the sampled face area.")

webrtc_context = webrtc_streamer(
    key="eclipse-camera",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=ECLIPSEVideoProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=False,
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
)

if webrtc_context.video_processor:
    samples, face_seen = webrtc_context.video_processor.snapshot()
    elapsed = 0.0 if len(samples) < 2 else samples[-1][0] - samples[0][0]

    status_col, time_col = st.columns(2)
    status_col.metric("Face tracking", "Face found" if face_seen else "Searching…")
    time_col.metric("Signal captured", f"{min(elapsed, duration):.0f} / {duration}s")

    if st.button("Calculate pulse estimate", type="primary"):
        try:
            bpm, quality, pos_bpm, chrom_bpm = estimate_hybrid(samples, duration)
            result_col, detail_col = st.columns([1, 1.25], gap="large")
            with result_col:
                st.metric("Hybrid pulse estimate", f"{bpm:.1f} BPM")
            with detail_col:
                st.metric("Signal agreement", f"{quality}%")
                st.caption(
                    f"POS estimate: {pos_bpm:.1f} BPM · "
                    f"CHROM estimate: {chrom_bpm:.1f} BPM"
                )
        except ValueError as error:
            st.info(str(error))
else:
    st.info("Start the webcam stream to begin collecting a pulse signal.")

st.divider()
st.caption(
    "ECLIPSE estimates a pulse-like rhythm from webcam colour changes. "
    "It is not a validated heart-rate monitor."
)
