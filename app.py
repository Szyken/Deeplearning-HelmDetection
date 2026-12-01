import cv2
import av
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import RTDETR
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

st.set_page_config(page_title="Deteksi Helm - RT-DETR", layout="centered")
st.title("Deteksi Penggunaan Helm (RT-DETR)")

@st.cache_resource
def load_model():
    return RTDETR("best.pt")

model = load_model()

# Warna BGR: 0 = Hijau (helmet), 1 = Merah (nohelmet)
WARNA_KELAS = {
    0: (0, 255, 0),
    1: (0, 0, 255)
}

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.45, 0.05)
st.sidebar.caption(
    "**Confidence Threshold** adalah batas minimal tingkat keyakinan model untuk menampilkan kotak deteksi. "
    "Nilai lebih rendah membuat deteksi lebih sensitif (mudah menangkap objek jauh/redup, namun rentan salah tebak), "
    "sedangkan nilai lebih tinggi membuat deteksi lebih ketat dan selektif."
)

mode = st.sidebar.radio("Pilih Mode Input", ["Live Webcam (Real-Time)", "Upload Gambar"])

def gambar_deteksi(img_bgr, conf):
    results = model.predict(img_bgr, imgsz=320, conf=conf, verbose=False)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = WARNA_KELAS.get(cls_id, (255, 255, 0))
            label = f"{model.names[cls_id]} {score:.2f}"
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_bgr, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img_bgr

if mode == "Live Webcam (Real-Time)":
    st.info("Klik START untuk menyalakan kamera lewat browser.")

    class VideoProcessor:
        def __init__(self):
            self.frame_count = 0
            self.last_boxes = []

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            self.frame_count += 1

            # Frame skipping tiap 2 frame agar ringan di browser/cloud
            if self.frame_count % 2 == 0:
                results = model.predict(img, imgsz=320, conf=conf_threshold, verbose=False)
                self.last_boxes = []
                for r in results:
                    for box in r.boxes:
                        self.last_boxes.append((
                            int(box.cls[0]),
                            float(box.conf[0]),
                            *map(int, box.xyxy[0])
                        ))

            for cls_id, score, x1, y1, x2, y2 in self.last_boxes:
                color = WARNA_KELAS.get(cls_id, (255, 255, 0))
                label = f"{model.names[cls_id]} {score:.2f}"
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            return av.VideoFrame.from_ndarray(img, format="bgr24")

    webrtc_streamer(
        key="helmet-rtdetr",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

else:
    uploaded_file = st.file_uploader("Unggah foto pengendara motor", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        hasil_bgr = gambar_deteksi(img_bgr, conf_threshold)
        hasil_rgb = cv2.cvtColor(hasil_bgr, cv2.COLOR_BGR2RGB)
        st.image(hasil_rgb, caption="Hasil Deteksi RT-DETR", use_container_width=True)
