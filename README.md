#<img width="1917" height="902" alt="Screenshot 2026-12-01 212553" src="https://github.com/user-attachments/assets/b299ca1e-3259-4a9d-8503-e7968ce987a6" />
 Motorcycle Helmet Detection (RT-DETR)

Aplikasi web *real-time* berbasis **Streamlit** untuk mendeteksi penggunaan helm pada pengendara sepeda motor menggunakan arsitektur **RT-DETR-L (Real-Time Detection Transformer)** melalui *framework* **Ultralytics**.

🔗 **Live Demo:** [Buka Aplikasi di Streamlit Cloud](https://deeplearning-helmdetection-rvhn849d2lmtwm6vraqkrv.streamlit.app)

---

## 📸 Tampilan Aplikasi (Preview)

<img width="1917" height="902" alt="Screenshot 2026-12-01 212553" src="https://github.com/user-attachments/assets/805ef791-1228-493c-ad01-e7cead7042df" />

---

## ✨ Fitur Utama
* **Live Webcam Detection (Real-Time):** Deteksi langsung melalui kamera *browser* menggunakan `streamlit-webrtc` dengan optimasi *frame skipping* agar berjalan lancar.
* **Upload Image Detection:** Mengunggah foto pengendara motor (`.jpg`, `.jpeg`, `.png`) untuk pengujian deteksi secara instan.
* **Interactive Confidence Threshold:** Pengaturan batas minimal keyakinan model (`0.10` – `0.90`) secara langsung melalui *sidebar* untuk menyeimbangkan sensitivitas dan ketepatan deteksi.
* **Klasifikasi Dua Kelas:**
  * 🟩 **`helmet`**: Pengendara menggunakan helm.
  * 🟥 **`nohelmet`**: Pengendara tidak menggunakan helm.

---

## 🛠️ Teknologi & Arsitektur
* **Model Utama:** RT-DETR-L (`rtdetr-l.pt`) — *NMS-Free Object Detection Transformer*
* **Dataset:** 400 gambar beranotasi (kelas `helmet` dan `nohelmet`) yang dikelola dan di-augmentasi melalui **Roboflow**
* **Training Environment:** Google Colab (NVIDIA A100 GPU, 50 *epochs*, resolusi `640x640`)
* **Web Framework & Deployment:** Python, Streamlit, `streamlit-webrtc`, OpenCV, PyTorch, Ultralytics

---

## 📂 Struktur Repository
```text
Deeplearning-HelmDetection/
├── app.py              # Kode utama aplikasi web Streamlit
├── best.pt             # Bobot model RT-DETR-L hasil training terbaik
├── requirements.txt    # Daftar dependensi library Python
├── packages.txt        # Dependensi sistem Linux untuk OpenCV
└── README.md           # Dokumentasi proyek
