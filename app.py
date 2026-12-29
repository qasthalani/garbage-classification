from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

MODEL_PATH = Path(__file__).parent / "model_sampah.keras"
CLASS_NAMES = ["anorganik", "b3", "organik"]  # urutan sama dengan saat training
B3_ALERT = 0.30   # peringatan B3 muncul mulai probabilitas ini
YAKIN_MIN = 0.70  # di bawah ini model dianggap kurang yakin

st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️")


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    # safe_mode=False karena model memuat operasi preprocess_input.
    # Hanya pakai file model buatan sendiri.
    return keras.models.load_model(MODEL_PATH, safe_mode=False)


st.title("Klasifikasi Jenis Sampah")
st.write("Organik / Anorganik / B3 dengan CNN MobileNetV2. "
         "Hasil bersifat bantuan, bukan keputusan akhir.")

if not MODEL_PATH.exists():
    st.error("File model_sampah.keras belum ada di folder yang sama dengan app.py.")
    st.stop()

model = muat_model()

sumber = st.radio("Sumber gambar", ["Unggah foto", "Kamera"], horizontal=True)
if sumber == "Unggah foto":
    berkas = st.file_uploader("Unggah foto sampah", type=["jpg", "jpeg", "png", "webp"])
else:
    berkas = st.camera_input("Foto sampah")

if berkas is None:
    st.stop()

try:
    gambar = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
except Exception:
    st.error("Gambar tidak bisa dibaca. Coba file lain.")
    st.stop()

if sumber == "Unggah foto":
    st.image(gambar, use_container_width=True)

# Jangan dibagi 255: preprocess_input sudah ada di dalam model
x = np.expand_dims(np.array(gambar.resize((224, 224)), dtype="float32"), axis=0)
p = model.predict(x, verbose=0)[0]
top = CLASS_NAMES[int(np.argmax(p))]

if p[1] >= B3_ALERT:
    st.warning("**Kemungkinan limbah B3.** Jangan dibuang ke tempat sampah biasa. "
               "Periksa ulang dan serahkan ke titik pengumpulan B3.", icon="⚠️")
elif p.max() < YAKIN_MIN:
    st.info(f"Prediksi **{top}**, tetapi model kurang yakin ({p.max():.0%}). "
            "Mohon periksa manual.", icon="❓")
elif top == "organik":
    st.success("**Sampah organik.** Bisa dikomposkan.", icon="🌿")
else:
    st.success("**Sampah anorganik.** Bisa dipilah untuk didaur ulang.", icon="♻️")

st.subheader("Probabilitas")
for i in np.argsort(p)[::-1]:
    st.progress(float(p[i]), text=f"{CLASS_NAMES[i]}: {p[i]:.1%}")
