import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa
import gdown
import os

# --- 1. KONFIGURASI HALAMAN STREAMLIT ---
st.set_page_config(
    page_title="Pendeteksi Akor Paduan Suara",
    page_icon="🎵",
    layout="centered"
)

# Inisialisasi counter untuk mereset rekaman saat rekam ulang
if "record_attempt" not in st.session_state:
    st.session_state.record_attempt = 0

# --- 2. LOAD MODEL (MENGGUNAKAN CACHE AGAR LEBIH CEPAT) ---
@st.cache_resource
def load_models():
    vgg_path = "vgg16_choir_model.h5"
    mobilenet_path = "mobilenetv2_choir_model.h5"

    # Ganti ID di bawah dengan FILE_ID dari link berbagi Google Drive masing-masing model
    vgg_file_id = "17sIpuZ8bf5zmo3xT-ChHDw0jvITbd0D9"
    mobilenet_file_id = "1gHX5v7Z_dOWkzCIMtXy8RLWMdJvpbJ-Z"

    if not os.path.exists(vgg_path) and "17sIpuZ8bf5zmo3xT-ChHDw0jvITbd0D9" not in vgg_file_id:
        with st.spinner("Mengunduh model VGG-16 dari Google Drive..."):
            gdown.download(id=vgg_file_id, output=vgg_path, quiet=False)

    if not os.path.exists(mobilenet_path) and "1gHX5v7Z_dOWkzCIMtXy8RLWMdJvpbJ-Z" not in mobilenet_file_id:
        with st.spinner("Mengunduh model MobileNetV2 dari Google Drive..."):
            gdown.download(id=mobilenet_file_id, output=mobilenet_path, quiet=False)

    vgg_model = load_model(vgg_path) if os.path.exists(vgg_path) else None
    mobilenet_model = load_model(mobilenet_path) if os.path.exists(mobilenet_path) else None

    class_names = [
        'A MAYOR', 'A MINOR', 'A# MAYOR', 'A# MINOR', 'B MAYOR', 'B MINOR',
        'C MAYOR', 'C MINOR', 'C# MAYOR', 'C# MINOR', 'D MAYOR', 'D MINOR',
        'D# MAYOR', 'D# MINOR', 'E MAYOR', 'E MINOR', 'F MAYOR', 'F MINOR',
        'F# MAYOR', 'F# MINOR', 'G MAYOR', 'G MINOR', 'G# MAYOR', 'G# MINOR'
    ]
    return vgg_model, mobilenet_model, class_names

vgg_model, mobilenet_model, class_names = load_models()

# --- KAMUS LENGKAP 24 AKOR & NADA PENYUSUNNYA ---
chord_notes = {
    'A MAYOR': ['A', 'C#', 'E'],
    'A MINOR': ['A', 'C', 'E'],
    'A# MAYOR': ['A#', 'D', 'F'],
    'A# MINOR': ['A#', 'C#', 'F'],
    'B MAYOR': ['B', 'D#', 'F#'],
    'B MINOR': ['B', 'D', 'F#'],
    'C MAYOR': ['C', 'E', 'G'],
    'C MINOR': ['C', 'D#', 'G'],
    'C# MAYOR': ['C#', 'F', 'G#'],
    'C# MINOR': ['C#', 'E', 'G#'],
    'D MAYOR': ['D', 'F#', 'A'],
    'D MINOR': ['D', 'F', 'A'],
    'D# MAYOR': ['D#', 'G', 'A#'],
    'D# MINOR': ['D#', 'F#', 'A#'],
    'E MAYOR': ['E', 'G#', 'B'],
    'E MINOR': ['E', 'G', 'B'],
    'F MAYOR': ['F', 'A', 'C'],
    'F MINOR': ['F', 'G#', 'C'],
    'F# MAYOR': ['F#', 'A#', 'C#'],
    'F# MINOR': ['F#', 'A', 'C#'],
    'G MAYOR': ['G', 'B', 'D'],
    'G MINOR': ['G', 'A#', 'D'],
    'G# MAYOR': ['G#', 'C', 'D#'],
    'G# MINOR': ['G#', 'B', 'D#']
}

# --- 3. FUNGSI EKSTRAKSI CHROMAGRAM & PREPROCESSING ---
def process_audio_to_chroma(audio_file):
    y, sr = librosa.load(audio_file)
    y_trimmed, index = librosa.effects.trim(y, top_db=20)
    
    chroma = librosa.feature.chroma_stft(y=y_trimmed, sr=sr)
    chroma_resized = tf.image.resize(tf.expand_dims(chroma, axis=-1), [128, 128])
    chroma_3ch = tf.repeat(chroma_resized, 3, axis=-1)
    final_input = tf.expand_dims(chroma_3ch, axis=0)
    return final_input

# --- 4. TAMPILAN ANTARMUKA (UI) WEB ---
st.title("Pendeteksi Akor Paduan Suara")
st.write("Website ini untuk mendeteksi akor paduan suara pada file rekaman")

# Sidebar untuk Pengaturan Model & Target Latihan
st.sidebar.header("⚙️ Pengaturan Sistem")
model_choice = st.sidebar.selectbox(
    "Pilih Arsitektur Model:",
    ("VGG-16", "MobileNetV2")
)

target_choice = st.sidebar.selectbox(
    "Pilih Target Akor Latihan:",
    class_names
)

# Sumber input audio: Unggah file atau Rekam langsung
audio_source = None
tab_upload, tab_record = st.tabs(["📁 Unggah File Audio", "🎙️ Rekam Langsung"])

with tab_upload:
    uploaded_file = st.file_uploader("Unggah file audio akor di sini (.wav / .mp3)...", type=["wav", "mp3"])
    if uploaded_file is not None:
        audio_source = uploaded_file

with tab_record:
    recorded_audio = st.audio_input(
        "Rekam suara akor paduan suara...",
        key=f"audio_recorder_{st.session_state.record_attempt}"
    )
    if recorded_audio is not None:
        audio_source = recorded_audio
        if st.button("🔄 Rekam Ulang"):
            st.session_state.record_attempt += 1
            st.rerun()

if audio_source is not None:
    st.audio(audio_source)
    
    if st.button("🔍 Deteksi & Evaluasi Akor"):
        with st.spinner("Sedang menganalisis audio..."):
            model_input = process_audio_to_chroma(audio_source)
            
            if "VGG-16" in model_choice:
                if vgg_model is None:
                    st.error("File model VGG-16 tidak ditemukan di direktori!")
                    st.stop()
                preds = vgg_model.predict(model_input)
            else:
                if mobilenet_model is None:
                    st.error("File model MobileNetV2 tidak ditemukan di direktori!")
                    st.stop()
                preds = mobilenet_model.predict(model_input)
                
            predicted_index = np.argmax(preds[0])
            predicted_chord = class_names[predicted_index]
            
            # --- 5. TAMPILKAN HASIL & EVALUASI ---
            
            if predicted_chord == target_choice:
                notes_str = ", ".join(chord_notes[target_choice]) if target_choice in chord_notes else ""
                st.success(f"🟢 **Sempurna!** Akor paduan suara sudah akurat sesuai target latihan **({target_choice})**: **({notes_str})**.")
            else:
                st.error(f"🔴 **Meleset!** Coba selaraskan lagi harmoninya.")
            
            if predicted_chord != target_choice:
                st.subheader("📋 Evaluasi Latihan")
            
            # Tampilkan rincian nada penyusun yang terdengar dengan warna dinamis (Merah jika salah, Biru/Info jika benar)
            if predicted_chord != target_choice:
                if predicted_chord in chord_notes:
                    notes_str = ", ".join(chord_notes[predicted_chord])
                    st.error(f"🎹 Komposisi nada yang terdengar **({predicted_chord})**: **[{notes_str}]**")
            
            # Jika akor MELESET dari target, tampilkan nada yang SEHARUSNYA
            if predicted_chord != target_choice:
                if target_choice in chord_notes:
                    target_notes_str = ", ".join(chord_notes[target_choice])
                    st.info(f"🎼 Komposisi nada yang seharusnya **({target_choice})**: **[{target_notes_str}]**")