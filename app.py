import streamlit as st
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import os

from streamlit_mic_recorder import mic_recorder
from src.predict import predict_genre
from config import TEMP_AUDIO_PATH


# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------

st.set_page_config(
    page_title="AI Music Intelligence Dashboard",
    page_icon="🎵",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------
# HEADER
# ------------------------------------------------

st.title("🎵 AI Music Intelligence Dashboard")

st.markdown("""
Analyze music using AI-powered signal processing:

✔ Genre classification  
✔ Confidence scoring  
✔ BPM detection  
✔ Mood detection  
✔ Musical key detection  
✔ Pitch estimation  
✔ MFCC visualization  
✔ Spectrogram analysis  
✔ Song similarity comparison  
""")


# ------------------------------------------------
# MOOD DETECTION
# ------------------------------------------------

def detect_mood(y, sr, tempo):

    rms = librosa.feature.rms(y=y).mean()

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    ).mean()

    if tempo > 120 and rms > 0.05:
        return "Energetic ⚡"

    elif tempo < 80 and centroid < 2000:
        return "Calm 🌙"

    elif centroid > 3000:
        return "Happy 😊"

    else:
        return "Sad 🎵"


# ------------------------------------------------
# KEY DETECTION
# ------------------------------------------------

def detect_key(y, sr):

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    chroma_mean = np.mean(chroma, axis=1)

    keys = [
        "C","C#","D","D#","E","F",
        "F#","G","G#","A","A#","B"
    ]

    return keys[np.argmax(chroma_mean)]


# ------------------------------------------------
# PITCH ESTIMATION
# ------------------------------------------------

def estimate_pitch(y, sr):

    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

    pitch_vals = pitches[magnitudes > np.median(magnitudes)]

    if len(pitch_vals) == 0:
        return 0

    return float(np.mean(pitch_vals))


# ------------------------------------------------
# AUDIO SIMILARITY
# ------------------------------------------------

def similarity_score(file1, file2):

    y1, sr1 = librosa.load(file1)
    y2, sr2 = librosa.load(file2)

    mfcc1 = librosa.feature.mfcc(y=y1, sr=sr1)
    mfcc2 = librosa.feature.mfcc(y=y2, sr=sr2)

    mfcc1 = np.mean(mfcc1, axis=1)
    mfcc2 = np.mean(mfcc2, axis=1)

    return np.dot(mfcc1, mfcc2) / (
        np.linalg.norm(mfcc1) *
        np.linalg.norm(mfcc2)
    )


# ------------------------------------------------
# AUDIO ANALYSIS PIPELINE
# ------------------------------------------------

def process_audio(path):

    genre, confidence, probabilities = predict_genre(path)

    st.success(f"🎯 Predicted Genre: {genre}")

    st.metric("Confidence Score", f"{confidence:.2f}")

    st.progress(float(confidence))

    y, sr = librosa.load(path)


    # BPM

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    tempo = float(np.squeeze(tempo))

    st.subheader("🥁 Tempo Detection")

    st.metric("Estimated BPM", int(tempo))


    # Mood

    mood = detect_mood(y, sr, tempo)

    st.subheader("🙂 Mood Detection")

    st.success(mood)


    # Key

    key = detect_key(y, sr)

    st.subheader("🎼 Musical Key")

    st.info(key)


    # Pitch

    pitch = estimate_pitch(y, sr)

    st.subheader("🎹 Pitch Estimate")

    st.metric("Average Pitch (Hz)", int(pitch))


    # Top 3 predictions

    st.subheader("🔝 Top-3 Genre Predictions")

    labels = [
        "blues","classical","country","disco",
        "hiphop","jazz","metal","pop","reggae","rock"
    ]

    probs = probabilities[0]

    top3 = probs.argsort()[-3:][::-1]

    for i in top3:
        st.write(f"{labels[i]} : {probs[i]:.2f}")
        st.progress(float(probs[i]))


    # Waveform

    st.subheader("📈 Waveform")

    fig_wave, ax_wave = plt.subplots()

    librosa.display.waveshow(y, sr=sr, ax=ax_wave)

    st.pyplot(fig_wave)


    # Spectrogram

    st.subheader("🎛 Spectrogram")

    D = librosa.amplitude_to_db(
        np.abs(librosa.stft(y)),
        ref=np.max
    )

    fig_spec, ax_spec = plt.subplots()

    librosa.display.specshow(
        D,
        sr=sr,
        x_axis="time",
        y_axis="log",
        ax=ax_spec
    )

    st.pyplot(fig_spec)


    # MFCC

    st.subheader("📊 MFCC Feature Map")

    mfcc = librosa.feature.mfcc(y=y, sr=sr)

    fig_mfcc, ax_mfcc = plt.subplots()

    librosa.display.specshow(
        mfcc,
        x_axis="time",
        ax=ax_mfcc
    )

    st.pyplot(fig_mfcc)


# ------------------------------------------------
# TABS
# ------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "📂 Upload Audio",
    "🎤 Record Audio",
    "🎧 Compare Songs"
])


# ------------------------------------------------
# TAB 1 — UPLOAD
# ------------------------------------------------

with tab1:

    file = st.file_uploader("Upload WAV file", type=["wav"])

    if file:

        with open(TEMP_AUDIO_PATH, "wb") as f:
            f.write(file.read())

        st.audio(file)

        if st.button("Analyze Audio"):

            process_audio(TEMP_AUDIO_PATH)


# ------------------------------------------------
# TAB 2 — RECORD
# ------------------------------------------------

with tab2:

    if "recorded_audio" not in st.session_state:
        st.session_state.recorded_audio = None

    audio = mic_recorder(
        start_prompt="🎙 Start Recording",
        stop_prompt="⏹ Stop Recording",
        just_once=True
    )

    if audio:

        st.session_state.recorded_audio = audio["bytes"]

        st.audio(audio["bytes"])

    if st.session_state.recorded_audio:

        if st.button("Analyze Recorded Audio"):

            with open(TEMP_AUDIO_PATH, "wb") as f:
                f.write(st.session_state.recorded_audio)

            process_audio(TEMP_AUDIO_PATH)


# ------------------------------------------------
# TAB 3 — SONG SIMILARITY
# ------------------------------------------------

with tab3:

    file1 = st.file_uploader("Upload Song 1", type=["wav"])

    file2 = st.file_uploader("Upload Song 2", type=["wav"])

    if file1 and file2:

        with open("song1.wav", "wb") as f:
            f.write(file1.read())

        with open("song2.wav", "wb") as f:
            f.write(file2.read())

        score = similarity_score("song1.wav", "song2.wav")

        st.subheader("🎧 Similarity Score")

        st.metric("Similarity", round(score, 2))