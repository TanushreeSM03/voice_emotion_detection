import os
import io
import tempfile

import streamlit as st
import numpy as np
import librosa
import joblib
import plotly.graph_objects as go

from features import extract_features, SAMPLE_RATE

st.set_page_config(
    page_title="VocalSense AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: #F8F6FF;
    color: #21183B;
}
[data-testid="stSidebar"] {
    background: #211638;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF;
}
.hero {
    padding: 28px;
    border-radius: 20px;
    background: linear-gradient(110deg, #492188, #8B5CF6);
    color: white;
    margin-bottom: 22px;
}
.hero h1 {
    color: white;
    font-size: 38px;
    margin: 0;
}
.hero p {
    color: #E9DFFF;
    font-size: 16px;
    margin-bottom: 0;
}
.result {
    padding: 25px;
    border-radius: 18px;
    background: #EDE5FF;
    color: #492188;
    text-align: center;
    border: 1px solid #D7C5FF;
}
.result h2 {
    color: #492188;
    margin: 5px;
}
.stButton > button {
    background: #7544D5;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 600;
}
.stButton > button:hover {
    background: #6034B6;
    color: white;
}
</style>
""", unsafe_allow_html=True)

EMOJIS = {
    "Happy": "😊",
    "Sad": "😢",
    "Angry": "😠",
    "Neutral": "😐",
    "Calm": "😌",
    "Fearful": "😨",
    "Disgust": "🤢",
    "Surprised": "😲"
}

MODEL_PATH = "models/voice_models.joblib"

@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)

st.sidebar.markdown("## 🎙️ VocalSense AI")
st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Upload Audio", "Record Voice", "About Project"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Voice Emotion Intelligence")
st.sidebar.caption("ML • Audio Processing • Streamlit")

st.markdown("""
<div class="hero">
    <h1>🎙️ VocalSense AI</h1>
    <p>AI-powered voice emotion detection dashboard</p>
</div>
""", unsafe_allow_html=True)

if mode == "About Project":
    st.subheader("About VocalSense AI")
    st.write(
        "This application analyzes speech using acoustic "
        "features and machine learning."
    )
    st.write(
        "Models are trained on RAVDESS acted speech. "
        "Predictions may be inaccurate on real-world audio."
    )
    st.write(
        "Voice-category predictions reflect dataset labels "
        "and cannot establish a person's gender identity."
    )
    st.stop()

if not os.path.exists(MODEL_PATH):
    st.error("Train the models first using: python train.py")
    st.stop()

models = load_models()

st.subheader("Choose your audio input")

audio_file = None

if mode == "Dashboard":
    tab1, tab2 = st.tabs([
        "📤 Upload Voice Note",
        "🎤 Record Voice"
    ])

    with tab1:
        uploaded = st.file_uploader(
            "Upload an audio file",
            type=["wav", "mp3", "m4a", "ogg", "flac"],
            key="dashboard_upload"
        )

    with tab2:
        recorded = st.audio_input(
            "Record your voice",
            key="dashboard_record"
        )

    audio_file = recorded if recorded is not None else uploaded

elif mode == "Upload Audio":
    audio_file = st.file_uploader(
        "Upload an audio file",
        type=["wav", "mp3", "m4a", "ogg", "flac"]
    )

elif mode == "Record Voice":
    audio_file = st.audio_input("Record your voice")

if audio_file is None:
    st.info("Upload a voice note or record your voice to begin.")
    st.stop()

audio_bytes = audio_file.getvalue()

st.subheader("Audio preview")
st.audio(audio_bytes)

suffix = os.path.splitext(audio_file.name)[1] or ".wav"

try:
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix
    ) as temp:
        temp.write(audio_bytes)
        temp_path = temp.name

    try:
        audio, sr = librosa.load(
            temp_path,
            sr=SAMPLE_RATE,
            mono=True
        )
    finally:
        os.remove(temp_path)

except Exception as e:
    st.error(f"Unable to read audio: {e}")
    st.stop()

if len(audio) == 0:
    st.error("The audio file is empty.")
    st.stop()

st.caption(f"Audio duration: {len(audio)/sr:.2f} seconds")

wave = go.Figure(
    go.Scatter(
        x=np.arange(len(audio)) / sr,
        y=audio,
        mode="lines",
        line=dict(color="#8050E0", width=1),
        fill="tozeroy"
    )
)

wave.update_layout(
    height=180,
    margin=dict(l=10, r=10, t=10, b=25),
    xaxis_title="Time (seconds)",
    yaxis_title="Amplitude",
    paper_bgcolor="#F8F6FF",
    plot_bgcolor="#F8F6FF"
)

st.plotly_chart(wave, use_container_width=True)

st.caption(
    "The model analyzes up to the first 3 seconds "
    "of speech after trimming silence."
)

if st.button("🔍 Analyze Emotion", type="primary"):
    try:
        with st.spinner("Analyzing voice features..."):
            features = extract_features(audio, sr)
            features = features.reshape(1, -1)

            voice_model = models["voice_model"]
            voice_probs = voice_model.predict_proba(
                features
            )[0]

            female_index = list(
                voice_model.classes_
            ).index("Female")

            female_score = voice_probs[female_index]

            if female_score < 0.80:
                st.warning(
                    "This voice does not meet the female-voice "
                    "model threshold. Please upload or record "
                    "a clear female voice instead."
                )
                st.stop()

            emotion_model = models["emotion_model"]
            probs = emotion_model.predict_proba(
                features
            )[0]

            labels = emotion_model.classes_
            best = int(np.argmax(probs))
            emotion = labels[best]
            confidence = float(probs[best]) * 100

        st.subheader("Emotion Analysis Result")

        st.markdown(f"""
        <div class="result">
            <div style="font-size:58px">
                {EMOJIS.get(emotion, "🎙️")}
            </div>
            <h2>{emotion}</h2>
            <p>Predicted Emotion</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Emotion score",
                f"{confidence:.1f}%"
            )

        with col2:
            st.metric(
                "Voice category",
                "Female-like"
            )

        with col3:
            st.metric(
                "Voice model score",
                f"{female_score * 100:.1f}%"
            )

        st.subheader("Emotion Probability")

        order = np.argsort(probs)[::-1]

        chart = go.Figure(go.Bar(
            x=[str(labels[i]) for i in order],
            y=[float(probs[i] * 100) for i in order],
            marker_color="#8050E0",
            text=[
                f"{probs[i]*100:.1f}%"
                for i in order
            ],
            textposition="auto"
        ))

        chart.update_layout(
            yaxis_title="Model score (%)",
            xaxis_title="Emotion",
            yaxis_range=[0, 100],
            paper_bgcolor="#F8F6FF",
            plot_bgcolor="#F8F6FF",
            height=380
        )

        st.plotly_chart(
            chart,
            use_container_width=True
        )

        st.caption(
            "Scores are model estimates, not calibrated "
            "certainty or a measure of someone's actual feelings."
        )

    except ValueError as e:
        st.error(str(e))