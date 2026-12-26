import numpy as np
import librosa

SAMPLE_RATE = 16000
DURATION = 3
N_MFCC = 40

def extract_features(audio, sr):
    if sr != SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    audio = np.asarray(audio, dtype=np.float32)
    audio, _ = librosa.effects.trim(audio, top_db=25)

    if len(audio) < SAMPLE_RATE // 2:
        raise ValueError("Audio is too short or silent.")

    if np.max(np.abs(audio)) < 0.001:
        raise ValueError("Audio is too quiet.")

    audio = librosa.util.normalize(audio)
    audio = audio[:SAMPLE_RATE * DURATION]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC
    )

    delta = librosa.feature.delta(
        mfcc, width=9
    )

    zcr = librosa.feature.zero_crossing_rate(audio)
    rms = librosa.feature.rms(y=audio)

    pitch = librosa.yin(
        audio,
        fmin=65,
        fmax=500,
        sr=SAMPLE_RATE
    )

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.std(delta, axis=1),
        np.array([
            np.mean(zcr),
            np.std(zcr),
            np.mean(rms),
            np.std(rms),
            np.mean(pitch),
            np.std(pitch)
        ])
    ])

    return np.nan_to_num(features)


def extract_from_file(path):
    audio, sr = librosa.load(
        path,
        sr=SAMPLE_RATE,
        mono=True
    )
    return extract_features(audio, sr)