from pathlib import Path
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

from features import extract_from_file


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "voice_models.joblib"

EMOTIONS = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}


def main():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    wav_files = sorted(
        p for p in DATASET_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() == ".wav"
    )

    print("Dataset location:", DATASET_DIR)
    print("Total WAV files found:", len(wav_files))

    if not wav_files:
        raise FileNotFoundError(
            f"No WAV files found inside {DATASET_DIR}"
        )

    X = []
    voice_labels = []
    emotion_labels = []
    actor_ids = []
    skipped = 0

    for i, path in enumerate(wav_files, start=1):
        # RAVDESS filename example:
        # 03-01-05-01-01-01-02.wav
        parts = path.stem.split("-")

        if len(parts) != 7:
            skipped += 1
            continue

        try:
            actor_id = int(parts[6])
            emotion = EMOTIONS.get(parts[2])

            if emotion is None or not 1 <= actor_id <= 24:
                skipped += 1
                continue

            # RAVDESS: even actor IDs are female.
            voice = "Female" if actor_id % 2 == 0 else "Male"

            features = np.asarray(
                extract_from_file(str(path)),
                dtype=np.float32
            ).flatten()

            if not np.isfinite(features).all():
                raise ValueError("Features contain NaN or infinity")

            X.append(features)
            voice_labels.append(voice)
            emotion_labels.append(emotion)
            actor_ids.append(actor_id)

        except Exception as e:
            skipped += 1
            print(f"Skipped {path.name}: {e}")

        if i % 50 == 0 or i == len(wav_files):
            print(f"Processed {i}/{len(wav_files)} files")

    if not X:
        raise ValueError("No usable audio features were extracted.")

    X = np.stack(X)
    voice_labels = np.array(voice_labels)
    emotion_labels = np.array(emotion_labels)
    actor_ids = np.array(actor_ids)

    print("\nUsable recordings:", len(X))
    print("Skipped recordings:", skipped)
    print("Voice labels:", Counter(voice_labels))
    print("Female emotions:", Counter(
        emotion_labels[voice_labels == "Female"]
    ))

    # Keep actors in the test set separate from training actors.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, voice_labels, groups=actor_ids)
    )

    female_train_idx = train_idx[
        voice_labels[train_idx] == "Female"
    ]
    female_test_idx = test_idx[
        voice_labels[test_idx] == "Female"
    ]

    if (
        len(np.unique(voice_labels[train_idx])) < 2
        or len(female_train_idx) == 0
        or len(female_test_idx) == 0
    ):
        raise ValueError(
            "Not enough actors from both groups for training and testing."
        )

    print("\nTraining voice model...")
    voice_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
    voice_model.fit(X[train_idx], voice_labels[train_idx])

    voice_pred = voice_model.predict(X[test_idx])
    print("Voice accuracy:",
          round(accuracy_score(voice_labels[test_idx], voice_pred) * 100, 2),
          "%")

    print("\nTraining female emotion model...")
    emotion_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
    emotion_model.fit(
        X[female_train_idx],
        emotion_labels[female_train_idx]
    )

    emotion_pred = emotion_model.predict(X[female_test_idx])
    print("Emotion accuracy:",
          round(accuracy_score(
              emotion_labels[female_test_idx], emotion_pred
          ) * 100, 2), "%")

    print("\nEmotion classification report:")
    print(classification_report(
        emotion_labels[female_test_idx],
        emotion_pred,
        zero_division=0
    ))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "voice_model": voice_model,
            "emotion_model": emotion_model
        },
        MODEL_PATH
    )
    print("Models saved successfully to:", MODEL_PATH)


if __name__ == "__main__":
    main()