# Female Voice Emotion Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)
![Status](https://img.shields.io/badge/Project-Working%20Prototype-orange)

## 1. Project Overview

Female Voice Emotion Detection is a machine learning-based application that identifies human emotions from speech signals, with a primary focus on female voice recordings.

The application extracts acoustic features from audio recordings and uses trained Random Forest classifiers to predict voice categories and emotional states. A Streamlit-based graphical interface allows users to upload or record audio and view the prediction results.

The project uses the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset for training and evaluation.

## 2. Project Objectives

- Develop a machine learning model to recognize emotions from speech.
- Extract meaningful acoustic features from audio signals.
- Train a voice classification model using labelled recordings.
- Train an emotion classification model using female-labelled speech recordings.
- Build an interactive and user-friendly Streamlit application.
- Evaluate model performance using accuracy and classification reports.

## 3. Key Features

- Audio file upload for emotion prediction.
- Voice recording support through the application interface.
- Voice category classification using a trained machine learning model.
- Female voice emotion classification.
- Acoustic feature extraction and preprocessing.
- Emotion prediction using Random Forest classifiers.
- Model persistence using Joblib.
- Interactive web interface built with Streamlit.
- Actor-based train-test splitting to reduce speaker overlap between training and testing.

## 4. Supported Emotions

| Emotion Code | Emotion |
|---|---|
| 01 | Neutral |
| 02 | Calm |
| 03 | Happy |
| 04 | Sad |
| 05 | Angry |
| 06 | Fearful |
| 07 | Disgust |
| 08 | Surprised |

The model predicts emotions based on patterns in speech, such as pitch, energy, frequency characteristics and spectral information.

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Librosa | Audio processing and feature extraction |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and model evaluation |
| Random Forest | Voice and emotion classification |
| Joblib | Model serialization and loading |
| SoundFile | Audio file reading |
| VS Code | Development environment |
| RAVDESS | Speech emotion dataset |

## 6. System Architecture

```text
         User Audio Input
                |
       Upload / Record Audio
                |
                v
       Audio Preprocessing
                |
                v
       Feature Extraction
                |
                v
       Voice Classification
                |
                v
      Female Emotion Model
                |
                v
        Predicted Emotion
                |
                v
       Streamlit Dashboard
```

The voice classification stage checks whether the input matches the model's female-labelled training category. The emotion model is trained on female-labelled recordings.

## 7. Dataset Information

### RAVDESS Dataset

RAVDESS is a publicly available emotional speech and song dataset containing recordings from 24 professional actors.

- Total actors: 24
- Female-labelled actors: 12
- Male-labelled actors: 12
- Speech emotion categories: 8
- Audio-only speech recordings: 1,440
- Female-labelled speech recordings: 720
- Male-labelled speech recordings: 720
- Audio format: WAV

### Dataset Download

- [RAVDESS Dataset – Zenodo](https://zenodo.org/records/1188976)
- [Download Audio Speech Dataset](https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1)

### Dataset Filename Format

Example:

```text
03-01-05-01-01-01-02.wav
```

| Position | Description | Example |
|---|---|---|
| 1 | Modality | 03 – Audio only |
| 2 | Vocal channel | 01 – Speech |
| 3 | Emotion | 05 – Angry |
| 4 | Emotional intensity | 01 – Normal |
| 5 | Statement | 01 |
| 6 | Repetition | 01 |
| 7 | Actor ID | 02 |

In the RAVDESS dataset, even-numbered actor IDs correspond to female actors and odd-numbered IDs correspond to male actors. The training script uses these dataset labels to prepare the training data.

## 8. Project Folder Structure

```text
voice_emotion_detection/
│
├── app.py
├── train.py
├── features.py
├── requirements.txt
├── README.md
│
├── datasets/
│   ├── Actor_01/
│   ├── Actor_02/
│   ├── Actor_03/
│   ├── ...
│   └── Actor_24/
│
├── models/
│   └── voice_models.joblib
│
└── .gitignore
```

### File Descriptions

| File | Description |
|---|---|
| `app.py` | Streamlit user interface and prediction pipeline |
| `train.py` | Dataset loading, model training, evaluation and saving |
| `features.py` | Audio feature extraction and preprocessing |
| `requirements.txt` | Required Python dependencies |
| `datasets/` | Extracted RAVDESS actor audio files |
| `models/` | Saved trained machine learning models |
| `README.md` | Project documentation |
| `.gitignore` | Excludes local datasets and temporary files from Git |

## 9. Audio Feature Extraction

Audio signals are converted into numerical feature vectors before being passed to the machine learning models.

Common acoustic features used in speech emotion recognition include:

- **MFCC:** Represents the spectral characteristics of speech.
- **Chroma features:** Represent pitch-class energy.
- **Spectral contrast:** Measures differences between peaks and valleys in the frequency spectrum.
- **Zero-crossing rate:** Measures how frequently the audio signal changes sign.
- **Root mean square energy:** Represents the energy or loudness of the signal.

The exact feature vector used by this project is defined in `features.py`. The same extraction process must be used during training and prediction.

## 10. Machine Learning Models

### Voice Classification Model

- Algorithm: Random Forest Classifier
- Input: Extracted acoustic features
- Output: Female or Male dataset label
- Purpose: Check the input voice category before female emotion classification.

### Emotion Classification Model

- Algorithm: Random Forest Classifier
- Input: Acoustic features from female-labelled recordings
- Output: One of the eight emotion categories
- Purpose: Predict the emotional state represented in the speech recording.

### Model Evaluation

The training script uses `GroupShuffleSplit` to separate actors between training and testing sets.

Evaluation includes:

- Voice classification accuracy
- Emotion classification accuracy
- Precision
- Recall
- F1-score
- Support

The actual results are printed in the terminal after training. Performance on new recordings may differ from performance on the RAVDESS dataset.

## 11. Installation and Setup

### Prerequisites

- Python 3.10 or later, with compatible package versions
- VS Code or another code editor
- Git (optional)
- Internet connection for installing dependencies and downloading the dataset
- Microphone for live recording

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/voice_emotion_detection.git
cd voice_emotion_detection
```

Replace `YOUR_USERNAME` and the repository name with your actual GitHub details.

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on macOS or Linux:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Download and extract the RAVDESS Audio Speech dataset.

Place all actor folders inside the `datasets` directory:

```text
datasets/
├── Actor_01/
├── Actor_02/
├── Actor_03/
└── ...
```

The training script recursively searches for WAV files inside `datasets`, including nested subfolders.

### Step 5: Train the Models

```bash
python train.py
```

The training process will:

1. Locate WAV files.
2. Extract acoustic features.
3. Read emotion and actor labels from filenames.
4. Split the dataset by actor.
5. Train the voice classification model.
6. Train the female emotion classification model.
7. Evaluate both models.
8. Save the trained models.

The saved model file will be available at:

```text
models/voice_models.joblib
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 12. How to Use the Application

1. Launch the Streamlit application.
2. Upload a WAV audio file or record a voice using the available recording option.
3. Provide clear speech with minimal background noise.
4. Start the prediction process.
5. View the voice classification and predicted emotion, subject to the voice threshold configured in the application.

For initial testing, use a recording from an even-numbered RAVDESS actor folder, such as `Actor_02`.

## 13. Troubleshooting

### Error: No WAV files found

Make sure the extracted audio files are inside the `datasets` folder.

Run this PowerShell command:

```powershell
Get-ChildItem -Path .\datasets -Recurse -Filter *.wav | Measure-Object
```

The complete audio speech dataset should contain 1,440 WAV files.

### Error: Female voice threshold not met

The voice classifier may reject an input if its predicted female probability is below the configured threshold.

Try the following:

- Test with a female-labelled RAVDESS recording.
- Record clear speech in a quiet environment.
- Check the predicted class probabilities.
- Verify that the same feature extraction function is used during training and prediction.
- Evaluate the threshold on validation data before changing it.

Voice category predictions are model estimates and should not be treated as a reliable determination of a person's gender.

### Error: Model file not found

Run the training script before starting the application:

```bash
python train.py
```

Check that `models/voice_models.joblib` exists.

### Error: Module not found

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Streamlit application not opening

Try:

```bash
python -m streamlit run app.py
```

## 14. Limitations

- The model is trained on acted emotional speech rather than spontaneous conversations.
- Background noise, microphone quality and recording conditions may affect predictions.
- The female emotion model is trained on a limited number of speakers.
- The voice classification threshold may reject valid recordings.
- Emotion recognition from voice alone cannot reliably establish a person's actual emotional state.
- Performance may vary across languages, accents and recording devices.

## 15. Future Enhancements

- Implement deep learning models such as CNN, LSTM and audio transformers.
- Improve accuracy using additional diverse speech datasets.
- Add real-time microphone emotion recognition.
- Introduce audio noise reduction and normalization.
- Display emotion probability charts.
- Support multilingual speech emotion recognition.
- Add model comparison and confusion matrix visualizations.
- Deploy the application using Streamlit Community Cloud.
- Explore multimodal emotion recognition using facial expressions and speech.

## 16. Applications

- Human-computer interaction
- Conversational AI
- Speech analytics
- Virtual assistants
- Emotion-aware user interfaces
- Academic machine learning research

## 17. References

- [RAVDESS Dataset](https://zenodo.org/records/1188976)
- [Librosa Documentation](https://librosa.org/doc/latest/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Joblib Documentation](https://joblib.readthedocs.io/)

## 18. Author

**Tanushree S M**

Integrated M.Sc. Data Science  
Thiagarajar College of Engineering, Madurai

- [GitHub](https://github.com/TanushreeSM03)
- [LinkedIn](https://linkedin.com/in/tanushree-sm-220007321)

## 19. Acknowledgements

- RAVDESS dataset creators for providing emotional speech recordings.
- Open-source Python libraries and their contributors.
- Streamlit for enabling interactive machine learning application development.
