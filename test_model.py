import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model


model = load_model("emotion_recognition_model.keras")
with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)
        stft = np.abs(librosa.stft(audio))

        # MFCC (spectral)
        mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
        # Chroma (pitch-related)
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
        # RMS Energy (intensity)
        rms = np.mean(librosa.feature.rms(y=audio).T, axis=0)
        # Spectral Contrast (spectral shape)
        contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sample_rate).T, axis=0)

        features = np.hstack([mfcc, chroma, rms, contrast])
        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None
#to test the audio
audio_path = r"C:\Users\ROG SCAR G15\.cache\kagglehub\datasets\ejlok1\toronto-emotional-speech-set-tess\versions\1\TESS Toronto emotional speech set data\OAF_angry\OAF_get_angry.wav"

features = extract_features(audio_path)

if features is not None:
    features = np.expand_dims(features, axis=0)
    prediction = model.predict(features)
    predicted_label = encoder.inverse_transform([np.argmax(prediction)])

    print("\nEmotion Detected:", predicted_label[0])
else:
    print("Failed to extract features from the audio file.")
