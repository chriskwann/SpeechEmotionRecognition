import os #to use operating system
import numpy as np #to use numerical function
import librosa #to extract feature
import pickle #to save data

DATASET_PATH = r"C:\Users\ROG SCAR G15\.cache\kagglehub\datasets\ejlok1\toronto-emotional-speech-set-tess\versions\1\TESS Toronto emotional speech set data"

def extract_features(file_path):
    """Extract audio features: MFCC, Chroma, RMS, and Spectral Contrast"""
    try:
        #Load 3 seconds of the audio file and skip first 0.5s
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)
        stft = np.abs(librosa.stft(audio))

        #for spectral shape
        mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)

        #for pitch
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)

        #forintensity
        rms = np.mean(librosa.feature.rms(y=audio).T, axis=0)

        #for spectral property
        contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sample_rate).T, axis=0)

        return np.hstack([mfcc, chroma, rms, contrast])
    except Exception as e:
        print("Error processing", file_path, ":", e)
        return None

features = []
labels = []

for emotion_folder in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, emotion_folder)
    if not os.path.isdir(folder_path):
        continue

    for file in os.listdir(folder_path):
        if file.endswith(".wav"):
            file_path = os.path.join(folder_path, file)
            data = extract_features(file_path)
            if data is not None:
                features.append(data)
                labels.append(emotion_folder)

X = np.array(features)
y = np.array(labels)

print("Feature extraction complete.")
print("Total samples:", len(X))
print("Feature vector length per sample:", X.shape[1] if len(X) > 0 else 0)

with open("features.pkl", "wb") as f:
    pickle.dump((X, y), f)

print("Saved features to features.pkl")
