# AI-based-Speech-Emotion-Detection
This project uses Artificial Intelligence and Machine Learning to detects human emotion from their speech by extracting multiple important features from their speech audio such as, MFCCs, Spectral Contrast, RMS Energy, and Chroma and use this feature to train the Machine Learning.

## Features
1.Audio preprocessing — cleans and normalizes raw speech data.  
2.Feature extraction using Librosa (MFCCs, Chroma, Spectral Centroid, etc.).  
3.Machine Learning model — trained using algorithms such as CNN, LSTM, or SVM for emotion classification.  
4.Model evaluation — includes confusion matrix, accuracy, precision, and recall metrics.  
5.Real-time prediction — supports testing with live or recorded audio samples.  

## Library Used in Python:
1.Librosa for audio processing  
2.TensorFlow / Keras for deep learning  
3.Scikit-learn for classical ML models  
4.Matplotlib & Seaborn for visualization  

## Dataset
The model can be trained using publicly available datasets such as:  
1.RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)  
2.TESS (Toronto Emotional Speech Set)  
3.CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)  

## How It Works
1.Load and preprocess the audio dataset. 
2.Extract relevant features (MFCCs, chroma, etc.).  
3.Train a classifier to recognize emotional patterns.  
4.Evaluate model performance.  
5.Predict the emotion of new or real-time audio input.  

## Results
The trained model achieves high accuracy in distinguishing between major emotional tones, demonstrating the potential of AI in affective computing and human–computer interaction.

## Future Improvements
1.Add multilingual emotion detection support.  
2.Improve real-time performance using lightweight models.  
3.Integrate with chatbots or virtual assistants for emotion-aware responses.  
