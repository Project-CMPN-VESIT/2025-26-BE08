# import torch
# import torchaudio
# from transformers import pipeline, Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
# import soundfile as sf  # For various audio formats

# # Option 1: Simple pipeline (recommended for general use)
# classifier = pipeline("audio-classification", 
#                       model="Supreeta03/wav2vec2-base-sentiment-analysis-CREMA")

# # Labels typically: positive, negative, neutral (check model card)


# def load_audio(file_path, target_sr=16000):
#     audio, sr = torchaudio.load(file_path)
#     if sr != target_sr:
#         resampler = torchaudio.transforms.Resample(sr, target_sr)
#         audio = resampler(audio)
#     if audio.shape[0] > 1:
#         audio = torch.mean(audio, dim=0, keepdim=True)  # Mono
#     return audio.squeeze().numpy()


# def get_sentiment(file_path):
#     audio = load_audio(file_path)
#     result = classifier(audio)
#     top_sentiment = result[0]['label']
#     confidence = result[0]['score']
#     print(f"Sentiment: {top_sentiment} (confidence: {confidence:.2f})")
#     return top_sentiment, confidence


# # Full example above
# if __name__ == "__main__":
#     file_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/audio/137848.mp3"  # Or sys.argv[1]
#     sentiment, conf = get_sentiment(file_path)


import numpy as np
import librosa
from transformers import pipeline

# Load model pipeline
classifier = pipeline(
    "audio-classification",
    model="Supreeta03/wav2vec2-base-sentiment-analysis-CREMA"
)

def load_audio(file_path, target_sr=16000):
    # Load audio (auto converts to mono)
    audio, sr = librosa.load(file_path, sr=target_sr)

    # Ensure numpy float32 format
    audio = np.array(audio, dtype=np.float32)

    return audio


def get_sentiment(file_path):
    audio = load_audio(file_path)

    # Run model
    result = classifier(audio)

    top_sentiment = result[0]['label']
    confidence = result[0]['score']

    print(f"Sentiment: {top_sentiment} (confidence: {confidence:.2f})")

    return top_sentiment, confidence


if __name__ == "__main__":
    file_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/audio/137848.mp3"
    sentiment, conf = get_sentiment(file_path)

    # use different embeddings
    # use text also
    # video_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/videos/142536.mp4"