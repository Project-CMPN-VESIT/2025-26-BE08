import os
import torch
import librosa
import numpy as np
import soundfile as sf
import whisper
import spacy
import multiprocessing

from moviepy.video.io.VideoFileClip import VideoFileClip
from transformers import AutoFeatureExtractor, AutoModel, pipeline

# -----------------------------
# FIX Windows multiprocessing
# -----------------------------
multiprocessing.set_start_method("spawn", force=True)

# -----------------------------
# Setup
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load NLP
nlp = spacy.load("en_core_web_sm")

# Whisper
whisper_model = whisper.load_model("base")

# Sentiment model (FIXED)
emotion_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

# -----------------------------
# Models (4 embeddings)
# -----------------------------
models = {
    "wav2vec2": "facebook/wav2vec2-base-960h",
    "wavlm": "microsoft/wavlm-base",
    "hubert": "facebook/hubert-base-ls960",
    "data2vec": "facebook/data2vec-audio-base-960h"
}

# -----------------------------
# Load model (ONE at a time)
# -----------------------------
def load_model(model_name):
    print(f"\nLoading {model_name}...\n")

    processor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)

    return processor, model


# -----------------------------
# Extract audio
# -----------------------------
def extract_audio(video_path):
    video = VideoFileClip(video_path)
    audio_path = "temp.wav"
    video.audio.write_audiofile(audio_path, fps=16000)
    return audio_path


# -----------------------------
# Windowing
# -----------------------------
def create_windows(audio, sr, win=10, overlap=5):
    win_samples = win * sr
    step = (win - overlap) * sr

    windows = []
    for start in range(0, len(audio) - win_samples, step):
        end = start + win_samples
        windows.append((start, end, audio[start:end]))

    return windows


# -----------------------------
# Embedding
# -----------------------------
def get_embedding(segment, sr, processor, model):
    inputs = processor(segment, sampling_rate=sr, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        outputs = model(input_values)
        emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy().squeeze()

    return emb


# -----------------------------
# Prosody
# -----------------------------
def get_prosody(segment, sr):
    energy = np.mean(librosa.feature.rms(y=segment))
    zcr = np.mean(librosa.feature.zero_crossing_rate(segment))

    pitches, _ = librosa.piptrack(y=segment, sr=sr)
    pitch = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0

    return energy, pitch, zcr


# -----------------------------
# Text + Noun analysis
# -----------------------------
def analyze_text(segment, sr):
    sf.write("temp_seg.wav", segment, sr)

    result = whisper_model.transcribe("temp_seg.wav")
    text = result["text"]

    # Sentiment
    sentiment = emotion_pipeline(text)[0]["score"]

    # Hook detection
    hook_words = ["you", "secret", "never", "best", "worst"]
    hook_score = int(any(word in text.lower() for word in hook_words))

    # NLP
    doc = nlp(text)
    nouns = [token for token in doc if token.pos_ == "NOUN"]

    word_count = len(text.split())
    noun_density = len(nouns) / (word_count + 1e-8)

    return sentiment, hook_score, word_count, noun_density


# -----------------------------
# Normalize
# -----------------------------
def normalize(x):
    return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)


# -----------------------------
# Merge segments
# -----------------------------
def merge_segments(segments, gap=2):
    if not segments:
        return []

    segments.sort()
    merged = [segments[0]]

    for cur in segments[1:]:
        prev = merged[-1]
        if cur[0] <= prev[1] + gap:
            merged[-1] = (prev[0], max(prev[1], cur[1]))
        else:
            merged.append(cur)

    return merged


# -----------------------------
# Save clips
# -----------------------------
def save_clips(audio, sr, video_path, segments, base_dir):
    audio_dir = os.path.join(base_dir, "audio")
    video_dir = os.path.join(base_dir, "video")

    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    video = VideoFileClip(video_path)

    for i, (s, e) in enumerate(segments):
        clip = audio[int(s*sr):int(e*sr)]
        sf.write(f"{audio_dir}/clip_{i}.wav", clip, sr)

        sub = video.subclip(s, e)
        sub.write_videofile(f"{video_dir}/clip_{i}.mp4")


# -----------------------------
# Main per model
# -----------------------------
def process_model(video_path, model_type):
    print(f"\nProcessing with {model_type}...\n")

    base_dir = f"outputs/{model_type}"

    processor, model = load_model(models[model_type])

    audio_path = extract_audio(video_path)
    audio, sr = librosa.load(audio_path, sr=16000)

    windows = create_windows(audio, sr)

    scores = []
    segments = []

    for start, end, seg in windows:
        emb = get_embedding(seg, sr, processor, model)

        energy, pitch, zcr = get_prosody(seg, sr)
        audio_score = 0.5*energy + 0.3*pitch + 0.2*zcr

        text_score, hook, word_count, noun_density = analyze_text(seg, sr)

        speech_density = word_count / 10

        virality = (
            0.35 * audio_score +
            0.25 * text_score +
            0.15 * hook +
            0.15 * speech_density +
            0.10 * noun_density
        )

        scores.append(virality)
        segments.append((start/sr, end/sr))

    scores = normalize(np.array(scores))

    threshold = np.percentile(scores, 75)
    selected = [segments[i] for i in range(len(scores)) if scores[i] > threshold]

    merged = merge_segments(selected)

    save_clips(audio, sr, video_path, merged, base_dir)

    # FREE MEMORY (IMPORTANT)
    del model
    torch.cuda.empty_cache()

    print(f"{model_type} DONE.\n")


# -----------------------------
# MAIN
# -----------------------------
def main():
    video_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/videos/142536.mp4"

    for model_type in models.keys():
        process_model(video_path, model_type)


if __name__ == "__main__":
    main()