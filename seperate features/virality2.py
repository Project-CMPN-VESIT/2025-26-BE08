import os
import torch
import librosa
import numpy as np
import soundfile as sf
from moviepy.video.io.VideoFileClip import VideoFileClip
from transformers import Wav2Vec2Model, Wav2Vec2Processor
from sklearn.cluster import KMeans

# -----------------------------
# Setup
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device)
model.eval()

AUDIO_DIR = "viral_2_audio"
VIDEO_DIR = "viral_2_videos"

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)


# -----------------------------
# Extract audio from video
# -----------------------------
def extract_audio_from_video(video_path, audio_path="temp_audio.wav"):
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(audio_path, fps=16000)
    return audio_path


# -----------------------------
# Load audio
# -----------------------------
def load_audio(path, target_sr=16000):
    audio, sr = librosa.load(path, sr=target_sr)
    return audio, sr


# -----------------------------
# Windowing
# -----------------------------
def create_windows(audio, sr, window_size=10, overlap=5):
    win_samples = window_size * sr
    step = (window_size - overlap) * sr

    windows = []
    for start in range(0, len(audio) - win_samples, step):
        end = start + win_samples
        windows.append((start, end, audio[start:end]))

    return windows


# -----------------------------
# Embeddings
# -----------------------------
def extract_embedding(segment, sr):
    inputs = processor(segment, sampling_rate=sr, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        outputs = model(input_values)
        emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

    return emb


# -----------------------------
# Prosody
# -----------------------------
def extract_prosody(segment, sr):
    energy = np.mean(librosa.feature.rms(y=segment))

    pitches, _ = librosa.piptrack(y=segment, sr=sr)
    pitch = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0

    zcr = np.mean(librosa.feature.zero_crossing_rate(segment))

    return energy, pitch, zcr


def normalize(x):
    return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)


# -----------------------------
# Merge overlapping segments
# -----------------------------
def merge_segments(segments, gap_threshold=2):
    if not segments:
        return []

    segments.sort()
    merged = [segments[0]]

    for current in segments[1:]:
        prev = merged[-1]

        # merge if overlapping or close
        if current[0] <= prev[1] + gap_threshold:
            merged[-1] = (prev[0], max(prev[1], current[1]))
        else:
            merged.append(current)

    return merged


# -----------------------------
# Save clips
# -----------------------------
def save_audio_clip(audio, sr, start, end, idx):
    clip = audio[int(start * sr): int(end * sr)]
    path = os.path.join(AUDIO_DIR, f"clip_{idx}.wav")
    sf.write(path, clip, sr)


def save_video_clip(video_path, start, end, idx):
    video = VideoFileClip(video_path)
    subclip = video.subclip(start, end)
    path = os.path.join(VIDEO_DIR, f"clip_{idx}.mp4")
    subclip.write_videofile(path, codec="libx264", audio_codec="aac")


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def process_video(video_path):
    print("Extracting audio...")
    audio_path = extract_audio_from_video(video_path)

    audio, sr = load_audio(audio_path)
    windows = create_windows(audio, sr)

    embeddings = []
    prosody_features = []
    time_segments = []

    print("Processing windows...")
    for start, end, segment in windows:
        emb = extract_embedding(segment, sr)
        energy, pitch, zcr = extract_prosody(segment, sr)

        embeddings.append(emb)
        prosody_features.append([energy, pitch, zcr])
        time_segments.append((start/sr, end/sr))

    embeddings = np.array(embeddings)
    prosody_features = np.array(prosody_features)

    prosody_norm = np.apply_along_axis(normalize, 0, prosody_features)

    excitement_scores = (
        0.5 * prosody_norm[:, 0] +
        0.3 * prosody_norm[:, 1] +
        0.2 * prosody_norm[:, 2]
    )

    # Clustering
    kmeans = KMeans(n_clusters=2, random_state=42)
    labels = kmeans.fit_predict(embeddings)

    cluster_scores = [
        np.mean(excitement_scores[labels == i]) for i in range(2)
    ]
    high_cluster = np.argmax(cluster_scores)

    # Select high-quality segments
    selected_segments = []
    for i, (start, end) in enumerate(time_segments):
        if labels[i] == high_cluster and excitement_scores[i] > 0.7:
            selected_segments.append((start, end))

    # Merge segments
    merged_segments = merge_segments(selected_segments)

    print(f"Final merged segments: {len(merged_segments)}")

    # Save clips
    for idx, (start, end) in enumerate(merged_segments):
        save_audio_clip(audio, sr, start, end, idx)
        save_video_clip(video_path, start, end, idx)

    print("Done! Clips saved.")


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    video_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/videos/137848.mp4"
    process_video(video_path)