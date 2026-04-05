# import numpy as np
# import librosa
# from transformers import pipeline

# # Load model
# classifier = pipeline(
#     "audio-classification",
#     model="Supreeta03/wav2vec2-base-sentiment-analysis-CREMA"
# )

# def load_audio(file_path, sr=16000):
#     audio, _ = librosa.load(file_path, sr=sr)
#     return audio


# def split_audio(audio, sr=16000, chunk_duration=5):
#     chunk_size = sr * chunk_duration
#     chunks = []

#     for i in range(0, len(audio), chunk_size):
#         chunk = audio[i:i + chunk_size]
#         if len(chunk) == chunk_size:
#             chunks.append((i, chunk))  # (start_index, chunk)

#     return chunks


# def compute_energy(chunk):
#     return np.mean(np.abs(chunk))


# def score_chunk(chunk):
#     # Sentiment
#     result = classifier(chunk)[0]
#     sentiment_score = result['score']

#     # Energy
#     energy = compute_energy(chunk)

#     # Combine (tweak weights if needed)
#     final_score = (0.7 * sentiment_score) + (0.3 * energy)

#     return final_score, result['label'], sentiment_score, energy


# def find_viral_part(file_path):
#     sr = 16000
#     audio = load_audio(file_path, sr)

#     chunks = split_audio(audio, sr, chunk_duration=5)

#     best_chunk = None
#     best_score = -1

#     for start_idx, chunk in chunks:
#         score, label, sent_score, energy = score_chunk(chunk)

#         if score > best_score:
#             best_score = score
#             best_chunk = {
#                 "start_sec": start_idx / sr,
#                 "end_sec": (start_idx / sr) + 5,
#                 "label": label,
#                 "sentiment_score": sent_score,
#                 "energy": energy,
#                 "final_score": score,
#                 "audio": chunk
#             }

#     return best_chunk


# def save_clip(chunk_audio, sr, output_path):
#     import soundfile as sf
#     sf.write(output_path, chunk_audio, sr)


# if __name__ == "__main__":
#     file_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/audio/137848.mp3"

#     result = find_viral_part(file_path)

#     print("\n🔥 Most Viral Segment:")
#     print(f"Start: {result['start_sec']:.2f}s")
#     print(f"End: {result['end_sec']:.2f}s")
#     print(f"Emotion: {result['label']}")
#     print(f"Score: {result['final_score']:.3f}")

#     # Save the best clip
#     save_clip(result["audio"], 16000, "viral_clip.wav")


# import os
# import numpy as np
# import librosa
# import soundfile as sf
# from transformers import pipeline

# # Load model
# classifier = pipeline(
#     "audio-classification",
#     model="Supreeta03/wav2vec2-base-sentiment-analysis-CREMA"
# )


# def load_audio(file_path, sr=16000):
#     audio, _ = librosa.load(file_path, sr=sr)
#     return audio


# def split_audio(audio, sr=16000, chunk_duration=5):
#     chunk_size = sr * chunk_duration
#     chunks = []

#     for i in range(0, len(audio), chunk_size):
#         chunk = audio[i:i + chunk_size]
#         if len(chunk) == chunk_size:
#             chunks.append((i, chunk))

#     return chunks


# def compute_energy(chunk):
#     return np.mean(np.abs(chunk))


# def score_chunk(chunk):
#     result = classifier(chunk)[0]
#     sentiment_score = result['score']
#     label = result['label']

#     energy = compute_energy(chunk)

#     # Weighted score
#     final_score = (0.7 * sentiment_score) + (0.3 * energy)

#     return final_score, label, sentiment_score, energy


# def find_top_viral_parts(file_path, top_k=5):
#     sr = 16000
#     audio = load_audio(file_path, sr)
#     chunks = split_audio(audio, sr, chunk_duration=5)

#     results = []

#     for start_idx, chunk in chunks:
#         score, label, sent_score, energy = score_chunk(chunk)

#         results.append({
#             "start_sec": start_idx / sr,
#             "end_sec": (start_idx / sr) + 5,
#             "label": label,
#             "sentiment_score": sent_score,
#             "energy": energy,
#             "final_score": score,
#             "audio": chunk
#         })

#     # Sort by score (descending)
#     results = sorted(results, key=lambda x: x["final_score"], reverse=True)

#     return results[:top_k]


# def save_clips(segments, sr=16000, folder="viral_audio"):
#     os.makedirs(folder, exist_ok=True)

#     for i, seg in enumerate(segments):
#         filename = os.path.join(folder, f"viral_{i+1}.wav")
#         sf.write(filename, seg["audio"], sr)


# if __name__ == "__main__":
#     file_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/audio/137848.mp3"

#     top_segments = find_top_viral_parts(file_path, top_k=5)

#     print("\n🔥 Top 5 Viral Segments:\n")

#     for i, seg in enumerate(top_segments):
#         print(f"{i+1}. Start: {seg['start_sec']:.2f}s | End: {seg['end_sec']:.2f}s")
#         print(f"   Emotion: {seg['label']}")
#         print(f"   Score: {seg['final_score']:.3f}\n")

#     # Save clips
#     save_clips(top_segments)

#     print("✅ Saved top 5 clips in 'viral_audio/' folder")



import os
import numpy as np
import librosa
import soundfile as sf
import whisper
from transformers import pipeline

# ---------------- LOAD MODELS ---------------- #

print("Loading models...")

classifier = pipeline(
    "audio-classification",
    model="Supreeta03/wav2vec2-base-sentiment-analysis-CREMA"
)

whisper_model = whisper.load_model("base")  # use "small" for better accuracy


# ---------------- AUDIO ---------------- #

def load_audio(file_path, sr=16000):
    audio, _ = librosa.load(file_path, sr=sr)
    return audio


# ---------------- HOOK DETECTION ---------------- #

HOOK_KEYWORDS = [
    "wait for it", "listen", "this is crazy", "you won't believe",
    "watch this", "this changed", "i found", "shocking", "insane",
    "no way", "what happened next", "unbelievable"
]

def hook_score(text):
    text = text.lower()
    score = 0

    for kw in HOOK_KEYWORDS:
        if kw in text:
            score += 1.0

    # bonus for short punchy sentences
    if len(text.split()) < 12:
        score += 0.5

    return score


# ---------------- ENERGY ---------------- #

def energy_score(audio):
    return np.mean(np.abs(audio))


# ---------------- MAIN PIPELINE ---------------- #

def analyze_audio(file_path):
    sr = 16000
    audio = load_audio(file_path, sr)

    print("Running transcription...")
    result = whisper_model.transcribe(file_path)

    segments = result["segments"]

    candidates = []

    for seg in segments:
        start = seg["start"]
        end = seg["end"]
        text = seg["text"]

        if end - start < 2:
            continue

        # extract audio chunk
        chunk = audio[int(start * sr):int(end * sr)]

        if len(chunk) < sr * 2:
            continue

        # sentiment
        try:
            sentiment = classifier(chunk)[0]
        except:
            continue

        sentiment_score = sentiment["score"]
        label = sentiment["label"]

        # energy
        energy = energy_score(chunk)

        # hook score
        h_score = hook_score(text)

        # FINAL SCORE (balanced)
        final_score = (
            0.5 * sentiment_score +
            0.3 * energy +
            0.8 * h_score
        )

        candidates.append({
            "start": start,
            "end": end,
            "text": text,
            "label": label,
            "score": final_score,
            "audio": chunk
        })

    return candidates


# ---------------- SELECTION ---------------- #

def select_top_segments(candidates, top_k=5, min_gap=20):
    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)

    selected = []

    for cand in candidates:
        if len(selected) >= top_k:
            break

        too_close = False
        for sel in selected:
            if abs(cand["start"] - sel["start"]) < min_gap:
                too_close = True
                break

        if too_close:
            continue

        if cand["score"] < 0.4:
            continue

        selected.append(cand)

    return selected


# ---------------- SAVE ---------------- #

def save_segments(segments, sr=16000, folder="viral_audio"):
    os.makedirs(folder, exist_ok=True)

    for i, seg in enumerate(segments):
        path = os.path.join(folder, f"viral_v2_{i+1}.wav")
        sf.write(path, seg["audio"], sr)


# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    file_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/audio/137848.mp3"

    candidates = analyze_audio(file_path)
    top_segments = select_top_segments(candidates)

    print("\n🔥 V2 Viral Segments:\n")

    for i, seg in enumerate(top_segments):
        print(f"{i+1}. {seg['start']:.2f}s → {seg['end']:.2f}s")
        print(f"   Emotion: {seg['label']}")
        print(f"   Text: {seg['text'].strip()}")
        print(f"   Score: {seg['score']:.3f}\n")

    save_segments(top_segments)

    print("✅ Saved in 'viral_audio/'")