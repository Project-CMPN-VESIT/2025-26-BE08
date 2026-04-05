"""
Video Review Analyzer Pipeline
Requirements:
    pip install openai-whisper torch moviepy sentencepiece accelerate
    pip install tokenizers==0.21.0
    pip install transformers==4.47.0 --no-deps
    pip install huggingface-hub safetensors regex requests pyyaml packaging filelock tqdm
    ffmpeg must be installed: https://ffmpeg.org/download.html
"""

import os
import glob
import re
import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import (
    BartForConditionalGeneration,
    BartTokenizer,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
VIDEO_FOLDER  = "./yt_downloads"
OUTPUT_FILE   = "review_analysis.txt"
WHISPER_MODEL = "base"   # tiny | base | small | medium
# ─────────────────────────────────────────────────────────────────────────────

# Globals — set in main() after model load
bart_tokenizer = None
bart_model     = None
sent_tokenizer = None
sent_model     = None
SENT_LABELS    = ["NEGATIVE", "NEUTRAL", "POSITIVE"]


# ── SENTIMENT (direct, no pipeline) ──────────────────────────────────────────

def run_sentiment(text: str) -> dict:
    """Run sentiment on a single string. Returns {label, score}."""
    global sent_tokenizer, sent_model
    inputs = sent_tokenizer(text[:512], return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = sent_model(**inputs).logits
    scores = torch.softmax(logits, dim=1)[0]
    best   = scores.argmax().item()
    return {"label": SENT_LABELS[best], "score": float(scores[best])}


# ── AUDIO / TRANSCRIPTION ─────────────────────────────────────────────────────

def extract_audio(video_path: str) -> str:
    from moviepy.editor import VideoFileClip
    audio_path = video_path.rsplit(".", 1)[0] + ".wav"
    if os.path.exists(audio_path):
        print(f"  [skip] Audio already exists: {os.path.basename(audio_path)}")
        return audio_path
    print(f"  Extracting audio from {os.path.basename(video_path)} ...")
    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(audio_path, verbose=False, logger=None)
    clip.close()
    return audio_path


def transcribe_audio(audio_path: str, whisper_model) -> str:
    print(f"  Transcribing {os.path.basename(audio_path)} ...")
    result = whisper_model.transcribe(audio_path, fp16=False)
    return result["text"].strip()


# ── SUMMARIZATION (direct BART, no pipeline) ──────────────────────────────────

def chunk_text(text: str, max_words: int = 400) -> list:
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def summarize_text(text: str) -> str:
    global bart_tokenizer, bart_model
    chunks    = chunk_text(text, max_words=400)
    summaries = []
    for chunk in chunks:
        if len(chunk.split()) < 30:
            continue
        inputs = bart_tokenizer(
            chunk, return_tensors="pt", max_length=1024, truncation=True
        )
        with torch.no_grad():
            ids = bart_model.generate(
                inputs["input_ids"],
                max_length=150,
                min_length=40,
                length_penalty=2.0,
                num_beams=4,
                early_stopping=True,
            )
        summary = bart_tokenizer.decode(ids[0], skip_special_tokens=True)
        summaries.append(summary)
    return " ".join(summaries) if summaries else text[:500]


# ── ASPECT-BASED SENTIMENT ────────────────────────────────────────────────────

ASPECTS = {
    "Display":      ["screen", "display", "brightness", "refresh", "amoled", "resolution", "panel"],
    "Performance":  ["performance", "fast", "speed", "lag", "snapdragon", "processor", "chip", "benchmark", "smooth"],
    "Battery":      ["battery", "charging", "mah", "drain", "life", "fast charge", "wireless"],
    "Camera":       ["camera", "photo", "video", "zoom", "lens", "megapixel", "portrait", "night mode", "selfie"],
    "Design/Build": ["design", "build", "premium", "glass", "metal", "weight", "thin", "feel", "grip"],
    "Software":     ["software", "android", "ui", "one ui", "update", "feature", "bloat", "app"],
    "Price/Value":  ["price", "value", "worth", "expensive", "cheap", "cost", "money", "budget"],
    "Audio":        ["speaker", "audio", "sound", "loud", "dolby", "earphone"],
}

POSITIVE_WORDS = {
    "great","good","excellent","amazing","love","best","smooth","fast","stunning",
    "impressive","fantastic","solid","crisp","bright","clean","responsive",
    "efficient","powerful","perfect","outstanding","beautiful","brilliant","enjoy",
    "incredible","superb","wonderful","nice","awesome","sharp","clear",
}
NEGATIVE_WORDS = {
    "bad","poor","disappointing","slow","lag","issue","problem","overheat",
    "expensive","worse","terrible","awful","mediocre","limited","weak",
    "annoying","frustrating","fails","broken","hate","dislike","concern","lacking",
    "blurry","dim","sluggish","buggy","crash","glitch","underwhelming",
}


def aspect_sentiment(transcripts: list) -> dict:
    results = {}
    for aspect, keywords in ASPECTS.items():
        pos, neg, neu = 0, 0, 0
        evidence = []

        for text in transcripts:
            sentences = re.split(r'[.!?]', text)
            for sent in sentences:
                sent_lower = sent.lower()
                if not any(kw in sent_lower for kw in keywords):
                    continue
                sent = sent.strip()
                if not sent or len(sent.split()) < 4:
                    continue

                has_pos = any(w in sent_lower for w in POSITIVE_WORDS)
                has_neg = any(w in sent_lower for w in NEGATIVE_WORDS)

                if has_pos and not has_neg:
                    label = "POSITIVE"
                elif has_neg and not has_pos:
                    label = "NEGATIVE"
                else:
                    try:
                        out   = run_sentiment(sent)
                        label = out["label"]
                    except Exception:
                        label = "NEUTRAL"

                if label == "POSITIVE":
                    pos += 1
                elif label == "NEGATIVE":
                    neg += 1
                else:
                    neu += 1

                if len(evidence) < 2:
                    evidence.append(f'"{sent[:120]}"')

        total = pos + neg + neu
        if total == 0:
            overall = "⚪ Not mentioned"
        elif pos >= neg * 2:
            overall = "✅ Positive"
        elif neg >= pos * 2:
            overall = "❌ Negative"
        else:
            overall = "⚖️  Mixed"

        results[aspect] = {
            "overall":  overall,
            "positive": pos,
            "negative": neg,
            "neutral":  neu,
            "evidence": evidence,
        }
    return results


# ── COMPARISON ────────────────────────────────────────────────────────────────

def compare_reviews(video_names: list, summaries: list) -> list:
    comparisons = []
    for name, summary in zip(video_names, summaries):
        if not summary:
            continue
        try:
            out   = run_sentiment(summary[:512])
            label = out["label"]
            score = round(out["score"] * 100, 1)
            if label == "POSITIVE":
                emoji = "✅"
            elif label == "NEGATIVE":
                emoji = "❌"
            else:
                emoji = "⚖️"
            tone = f"{emoji} {label.capitalize()} ({score}% confidence)"
        except Exception:
            tone = "❓ Unknown"

        comparisons.append({
            "video":   name,
            "tone":    tone,
            "summary": summary[:350] + ("..." if len(summary) > 350 else ""),
        })
    return comparisons


# ── REPORT ────────────────────────────────────────────────────────────────────

def build_report(combined_summary: str, aspect_results: dict, comparisons: list) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("          PRODUCT REVIEW ANALYSIS REPORT")
    lines.append("=" * 70)

    lines.append("\n\n📋 SECTION 1: COMBINED SUMMARY")
    lines.append("-" * 50)
    lines.append(combined_summary)

    lines.append("\n\n📊 SECTION 2: ASPECT-BASED SENTIMENT ANALYSIS")
    lines.append("-" * 50)
    for aspect, data in aspect_results.items():
        lines.append(f"\n🔹 {aspect:15s} → {data['overall']}")
        lines.append(
            f"   Mentions  → ✅ Positive: {data['positive']:3d}  "
            f"❌ Negative: {data['negative']:3d}  ⚖️  Neutral: {data['neutral']:3d}"
        )
        for ev in data["evidence"]:
            lines.append(f"   └─ {ev}")

    lines.append("\n\n🆚 SECTION 3: COMPARISON ACROSS ALL REVIEWS")
    lines.append("-" * 50)
    for i, c in enumerate(comparisons, 1):
        lines.append(f"\n[{i:02d}] {c['video'][:65]}")
        lines.append(f"      Tone    : {c['tone']}")
        lines.append(f"      Summary : {c['summary']}")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    global bart_tokenizer, bart_model, sent_tokenizer, sent_model

    print("\n🚀 Loading models (first run downloads ~1-2 GB)...\n")

    # 1. Whisper
    import whisper
    whisper_model = whisper.load_model(WHISPER_MODEL)
    print(f"✅ Whisper '{WHISPER_MODEL}' loaded")

    # 2. DistilBART summarizer — direct, no pipeline
    print("   Loading DistilBART summarizer...")
    bart_tokenizer = BartTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    bart_model     = BartForConditionalGeneration.from_pretrained("sshleifer/distilbart-cnn-12-6")
    bart_model.eval()
    print("✅ Summarizer (DistilBART) loaded")

    # 3. RoBERTa sentiment — direct, no pipeline
    print("   Loading sentiment model...")
    sent_tokenizer = AutoTokenizer.from_pretrained(
        "cardiffnlp/twitter-roberta-base-sentiment-latest"
    )
    sent_model = AutoModelForSequenceClassification.from_pretrained(
        "cardiffnlp/twitter-roberta-base-sentiment-latest"
    )
    sent_model.eval()
    print("✅ Sentiment model (RoBERTa) loaded\n")

    # ── Find videos ────────────────────────────────────────────────────────
    video_exts = ["*.mp4", "*.mkv", "*.webm", "*.avi", "*.mov"]
    videos = []
    for ext in video_exts:
        videos.extend(glob.glob(os.path.join(VIDEO_FOLDER, ext)))
    videos = sorted(videos)

    if not videos:
        print(f"❌ No videos found in '{VIDEO_FOLDER}'. Check VIDEO_FOLDER path!")
        return

    print(f"📁 Found {len(videos)} videos\n")

    # ── Transcribe ─────────────────────────────────────────────────────────
    transcripts = []
    video_names = []

    for idx, vpath in enumerate(videos, 1):
        vname = os.path.splitext(os.path.basename(vpath))[0]
        video_names.append(vname)
        print(f"[{idx}/{len(videos)}] {vname[:65]}")
        try:
            audio = extract_audio(vpath)
            text  = transcribe_audio(audio, whisper_model)
            transcripts.append(text)
            transcript_path = vpath.rsplit(".", 1)[0] + "_transcript.txt"
            with open(transcript_path, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"  ✅ Done ({len(text.split())} words)\n")
        except Exception as e:
            print(f"  ⚠️  Skipped due to error: {e}\n")
            transcripts.append("")

    # ── Summarize ──────────────────────────────────────────────────────────
    print("📝 Summarizing each review...")
    per_video_summaries = []
    for i, (name, text) in enumerate(zip(video_names, transcripts), 1):
        print(f"  [{i}/{len(transcripts)}] {name[:60]}")
        if not text.strip():
            per_video_summaries.append("")
            continue
        try:
            s = summarize_text(text)
        except Exception as e:
            print(f"  ⚠️  Summarization failed: {e}")
            s = text[:300]
        per_video_summaries.append(s)

    print("\n📝 Building combined summary from all reviews...")
    all_text = " ".join(s for s in per_video_summaries if s.strip())
    try:
        combined_summary = summarize_text(all_text)
    except Exception as e:
        print(f"  ⚠️  Combined summary failed: {e}")
        combined_summary = all_text[:500]

    # ── Aspect Sentiment ───────────────────────────────────────────────────
    print("\n🔍 Running aspect-based sentiment analysis...")
    valid_transcripts = [t for t in transcripts if t.strip()]
    aspect_results    = aspect_sentiment(valid_transcripts)

    # ── Comparison ─────────────────────────────────────────────────────────
    print("\n🆚 Comparing reviews...")
    comparisons = compare_reviews(video_names, per_video_summaries)

    # ── Save & Print Report ────────────────────────────────────────────────
    report = build_report(combined_summary, aspect_results, comparisons)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n✅ Analysis complete! Report saved to: {OUTPUT_FILE}\n")
    print(report)


if __name__ == "__main__":
    main()