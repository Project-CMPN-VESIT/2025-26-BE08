"""
Video Review Analyzer — Transcript-Only Version
Reads existing _transcript.txt files directly, skips video/audio processing.

Requirements:
    pip install tokenizers==0.21.0
    pip install transformers==4.47.0 --no-deps
    pip install huggingface-hub safetensors regex requests pyyaml packaging filelock tqdm
    pip install torch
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
TRANSCRIPT_FOLDER = "./yt_downloads"   # folder where your _transcript.txt files are
OUTPUT_FILE       = "new_review_analysis.txt"
# ─────────────────────────────────────────────────────────────────────────────

# Globals
bart_tokenizer = None
bart_model     = None
sent_tokenizer = None
sent_model     = None
SENT_LABELS    = ["NEGATIVE", "NEUTRAL", "POSITIVE"]


# ── SENTIMENT ─────────────────────────────────────────────────────────────────

def run_sentiment(text: str) -> dict:
    global sent_tokenizer, sent_model
    inputs = sent_tokenizer(text[:512], return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = sent_model(**inputs).logits
    scores = torch.softmax(logits, dim=1)[0]
    best   = scores.argmax().item()
    return {"label": SENT_LABELS[best], "score": float(scores[best])}


# ── SUMMARIZATION ─────────────────────────────────────────────────────────────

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


def build_combined_summary(per_video_summaries: list) -> str:
    """3-pass summarization: individual → combined → final condensation."""
    print("  Pass 2: Combining all summaries...")
    joined   = " ".join(s for s in per_video_summaries if s.strip())
    combined = summarize_text(joined)

    print("  Pass 3: Final condensation...")
    if len(combined.split()) >= 30:
        final = summarize_text(combined)
    else:
        final = combined

    return final


# ── ASPECT SENTIMENT ──────────────────────────────────────────────────────────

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
                try:
                    label = run_sentiment(sent)["label"]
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
            pos_pct = neg_pct = neu_pct = 0.0
        else:
            pos_pct  = round((pos / total) * 100, 1)
            neg_pct  = round((neg / total) * 100, 1)
            neu_pct  = round((neu / total) * 100, 1)
            best_pct = max(pos_pct, neg_pct, neu_pct)
            if pos_pct == best_pct:
                overall = f"✅ Positive ({pos_pct}%)"
            elif neg_pct == best_pct:
                overall = f"❌ Negative ({neg_pct}%)"
            else:
                overall = f"⚖️  Neutral ({neu_pct}%)"

        results[aspect] = {
            "overall":  overall,
            "positive": pos, "negative": neg, "neutral": neu,
            "pos_pct":  pos_pct if total > 0 else 0.0,
            "neg_pct":  neg_pct if total > 0 else 0.0,
            "neu_pct":  neu_pct if total > 0 else 0.0,
            "total":    total,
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
            emoji = "✅" if label == "POSITIVE" else ("❌" if label == "NEGATIVE" else "⚖️")
            tone  = f"{emoji} {label.capitalize()} ({score}% confidence)"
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
        if data["total"] > 0:
            lines.append(
                f"   Breakdown → ✅ {data['pos_pct']:5.1f}%  "
                f"❌ {data['neg_pct']:5.1f}%  "
                f"⚖️  {data['neu_pct']:5.1f}%  "
                f"(total: {data['total']} sentences)"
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

    print("\n🚀 Loading models...\n")

    print("   Loading DistilBART summarizer...")
    bart_tokenizer = BartTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    bart_model     = BartForConditionalGeneration.from_pretrained("sshleifer/distilbart-cnn-12-6")
    bart_model.eval()
    print("✅ Summarizer (DistilBART) loaded")

    print("   Loading sentiment model...")
    sent_tokenizer = AutoTokenizer.from_pretrained(
        "cardiffnlp/twitter-roberta-base-sentiment-latest"
    )
    sent_model = AutoModelForSequenceClassification.from_pretrained(
        "cardiffnlp/twitter-roberta-base-sentiment-latest"
    )
    sent_model.eval()
    print("✅ Sentiment model (RoBERTa) loaded\n")

    # ── Find transcript files ──────────────────────────────────────────────
    txt_files = sorted(glob.glob(os.path.join(TRANSCRIPT_FOLDER, "*_transcript.txt")))

    if not txt_files:
        # Fallback: any .txt file in the folder
        txt_files = sorted(glob.glob(os.path.join(TRANSCRIPT_FOLDER, "*.txt")))

    if not txt_files:
        print(f"❌ No transcript .txt files found in '{TRANSCRIPT_FOLDER}'")
        print("   Expected files named like: video_name_transcript.txt")
        return

    print(f"📁 Found {len(txt_files)} transcript files:\n")
    for f in txt_files:
        print(f"   • {os.path.basename(f)}")
    print()

    # ── Read transcripts ───────────────────────────────────────────────────
    transcripts = []
    video_names = []

    for fpath in txt_files:
        fname = os.path.basename(fpath)
        # Strip _transcript.txt suffix for a clean name
        vname = re.sub(r"_transcript\.txt$", "", fname)
        vname = re.sub(r"\.txt$", "", vname)
        video_names.append(vname)

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read().strip()
            if not text:
                print(f"  ⚠️  Empty file: {fname}")
                transcripts.append("")
            else:
                transcripts.append(text)
                print(f"  ✅ Loaded: {fname} ({len(text.split())} words)")
        except Exception as e:
            print(f"  ⚠️  Could not read {fname}: {e}")
            transcripts.append("")

    print()

    # ── Pass 1: Summarize each transcript ─────────────────────────────────
    print("📝 Pass 1: Summarizing each transcript...")
    per_video_summaries = []
    for i, (name, text) in enumerate(zip(video_names, transcripts), 1):
        print(f"  [{i}/{len(transcripts)}] {name[:60]}")
        if not text.strip():
            per_video_summaries.append("")
            continue
        try:
            s = summarize_text(text)
        except Exception as e:
            print(f"  ⚠️  Failed: {e}")
            s = text[:300]
        per_video_summaries.append(s)

    # ── Pass 2 + 3: Combined summary ──────────────────────────────────────
    print("\n📝 Building final combined summary (3-pass)...")
    try:
        combined_summary = build_combined_summary(per_video_summaries)
    except Exception as e:
        print(f"  ⚠️  Combined summary failed: {e}")
        combined_summary = " ".join(s for s in per_video_summaries if s)[:500]
    print(f"  ✅ Final summary ready ({len(combined_summary.split())} words)\n")

    # ── Aspect Sentiment ───────────────────────────────────────────────────
    print("🔍 Running aspect-based sentiment (all sentences → RoBERTa)...")
    valid_transcripts = [t for t in transcripts if t.strip()]
    aspect_results    = aspect_sentiment(valid_transcripts)
    print("  ✅ Done\n")

    # ── Comparison ─────────────────────────────────────────────────────────
    print("🆚 Comparing reviews...")
    comparisons = compare_reviews(video_names, per_video_summaries)
    print("  ✅ Done\n")

    # ── Report ─────────────────────────────────────────────────────────────
    report = build_report(combined_summary, aspect_results, comparisons)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"✅ Analysis complete! Report saved to: {OUTPUT_FILE}\n")
    print(report)


if __name__ == "__main__":
    main()