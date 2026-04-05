"""
Product Video Creator Pipeline
- Uses YOLO to filter out frames with people (influencers)
- Keeps only product-focused frames
- Combines into single clip
- Adds TTS audio from review_analysis.txt summary
- Matches video duration to audio length

Requirements:
    pip install ultralytics moviepy transformers torch soundfile numpy opencv-python
    pip install sentencepiece accelerate pandas pyarrow requests
"""

import os
import re
import cv2
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────
VIDEO_FOLDER         = "./yt_downloads"
ANALYSIS_FILE        = "review_analysis.txt"
OUTPUT_VIDEO         = "product_highlight.mp4"
TEMP_FOLDER          = "./temp_clips"

PERSON_CLASS_ID      = 0
PERSON_CONF_THRESH   = 0.45
PERSON_AREA_THRESH   = 0.15

TARGET_FPS           = 24
TARGET_WIDTH         = 1280
TARGET_HEIGHT        = 720

MIN_SEGMENT_FRAMES   = 12
# ─────────────────────────────────────────────────────────────────────────────


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ── STEP 1: EXTRACT SUMMARY ───────────────────────────────────────────────────

def extract_summary(filepath: str) -> str:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Analysis file not found: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    m = re.search(
        r"SECTION 1: COMBINED SUMMARY\s*[-=]+\s*(.*?)\s*(?=SECTION 2|={5,}|$)",
        content, re.DOTALL
    )
    if m:
        summary = m.group(1).strip()
        summary = re.sub(r"[^\x00-\x7F]+", " ", summary)
        return summary
    raise ValueError("Could not find summary section in analysis file.")


# ── STEP 2: GENERATE TTS ─────────────────────────────────────────────────────

def get_speaker_embedding(temp_folder: str) -> torch.Tensor:
    """Get speaker embedding — tries download, falls back to synthetic."""
    import numpy as np

    emb_cache = os.path.join(temp_folder, "speaker_emb.npy")

    if os.path.exists(emb_cache):
        try:
            xvector = np.load(emb_cache)
            if xvector.shape == (512,):
                print("  ✅ Speaker embedding loaded from cache")
                return torch.tensor(xvector).unsqueeze(0)
        except Exception:
            os.remove(emb_cache)

    # Try downloading a small .npy embedding
    try:
        import requests
        npy_url = (
            "https://huggingface.co/mechanicalsea/speecht5-vc/resolve/main"
            "/manifest/utils/embed/cmu_us_bdl_arctic-wav-arctic_a0009.npy"
        )
        print("  Downloading speaker embedding (~3KB)...")
        r = requests.get(npy_url, timeout=15)
        r.raise_for_status()
        with open(emb_cache, "wb") as f:
            f.write(r.content)
        xvector = np.load(emb_cache)
        if xvector.shape == (512,):
            print("  ✅ Speaker embedding downloaded")
            return torch.tensor(xvector).unsqueeze(0)
    except Exception as e:
        print(f"  ⚠️  Download failed ({e}), using synthetic embedding...")

    # Fallback: deterministic neutral embedding
    rng     = np.random.default_rng(seed=42)
    xvector = rng.standard_normal(512).astype(np.float32)
    xvector = xvector / (np.linalg.norm(xvector) + 1e-9)
    np.save(emb_cache, xvector)
    print("  ✅ Using synthetic speaker embedding")
    return torch.tensor(xvector).unsqueeze(0)


def chunk_summary(text: str, max_chars: int = 500) -> list:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) < max_chars:
            current += " " + s
        else:
            if current.strip():
                chunks.append(current.strip())
            current = s
    if current.strip():
        chunks.append(current.strip())
    return chunks if chunks else [text[:max_chars]]


def generate_tts(text: str, output_path: str, temp_folder: str) -> float:
    """
    Generate TTS using microsoft/speecht5_tts.
    Returns audio duration in seconds.
    """
    import soundfile as sf
    from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan

    print("  Loading TTS model (SpeechT5)...")
    processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
    tts_model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
    vocoder   = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
    tts_model.eval()
    vocoder.eval()

    speaker_embedding = get_speaker_embedding(temp_folder)

    chunks    = chunk_summary(text)
    all_audio = []

    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if not chunk:
            continue
        print(f"  Synthesizing chunk {i+1}/{len(chunks)} ...")
        try:
            inputs = processor(text=chunk, return_tensors="pt")
            with torch.no_grad():
                speech = tts_model.generate_speech(
                    inputs["input_ids"],
                    speaker_embedding,
                    vocoder=vocoder,
                )
            all_audio.append(speech.numpy())
            # Short silence between chunks
            all_audio.append(np.zeros(int(16000 * 0.3), dtype=np.float32))
        except Exception as e:
            print(f"  ⚠️  Chunk {i+1} failed: {e}, skipping...")

    if not all_audio:
        raise RuntimeError("TTS produced no audio output.")

    audio_np = np.concatenate(all_audio)
    sf.write(output_path, audio_np, samplerate=16000)

    duration = len(audio_np) / 16000
    print(f"  ✅ TTS audio saved ({duration:.1f}s) → {output_path}")
    return duration


# ── STEP 3: YOLO FRAME FILTERING ─────────────────────────────────────────────

def has_prominent_person(frame: np.ndarray, yolo_model) -> bool:
    h, w    = frame.shape[:2]
    frame_area = h * w
    results = yolo_model(
        frame,
        classes=[PERSON_CLASS_ID],
        conf=PERSON_CONF_THRESH,
        verbose=False,
    )
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        person_area = (x2 - x1) * (y2 - y1)
        if person_area / frame_area > PERSON_AREA_THRESH:
            return True
    return False


def extract_product_segments(video_path: str, yolo_model):
    """
    Scan video and return (segments, fps).
    segments = list of (start_frame, end_frame) tuples.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠️  Cannot open: {video_path}")
        return [], 24.0

    fps         = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_every = max(1, int(fps / 4))  # sample 4x per second

    print(f"  Scanning {os.path.basename(video_path)} "
          f"({total} frames @ {fps:.1f}fps, sampling every {sample_every} frames)...")

    product_frames = []
    frame_idx      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every == 0:
            try:
                if not has_prominent_person(frame, yolo_model):
                    product_frames.append(frame_idx)
            except Exception:
                pass
        frame_idx += 1

    cap.release()

    if not product_frames:
        print(f"  ⚠️  No product-only frames found.")
        return [], fps

    # Build contiguous segments from sampled frame indices
    segments  = []
    seg_start = product_frames[0]
    prev      = product_frames[0]

    for fi in product_frames[1:]:
        if fi - prev > sample_every * 3:
            if prev - seg_start >= MIN_SEGMENT_FRAMES:
                segments.append((seg_start, prev))
            seg_start = fi
        prev = fi
    if prev - seg_start >= MIN_SEGMENT_FRAMES:
        segments.append((seg_start, prev))

    total_product = sum(e - s for s, e in segments)
    print(f"  ✅ {len(segments)} product segments found "
          f"({total_product / fps:.1f}s of product footage)")
    return segments, fps


def write_segment_clip(video_path: str, segments: list,
                       src_fps: float, out_path: str) -> int:
    """Write only product-segment frames to a new clip. Returns frame count."""
    if not segments:
        return 0

    # Build set of valid frame indices
    seg_set = set()
    for s, e in segments:
        for fi in range(s, e + 1):
            seg_set.add(fi)

    cap    = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = None
    written = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in seg_set:
            frame = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))
            if out is None:
                out = cv2.VideoWriter(
                    out_path, fourcc, TARGET_FPS,
                    (TARGET_WIDTH, TARGET_HEIGHT)
                )
            out.write(frame)
            written += 1
        frame_idx += 1

    cap.release()
    if out:
        out.release()
    return written


# ── STEP 4: COMBINE CLIPS + AUDIO ────────────────────────────────────────────

def combine_clips_with_audio(clip_paths: list, audio_path: str,
                              audio_duration: float, output_path: str):
    from moviepy.editor import (
        VideoFileClip, AudioFileClip, concatenate_videoclips
    )

    print("  Loading clips for final combine...")
    clips = []
    for p in clip_paths:
        if os.path.exists(p) and os.path.getsize(p) > 0:
            try:
                clips.append(VideoFileClip(p))
            except Exception as e:
                print(f"  ⚠️  Skipping {p}: {e}")

    if not clips:
        raise RuntimeError("No valid clips to combine!")

    combined          = concatenate_videoclips(clips, method="compose")
    total_video_dur   = combined.duration
    print(f"  Total product footage : {total_video_dur:.1f}s")
    print(f"  Audio duration        : {audio_duration:.1f}s")

    # Loop if video shorter than audio
    if total_video_dur < audio_duration:
        loops = int(np.ceil(audio_duration / total_video_dur))
        print(f"  Looping video {loops}x to cover audio length...")
        combined = concatenate_videoclips([combined] * loops, method="compose")

    # Trim to exact audio length
    combined = combined.subclip(0, audio_duration)

    # Attach TTS audio
    audio    = AudioFileClip(audio_path)
    combined = combined.set_audio(audio)

    print(f"  Writing final video ({audio_duration:.1f}s) ...")
    combined.write_videofile(
        output_path,
        fps=TARGET_FPS,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile="temp_audio_mux.m4a",
        remove_temp=True,
        logger=None,
    )

    for c in clips:
        try:
            c.close()
        except Exception:
            pass
    try:
        combined.close()
        audio.close()
    except Exception:
        pass

    print(f"  ✅ Final video saved → {output_path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    import glob
    from ultralytics import YOLO

    ensure_dir(TEMP_FOLDER)

    # ── Load YOLO ──────────────────────────────────────────────────────────
    print("\n🚀 Loading YOLO model (yolov8n — ~6MB)...")
    yolo = YOLO("yolov8n.pt")
    print("✅ YOLO loaded\n")

    # ── Step 1: Extract summary ────────────────────────────────────────────
    print("📄 Extracting summary from analysis file...")
    summary = extract_summary(ANALYSIS_FILE)
    print(f"  ✅ Summary extracted ({len(summary.split())} words)\n")

    # ── Step 2: TTS ────────────────────────────────────────────────────────
    tts_path = os.path.join(TEMP_FOLDER, "summary_tts.wav")
    print("🔊 Generating TTS audio...")
    audio_duration = generate_tts(summary, tts_path, TEMP_FOLDER)
    print()

    # ── Step 3: Scan videos + filter ──────────────────────────────────────
    video_exts = ["*.mp4", "*.mkv", "*.webm", "*.avi", "*.mov"]
    videos = []
    for ext in video_exts:
        videos.extend(glob.glob(os.path.join(VIDEO_FOLDER, ext)))
    videos = sorted(videos)

    if not videos:
        print(f"❌ No videos found in '{VIDEO_FOLDER}'")
        return

    print(f"📁 Found {len(videos)} videos\n")

    clip_paths = []
    for idx, vpath in enumerate(videos, 1):
        vname = os.path.splitext(os.path.basename(vpath))[0]
        print(f"[{idx}/{len(videos)}] {vname[:65]}")

        segments, src_fps = extract_product_segments(vpath, yolo)
        if not segments:
            print()
            continue

        clip_out = os.path.join(TEMP_FOLDER, f"clip_{idx:02d}.mp4")
        written  = write_segment_clip(vpath, segments, src_fps, clip_out)

        if written > 0:
            clip_paths.append(clip_out)
            print(f"  ✅ Clip saved ({written} frames → {written/TARGET_FPS:.1f}s)\n")
        else:
            print(f"  ⚠️  No frames written for this video\n")

    if not clip_paths:
        print("❌ No product clips extracted from any video!")
        return

    # ── Step 4: Combine + audio ────────────────────────────────────────────
    print(f"🎬 Combining {len(clip_paths)} clips + TTS audio...")
    combine_clips_with_audio(clip_paths, tts_path, audio_duration, OUTPUT_VIDEO)

    print(f"\n✅ All done!")
    print(f"   Output  : {OUTPUT_VIDEO}")
    print(f"   Duration: {audio_duration:.1f}s")
    print(f"   Clips used: {len(clip_paths)}/{len(videos)}")


if __name__ == "__main__":
    main()