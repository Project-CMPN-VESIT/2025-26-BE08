# youtube_summarizer.py
# -*- coding: utf-8 -*-

"""
YouTube Video Summarization Script
1. Download YouTube audio
2. Transcribe audio using Whisper
3. Summarize text using Transformers
"""

import os
from pathlib import Path
from pytube import YouTube
import whisper
from transformers import pipeline, AutoTokenizer
import re

# -----------------------
# 1. Download audio from YouTube
# -----------------------
def download_audio(video_url: str, output_filename: str = "ytaudio.m4a") -> str:
    yt = YouTube(video_url)
    # get best audio
    stream = yt.streams.filter(only_audio=True).first()
    out_path = stream.download(filename=output_filename)
    print(f"Audio downloaded: {out_path}")
    return out_path

# -----------------------
# 2. Transcribe audio using Whisper
# -----------------------
def transcribe_audio(audio_path: str, model_size: str = "base") -> str:
    model = whisper.load_model(model_size)
    result = model.transcribe(audio_path)
    transcript = result["text"]
    print(f"Transcription completed, length: {len(transcript)} chars")
    return transcript

# -----------------------
# 3. Helper functions for long text summarization
# -----------------------
def split_into_sentences(text):
    sentences = re.split(r'(?<=[\.\?\!])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

def chunk_text_by_tokens(text, tokenizer, max_tokens=512, min_sentences_per_chunk=1):
    sentences = split_into_sentences(text)
    chunks = []
    cur = []
    cur_tokens = 0

    for sent in sentences:
        sent_tokens = len(tokenizer.encode(sent, add_special_tokens=False))
        if sent_tokens > max_tokens:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
                cur_tokens = 0
            chunks.append(sent)
            continue

        if cur_tokens + sent_tokens > max_tokens and cur:
            chunks.append(" ".join(cur))
            cur = [sent]
            cur_tokens = sent_tokens
        else:
            cur.append(sent)
            cur_tokens += sent_tokens

    if cur:
        chunks.append(" ".join(cur))

    # Merge last chunk if too small
    if len(chunks) > 1 and len(split_into_sentences(chunks[-1])) < min_sentences_per_chunk:
        chunks[-2] = chunks[-2] + " " + chunks[-1]
        chunks.pop()

    return chunks

def summarize_long_text(text, model_name="Falconsai/text_summarization",
                        chunk_max_tokens=None, chunk_summary_max_length=200,
                        final_summary_min_length=20, final_summary_max_length=40):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    summarizer = pipeline("summarization", model=model_name)

    model_max = tokenizer.model_max_length if tokenizer.model_max_length and tokenizer.model_max_length < 10**6 else 512
    if chunk_max_tokens is None:
        chunk_max_tokens = int(model_max * 0.9)

    chunks = chunk_text_by_tokens(text, tokenizer, max_tokens=chunk_max_tokens)
    chunk_summaries = []
    for chunk in chunks:
        out = summarizer(chunk,
                         max_length=chunk_summary_max_length,
                         min_length=50,
                         do_sample=False,
                         truncation=True)
        chunk_summaries.append(out[0]["summary_text"])

    combined = " ".join(chunk_summaries)
    combined_tokens = len(tokenizer.encode(combined, add_special_tokens=False))
    if combined_tokens > chunk_max_tokens:
        final_out = summarizer(combined,
                               max_length=final_summary_max_length,
                               min_length=final_summary_min_length,
                               do_sample=False,
                               truncation=True)
        final_summary = final_out[0]['summary_text']
    else:
        final_summary = combined

    return final_summary, chunk_summaries

# -----------------------
# 4. Main execution
# -----------------------
def main():
    # Example YouTube video
    VIDEO_URL = 'https://www.youtube.com/watch?v=UF8uR6Z6KLc'  # Steve Jobs speech
    audio_file = download_audio(VIDEO_URL, output_filename="ytaudio.m4a")
    transcript = transcribe_audio(audio_file)

    # Summarize transcript
    summary, chunk_summaries = summarize_long_text(transcript, model_name="Falconsai/text_summarization")
    
    print("\n--- FULL TRANSCRIPT ---\n")
    print(transcript[:500] + "...")  # first 500 chars
    print("\n--- FINAL SUMMARY ---\n")
    print(summary)

if __name__ == "__main__":
    main()
