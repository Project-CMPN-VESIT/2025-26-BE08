# -*- coding: utf-8 -*-
"""
YouTube Multi-Video Analysis System
Analyzes multiple YouTube videos with metadata extraction, transcription,
sentiment analysis, aspect extraction, topic modeling, and visualization
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import json
import re
from datetime import timedelta
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Video/Audio processing
import yt_dlp
import whisper

# NLP & ML
import torch
from transformers import pipeline, AutoTokenizer
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans

# Data processing
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from wordcloud import WordCloud

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    WHISPER_MODEL = "base"  # Options: tiny, base, small, medium, large
    SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    SUMMARIZATION_MODEL = "Falconsai/text_summarization"
    SEGMENT_DURATION = 30  # seconds
    TOP_N_ASPECTS = 10
    N_TOPICS = 5
    OUTPUT_DIR = "output"  # Directory for saving results
    AUDIO_DIR = "audio_files"  # Directory for temporary audio files
    
# ============================================================================
# 1. METADATA EXTRACTION
# ============================================================================
class YouTubeMetadataExtractor:
    """Extract metadata from YouTube videos"""
    
    @staticmethod
    def extract_metadata(video_url: str) -> Dict:
        """Extract video metadata using yt-dlp"""
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': False,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(video_url, download=False)
                
                metadata = {
                    'url': video_url,
                    'video_id': info.get('id', ''),
                    'title': info.get('title', ''),
                    'description': info.get('description', ''),
                    'upload_date': info.get('upload_date', ''),
                    'view_count': info.get('view_count', 0),
                    'like_count': info.get('like_count', 0),
                    'author': info.get('uploader', ''),
                    'channel': info.get('channel', ''),
                    'duration': info.get('duration', 0),
                    'duration_string': str(timedelta(seconds=info.get('duration', 0))),
                    'tags': info.get('tags', []),
                    'categories': info.get('categories', []),
                    'thumbnail': info.get('thumbnail', ''),
                }
                
                print(f"✓ Metadata extracted: {metadata['title']}")
                return metadata
                
        except Exception as e:
            print(f"✗ Error extracting metadata: {e}")
            return None

# ============================================================================
# 2. AUDIO DOWNLOAD & TRANSCRIPTION
# ============================================================================
class AudioTranscriber:
    """Download audio and transcribe with timestamps"""
    
    def __init__(self, model_name: str = "base", audio_dir: str = "audio_files"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.audio_dir = audio_dir
        os.makedirs(audio_dir, exist_ok=True)
        print(f"Loading Whisper model '{model_name}' on {self.device}...")
        self.model = whisper.load_model(model_name).to(self.device)
        
    def download_audio(self, video_url: str, video_id: str) -> str:
        """Download audio from YouTube video"""
        output_path = os.path.join(self.audio_dir, f"audio_{video_id}")
        ydl_opts = {
            'format': 'bestaudio[ext=m4a]/bestaudio',
            'outtmpl': f'{output_path}.%(ext)s',
            'quiet': True,
            'no_warnings': True,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_url])
                
            # Find the downloaded file
            for ext in ['m4a', 'webm', 'mp3']:
                file_path = f'{output_path}.{ext}'
                if os.path.exists(file_path):
                    print(f"✓ Audio downloaded: {file_path}")
                    return file_path
                    
        except Exception as e:
            print(f"✗ Error downloading audio: {e}")
            return None
    
    def transcribe_with_timestamps(self, audio_path: str) -> Dict:
        """Transcribe audio with word-level timestamps"""
        print(f"Transcribing {audio_path}...")
        result = self.model.transcribe(
            audio_path,
            word_timestamps=True,
            verbose=False
        )
        
        print(f"✓ Transcription complete: {len(result['segments'])} segments")
        return result

# ============================================================================
# 3. SEGMENT CREATION
# ============================================================================
class SegmentCreator:
    """Create time-based segments from transcript"""
    
    @staticmethod
    def create_segments(transcript: Dict, segment_duration: int = 30) -> List[Dict]:
        """Split transcript into time-based segments"""
        segments = []
        current_segment = {
            'start': 0,
            'end': segment_duration,
            'text': '',
            'words': []
        }
        
        for segment in transcript['segments']:
            seg_start = segment['start']
            seg_end = segment['end']
            seg_text = segment['text'].strip()
            
            # Check if this segment fits in current time window
            if seg_start < current_segment['end']:
                current_segment['text'] += ' ' + seg_text
                current_segment['words'].extend(segment.get('words', []))
            else:
                # Save current segment and start new one
                if current_segment['text'].strip():
                    segments.append(current_segment.copy())
                
                current_segment = {
                    'start': current_segment['end'],
                    'end': current_segment['end'] + segment_duration,
                    'text': seg_text,
                    'words': segment.get('words', [])
                }
        
        # Add last segment
        if current_segment['text'].strip():
            segments.append(current_segment)
        
        print(f"✓ Created {len(segments)} segments of {segment_duration}s each")
        return segments

# ============================================================================
# 4. SENTIMENT ANALYSIS
# ============================================================================
class SentimentAnalyzer:
    """Analyze sentiment at segment and global level"""
    
    def __init__(self, model_name: str = None):
        self.vader = SentimentIntensityAnalyzer()
        if model_name:
            self.transformer_sentiment = pipeline(
                "sentiment-analysis",
                model=model_name,
                truncation=True,
                max_length=512
            )
        else:
            self.transformer_sentiment = None
    
    def analyze_segment(self, text: str) -> Dict:
        """Analyze sentiment of a text segment"""
        # VADER sentiment
        vader_scores = self.vader.polarity_scores(text)
        
        # Determine label
        compound = vader_scores['compound']
        if compound >= 0.05:
            label = 'positive'
        elif compound <= -0.05:
            label = 'negative'
        else:
            label = 'neutral'
        
        result = {
            'label': label,
            'scores': vader_scores,
            'compound': compound
        }
        
        # Transformer-based sentiment (optional, more accurate but slower)
        if self.transformer_sentiment and len(text) > 10:
            try:
                trans_result = self.transformer_sentiment(text[:512])[0]
                result['transformer_label'] = trans_result['label'].lower()
                result['transformer_score'] = trans_result['score']
            except:
                pass
        
        return result
    
    def analyze_segments(self, segments: List[Dict]) -> Tuple[List[Dict], Dict]:
        """Analyze sentiment for all segments"""
        print("Analyzing sentiment for segments...")
        for seg in segments:
            seg['sentiment'] = self.analyze_segment(seg['text'])
        
        # Global sentiment
        all_text = ' '.join([s['text'] for s in segments])
        global_sentiment = self.analyze_segment(all_text)
        
        print(f"✓ Global sentiment: {global_sentiment['label']} "
              f"(compound: {global_sentiment['compound']:.3f})")
        
        return segments, global_sentiment

# ============================================================================
# 5. ASPECT/INTENT EXTRACTION
# ============================================================================
class AspectExtractor:
    """Extract aspects and intents from transcript"""
    
    # Predefined aspect keywords
    ASPECTS = {
        'camera': ['camera', 'video', 'resolution', 'fps', 'lens', 'zoom', 'stabilization', 'quality'],
        'audio': ['audio', 'sound', 'microphone', 'mic', 'volume', 'clarity', 'noise'],
        'tutorial': ['tutorial', 'guide', 'how to', 'step', 'instructions', 'learn', 'teach'],
        'review': ['review', 'opinion', 'think', 'recommend', 'rating', 'pros', 'cons'],
        'performance': ['performance', 'speed', 'fast', 'slow', 'lag', 'smooth', 'responsive'],
        'design': ['design', 'look', 'appearance', 'aesthetic', 'style', 'build'],
        'price': ['price', 'cost', 'expensive', 'cheap', 'worth', 'value', 'money'],
        'features': ['feature', 'function', 'capability', 'option', 'mode', 'setting'],
    }
    
    def extract_aspects(self, segments: List[Dict]) -> Dict:
        """Extract aspects from segments"""
        print("Extracting aspects...")
        aspect_counts = {aspect: 0 for aspect in self.ASPECTS}
        aspect_segments = {aspect: [] for aspect in self.ASPECTS}
        
        for i, seg in enumerate(segments):
            text_lower = seg['text'].lower()
            seg['aspects'] = []
            
            for aspect, keywords in self.ASPECTS.items():
                if any(keyword in text_lower for keyword in keywords):
                    aspect_counts[aspect] += 1
                    aspect_segments[aspect].append(i)
                    seg['aspects'].append(aspect)
        
        print(f"✓ Aspects found: {sum(aspect_counts.values())} mentions")
        return {
            'counts': aspect_counts,
            'segments': aspect_segments
        }

# ============================================================================
# 6. TOPIC MODELING
# ============================================================================
class TopicModeler:
    """Perform topic modeling using LDA"""
    
    def __init__(self, n_topics: int = 5):
        self.n_topics = n_topics
        self.vectorizer = TfidfVectorizer(
            max_features=100,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42
        )
    
    def fit_topics(self, segments: List[Dict]) -> Dict:
        """Fit topic model on segments"""
        print(f"Performing topic modeling ({self.n_topics} topics)...")
        
        texts = [seg['text'] for seg in segments]
        
        # Vectorize
        X = self.vectorizer.fit_transform(texts)
        
        # Fit LDA
        self.lda.fit(X)
        
        # Get topic assignments for each segment
        topic_dist = self.lda.transform(X)
        
        # Assign dominant topic to each segment
        for i, seg in enumerate(segments):
            seg['topic'] = topic_dist[i].argmax()
            seg['topic_dist'] = topic_dist[i].tolist()
        
        # Get top words for each topic
        feature_names = self.vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx, topic in enumerate(self.lda.components_):
            top_indices = topic.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics.append({
                'id': topic_idx,
                'words': top_words,
                'label': f"Topic {topic_idx + 1}"
            })
        
        print(f"✓ Topics extracted")
        return {'topics': topics, 'topic_distribution': topic_dist}

# ============================================================================
# 7. VISUALIZATION
# ============================================================================
class Visualizer:
    """Create visualizations for analysis results"""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_sentiment_distribution(self, segments: List[Dict], video_title: str, save: bool = True):
        """Plot sentiment distribution across segments"""
        sentiments = [s['sentiment']['label'] for s in segments]
        sentiment_counts = pd.Series(sentiments).value_counts()
        
        fig = px.bar(
            x=sentiment_counts.index,
            y=sentiment_counts.values,
            title=f"Sentiment Distribution - {video_title[:50]}",
            labels={'x': 'Sentiment', 'y': 'Count'},
            color=sentiment_counts.index,
            color_discrete_map={'positive': 'green', 'neutral': 'gray', 'negative': 'red'}
        )
        
        if save:
            filename = os.path.join(self.output_dir, f"sentiment_dist_{self._sanitize_filename(video_title)}.html")
            fig.write_html(filename)
            print(f"✓ Saved: {filename}")
        
        fig.show()
    
    def plot_sentiment_timeline(self, segments: List[Dict], video_title: str, save: bool = True):
        """Plot sentiment over time"""
        times = [(s['start'] + s['end']) / 2 for s in segments]
        compounds = [s['sentiment']['compound'] for s in segments]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times,
            y=compounds,
            mode='lines+markers',
            name='Sentiment',
            line=dict(color='blue', width=2),
            marker=dict(size=8)
        ))
        
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(
            title=f"Sentiment Timeline - {video_title[:50]}",
            xaxis_title="Time (seconds)",
            yaxis_title="Sentiment Score",
            yaxis_range=[-1, 1]
        )
        
        if save:
            filename = os.path.join(self.output_dir, f"sentiment_timeline_{self._sanitize_filename(video_title)}.html")
            fig.write_html(filename)
            print(f"✓ Saved: {filename}")
        
        fig.show()
    
    def plot_aspect_distribution(self, aspect_data: Dict, video_title: str, save: bool = True):
        """Plot aspect distribution"""
        aspects = list(aspect_data['counts'].keys())
        counts = list(aspect_data['counts'].values())
        
        fig = px.bar(
            x=counts,
            y=aspects,
            orientation='h',
            title=f"Aspect Distribution - {video_title[:50]}",
            labels={'x': 'Mentions', 'y': 'Aspect'}
        )
        
        if save:
            filename = os.path.join(self.output_dir, f"aspect_dist_{self._sanitize_filename(video_title)}.html")
            fig.write_html(filename)
            print(f"✓ Saved: {filename}")
        
        fig.show()
    
    def plot_topic_clusters(self, segments: List[Dict], video_title: str, save: bool = True):
        """Plot topic clusters"""
        topics = [s.get('topic', 0) for s in segments]
        topic_counts = pd.Series(topics).value_counts().sort_index()
        
        fig = px.bar(
            x=topic_counts.index,
            y=topic_counts.values,
            title=f"Topic Distribution - {video_title[:50]}",
            labels={'x': 'Topic', 'y': 'Segment Count'}
        )
        
        if save:
            filename = os.path.join(self.output_dir, f"topic_dist_{self._sanitize_filename(video_title)}.html")
            fig.write_html(filename)
            print(f"✓ Saved: {filename}")
        
        fig.show()
    
    def plot_wordcloud(self, text: str, title: str, save: bool = True):
        """Generate word cloud"""
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            colormap='viridis'
        ).generate(text)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title[:50], fontsize=16)
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f"wordcloud_{self._sanitize_filename(title)}.png")
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {filename}")
        
        plt.show()
    
    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        """Sanitize filename for saving"""
        return re.sub(r'[^\w\s-]', '', filename).strip()[:50]

# ============================================================================
# 8. LLM SUMMARIZATION
# ============================================================================
class LLMSummarizer:
    """Generate summaries using language models"""
    
    def __init__(self, model_name: str = "Falconsai/text_summarization"):
        print(f"Loading summarization model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.summarizer = pipeline("summarization", model=model_name)
        self.max_length = 512
    
    def chunk_text(self, text: str, max_tokens: int = 450) -> List[str]:
        """Split text into chunks"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sent in sentences:
            sent_tokens = len(self.tokenizer.encode(sent, add_special_tokens=False))
            
            if current_length + sent_tokens > max_tokens and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sent]
                current_length = sent_tokens
            else:
                current_chunk.append(sent)
                current_length += sent_tokens
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def summarize_text(self, text: str, max_length: int = 100) -> str:
        """Summarize text"""
        if len(text.strip()) < 50:
            return text
        
        chunks = self.chunk_text(text)
        summaries = []
        
        for chunk in chunks:
            try:
                result = self.summarizer(
                    chunk,
                    max_length=max_length,
                    min_length=20,
                    do_sample=False,
                    truncation=True
                )
                summaries.append(result[0]['summary_text'])
            except:
                continue
        
        combined = ' '.join(summaries)
        
        # Final summary if still too long
        if len(self.tokenizer.encode(combined)) > 450:
            final = self.summarizer(
                combined,
                max_length=max_length,
                min_length=20,
                do_sample=False,
                truncation=True
            )
            return final[0]['summary_text']
        
        return combined
    
    def generate_best_worst_summaries(self, segments: List[Dict], n: int = 5) -> Dict:
        """Generate summaries for best and worst segments"""
        # Sort by sentiment
        sorted_segs = sorted(segments, key=lambda x: x['sentiment']['compound'])
        
        worst_segments = sorted_segs[:n]
        best_segments = sorted_segs[-n:][::-1]
        
        worst_text = ' '.join([s['text'] for s in worst_segments])
        best_text = ' '.join([s['text'] for s in best_segments])
        all_text = ' '.join([s['text'] for s in segments])
        
        print("Generating summaries...")
        
        return {
            'best_summary': self.summarize_text(best_text, max_length=80),
            'worst_summary': self.summarize_text(worst_text, max_length=80),
            'overall_summary': self.summarize_text(all_text, max_length=100),
            'best_segments': best_segments,
            'worst_segments': worst_segments
        }

# ============================================================================
# 9. MAIN ANALYSIS PIPELINE
# ============================================================================
class YouTubeAnalysisPipeline:
    """Main pipeline to analyze multiple videos"""
    
    def __init__(self, config: Config = None):
        self.config = config if config else Config()
        
        # Create output directories
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.config.AUDIO_DIR, exist_ok=True)
        
        # Initialize components
        self.metadata_extractor = YouTubeMetadataExtractor()
        self.transcriber = AudioTranscriber(self.config.WHISPER_MODEL, self.config.AUDIO_DIR)
        self.segment_creator = SegmentCreator()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.aspect_extractor = AspectExtractor()
        self.topic_modeler = TopicModeler(self.config.N_TOPICS)
        self.summarizer = LLMSummarizer(self.config.SUMMARIZATION_MODEL)
        self.visualizer = Visualizer(self.config.OUTPUT_DIR)
        
        self.results = []
    
    def analyze_video(self, video_url: str) -> Dict:
        """Complete analysis pipeline for a single video"""
        print(f"\n{'='*70}")
        print(f"ANALYZING VIDEO: {video_url}")
        print(f"{'='*70}\n")
        
        result = {'url': video_url}
        
        # 1. Extract metadata
        metadata = self.metadata_extractor.extract_metadata(video_url)
        if not metadata:
            return None
        result['metadata'] = metadata
        
        # 2. Download and transcribe
        audio_path = self.transcriber.download_audio(video_url, metadata['video_id'])
        if not audio_path:
            return None
        
        transcript = self.transcriber.transcribe_with_timestamps(audio_path)
        result['transcript'] = transcript
        
        # 3. Create segments
        segments = self.segment_creator.create_segments(
            transcript,
            self.config.SEGMENT_DURATION
        )
        
        # 4. Sentiment analysis
        segments, global_sentiment = self.sentiment_analyzer.analyze_segments(segments)
        result['segments'] = segments
        result['global_sentiment'] = global_sentiment
        
        # 5. Aspect extraction
        aspect_data = self.aspect_extractor.extract_aspects(segments)
        result['aspects'] = aspect_data
        
        # 6. Topic modeling
        topic_data = self.topic_modeler.fit_topics(segments)
        result['topics'] = topic_data
        
        # 7. Generate summaries
        summaries = self.summarizer.generate_best_worst_summaries(segments)
        result['summaries'] = summaries
        
        # 8. Visualizations
        print("\nGenerating visualizations...")
        self.visualizer.plot_sentiment_distribution(segments, metadata['title'])
        self.visualizer.plot_sentiment_timeline(segments, metadata['title'])
        self.visualizer.plot_aspect_distribution(aspect_data, metadata['title'])
        self.visualizer.plot_topic_clusters(segments, metadata['title'])
        
        all_text = ' '.join([s['text'] for s in segments])
        self.visualizer.plot_wordcloud(all_text, f"Word Cloud - {metadata['title']}")
        
        # Cleanup audio file
        if os.path.exists(audio_path):
            os.remove(audio_path)
            print(f"✓ Cleaned up audio file: {audio_path}")
        
        print(f"\n✓ Analysis complete for: {metadata['title']}\n")
        return result
    
    def analyze_multiple_videos(self, video_urls: List[str]) -> List[Dict]:
        """Analyze multiple videos"""
        print(f"\n{'#'*70}")
        print(f"STARTING MULTI-VIDEO ANALYSIS")
        print(f"Total videos: {len(video_urls)}")
        print(f"{'#'*70}\n")
        
        self.results = []
        
        for i, url in enumerate(video_urls, 1):
            print(f"\n[{i}/{len(video_urls)}]")
            result = self.analyze_video(url)
            if result:
                self.results.append(result)
        
        print(f"\n{'#'*70}")
        print(f"ANALYSIS COMPLETE - {len(self.results)}/{len(video_urls)} videos processed")
        print(f"{'#'*70}\n")
        
        return self.results
    
    def display_dashboard(self):
        """Display summary dashboard"""
        if not self.results:
            print("No results to display")
            return
        
        print("\n" + "="*70)
        print(" "*20 + "ANALYSIS DASHBOARD")
        print("="*70 + "\n")
        
        for i, result in enumerate(self.results, 1):
            meta = result['metadata']
            sentiment = result['global_sentiment']
            summaries = result['summaries']
            
            print(f"\n{'─'*70}")
            print(f"VIDEO {i}: {meta['title']}")
            print(f"{'─'*70}")
            print(f"Author: {meta['author']}")
            print(f"Duration: {meta['duration_string']}")
            print(f"Views: {meta['view_count']:,}")
            print(f"Upload Date: {meta['upload_date']}")
            print(f"\nGlobal Sentiment: {sentiment['label'].upper()} "
                  f"(score: {sentiment['compound']:.3f})")
            
            print(f"\n📊 OVERALL SUMMARY:")
            print(f"  {summaries['overall_summary']}")
            
            print(f"\n✅ BEST MOMENTS:")
            print(f"  {summaries['best_summary']}")
            
            print(f"\n❌ WORST MOMENTS:")
            print(f"  {summaries['worst_summary']}")
            
            print(f"\n🏷️  TOP ASPECTS:")
            top_aspects = sorted(
                result['aspects']['counts'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
            for aspect, count in top_aspects:
                if count > 0:
                    print(f"  • {aspect.title()}: {count} mentions")
            
            print()
    
    def save_results(self, filename: str = "analysis_results.json"):
        """Save results to JSON file"""
        filepath = os.path.join(self.config.OUTPUT_DIR, filename)
        
        # Remove non-serializable objects
        clean_results = []
        for r in self.results:
            clean_r = {
                'metadata': r['metadata'],
                'global_sentiment': r['global_sentiment'],
                'aspects': r['aspects'],
                'summaries': {
                    'overall_summary': r['summaries']['overall_summary'],
                    'best_summary': r['summaries']['best_summary'],
                    'worst_summary': r['summaries']['worst_summary']
                },
                'num_segments': len(r['segments']),
                'topics': r['topics']['topics']
            }
            clean_results.append(clean_r)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(clean_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Results saved to {filepath}")

# ============================================================================
# 10. MAIN EXECUTION
# ============================================================================
def main():
    """Main execution function"""
    
    # Example video URLs
    video_urls = [
        "https://youtu.be/tlGdNOtdVoU?si=GHnzm5l4XNw5yZ77",
        "https://youtu.be/K71CXAO636U?si=SsVQBfzT-fcbJXnC",
        "https://youtu.be/ldqiwzvcoI0?si=IEjPkAsJXBmSzWar",
        "https://youtu.be/zN89Xg7Jesc?si=mdVOgbQ-GNutCTEC"
        # Add more URLs here
    ]
    
    # Initialize configuration (optional: customize settings)
    config = Config()
    config.WHISPER_MODEL = "base"  # Change to "small", "medium", or "large" for better accuracy
    config.SEGMENT_DURATION = 30
    config.N_TOPICS = 5
    
    # Initialize and run pipeline
    pipeline = YouTubeAnalysisPipeline(config)
    results = pipeline.analyze_multiple_videos(video_urls)
    
    # Display dashboard
    pipeline.display_dashboard()
    
    # Save results
    pipeline.save_results()

if __name__ == "__main__":
    main()