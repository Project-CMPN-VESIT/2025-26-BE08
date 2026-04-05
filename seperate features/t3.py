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
import spacy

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
    TOP_N_ASPECTS = 15
    N_TOPICS = 5
    OUTPUT_DIR = "output"
    AUDIO_DIR = "audio_files"
    MIN_ASPECT_MENTIONS = 2  # Minimum mentions to consider an aspect
    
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
            
            if seg_start < current_segment['end']:
                current_segment['text'] += ' ' + seg_text
                current_segment['words'].extend(segment.get('words', []))
            else:
                if current_segment['text'].strip():
                    segments.append(current_segment.copy())
                
                current_segment = {
                    'start': current_segment['end'],
                    'end': current_segment['end'] + segment_duration,
                    'text': seg_text,
                    'words': segment.get('words', [])
                }
        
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
            try:
                self.transformer_sentiment = pipeline(
                    "sentiment-analysis",
                    model=model_name,
                    truncation=True,
                    max_length=512
                )
            except Exception as e:
                print(f"⚠ Could not load transformer model: {e}")
                self.transformer_sentiment = None
        else:
            self.transformer_sentiment = None
    
    def analyze_segment(self, text: str) -> Dict:
        """Analyze sentiment of a text segment"""
        vader_scores = self.vader.polarity_scores(text)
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
        
        all_text = ' '.join([s['text'] for s in segments])
        global_sentiment = self.analyze_segment(all_text)
        
        print(f"✓ Global sentiment: {global_sentiment['label']} "
              f"(compound: {global_sentiment['compound']:.3f})")
        
        return segments, global_sentiment

# ============================================================================
# 5. ENHANCED ASPECT EXTRACTION WITH SENTIMENT (FIXED)
# ============================================================================
class EnhancedAspectExtractor:
    """Extract aspects dynamically with sentiment analysis - FIXED VERSION"""
    
    # Universal product review aspects (applicable to ANY product)
    BASE_ASPECTS = {
        # Core product attributes
        'quality': ['quality', 'durability', 'build quality', 'reliable', 'sturdy', 'solid', 'well made', 'craftsmanship'],
        'design': ['design', 'look', 'appearance', 'aesthetic', 'style', 'finish', 'elegant', 'sleek', 'modern'],
        'performance': ['performance', 'speed', 'fast', 'slow', 'efficient', 'powerful', 'responsive', 'smooth'],
        'features': ['feature', 'functionality', 'capability', 'option', 'setting', 'mode', 'function'],
        'price': ['price', 'cost', 'expensive', 'cheap', 'worth', 'value', 'money', 'budget', 'affordable', 'pricing'],
        'size': ['size', 'dimension', 'compact', 'large', 'small', 'portable', 'lightweight', 'heavy', 'weight'],
        
        # User experience
        'ease_of_use': ['easy', 'simple', 'intuitive', 'user friendly', 'complicated', 'difficult', 'convenient'],
        'comfort': ['comfort', 'comfortable', 'ergonomic', 'grip', 'hold', 'handle', 'fit'],
        'packaging': ['packaging', 'unboxing', 'box', 'package', 'presentation', 'bundled', 'accessories included'],
        
        # Quality indicators
        'material': ['material', 'plastic', 'metal', 'aluminum', 'steel', 'leather', 'fabric', 'glass'],
        'noise': ['noise', 'quiet', 'loud', 'silent', 'sound level', 'noisy', 'whisper quiet'],
        'heat': ['heat', 'temperature', 'hot', 'warm', 'cool', 'overheating', 'thermal'],
        
        # Support & Service
        'warranty': ['warranty', 'guarantee', 'support', 'customer service', 'return policy'],
        'delivery': ['delivery', 'shipping', 'arrived', 'packaging damage', 'shipping time'],
    }
    
    # Stopwords and irrelevant terms to filter out
    STOPWORDS = {
        # Time references
        'thing', 'lot', 'way', 'time', 'year', 'day', 'week', 'month', 'moment', 'minute', 'hour',
        'today', 'yesterday', 'tomorrow', 'tonight', 'morning', 'afternoon', 'evening', 'night',
        'last year', 'next year', 'this year', 'last time', 'next time', 'first time',
        
        # People references  
        'people', 'person', 'guy', 'guys', 'someone', 'anyone', 'everyone', 'nobody',
        'man', 'woman', 'men', 'women', 'reviewer', 'user', 'customer',
        
        # Generic terms
        'something', 'anything', 'everything', 'nothing', 
        'somewhere', 'anywhere', 'everywhere', 'nowhere',
        'kind', 'sort', 'type', 'stuff', 'things', 'bit', 'piece', 'bunch',
        'part', 'side', 'end', 'place', 'area', 'point', 'spot',
        'number', 'amount', 'level', 'sense', 'fact', 'case', 'example',
        
        # Review/video related
        'video', 'review', 'channel', 'comment', 'like', 'subscribe',
        'description', 'link', 'timestamp', 'intro', 'outro',
        
        # Vague descriptors
        'good thing', 'bad thing', 'main thing', 'whole thing', 'best thing',
        'big deal', 'long story', 'short answer', 'quick note'
    }
    
    # FIXED: Initialize BRAND_FILTERS as empty set (will be populated dynamically if needed)
    BRAND_FILTERS = set()
    
    def __init__(self, min_mentions: int = 2):
        self.min_mentions = min_mentions
        self.sentiment_analyzer = SentimentAnalyzer()
        
        # Try to load spaCy for better NLP
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("✓ spaCy model loaded")
        except:
            print("⚠ spaCy model not found. Run: python -m spacy download en_core_web_sm")
            self.nlp = None
    
    def is_valid_aspect(self, phrase: str) -> bool:
        """Check if a phrase is a valid aspect"""
        phrase_lower = phrase.lower().strip()
        
        # Filter out stopwords
        if phrase_lower in self.STOPWORDS:
            return False
        
        # Filter out brand names (unless part of a compound aspect)
        if phrase_lower in self.BRAND_FILTERS:
            return False
        
        # Filter out pure numbers or model names
        if re.match(r'^[\d\s\+\-\.]+$', phrase_lower):
            return False
        
        # Filter out very short phrases
        if len(phrase_lower) < 4:
            return False
        
        # Filter out phrases that are mostly numbers
        word_count = len(phrase_lower.split())
        if word_count > 1 and any(char.isdigit() for char in phrase_lower):
            # Check if it's like "galaxy s24" or "07"
            if sum(c.isdigit() for c in phrase_lower) / len(phrase_lower) > 0.3:
                return False
        
        # Filter out single letters or very generic terms
        words = phrase_lower.split()
        if len(words) == 1 and len(words[0]) < 4:
            return False
        
        return True
    
    def extract_noun_phrases(self, text: str) -> List[str]:
        """Extract noun phrases as potential aspects"""
        if not self.nlp:
            return []
        
        doc = self.nlp(text.lower())
        noun_phrases = []
        
        # Extract noun chunks with filtering
        for chunk in doc.noun_chunks:
            phrase = chunk.text.strip()
            
            # Skip determiners at the start
            words = phrase.split()
            if words and words[0] in ['the', 'a', 'an', 'this', 'that', 'these', 'those']:
                phrase = ' '.join(words[1:])
            
            # Only keep 2-3 word phrases that are valid
            if 2 <= len(phrase.split()) <= 3 and self.is_valid_aspect(phrase):
                noun_phrases.append(phrase)
        
        # Extract individual meaningful nouns
        for token in doc:
            if token.pos_ == "NOUN" and not token.is_stop:
                word = token.text.lower()
                if len(word) > 4 and self.is_valid_aspect(word):
                    # Check if it's a technical/product term
                    if any(char.isdigit() for char in word):
                        continue
                    noun_phrases.append(word)
        
        # Extract adjective + noun combinations (common for aspects)
        for i in range(len(doc) - 1):
            if doc[i].pos_ == "ADJ" and doc[i+1].pos_ == "NOUN":
                phrase = f"{doc[i].text} {doc[i+1].text}".lower()
                if self.is_valid_aspect(phrase):
                    noun_phrases.append(phrase)
        
        return list(set(noun_phrases))
    
    def find_aspect_sentences(self, text: str, aspect_keywords: List[str]) -> List[str]:
        """Find sentences containing aspect keywords"""
        sentences = re.split(r'[.!?]+', text)
        matching_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:
                continue
            
            sentence_lower = sentence.lower()
            for keyword in aspect_keywords:
                if keyword in sentence_lower:
                    matching_sentences.append(sentence)
                    break
        
        return matching_sentences
    
    def extract_aspects_with_sentiment(self, segments: List[Dict]) -> Dict:
        """Extract aspects with sentiment scores"""
        print("Extracting aspects with sentiment analysis...")
        
        all_text = ' '.join([s['text'] for s in segments])
        
        # Step 1: Count predefined aspects
        aspect_data = {}
        
        for aspect_name, keywords in self.BASE_ASPECTS.items():
            aspect_data[aspect_name] = {
                'count': 0,
                'keywords': keywords,
                'sentences': [],
                'sentiment_scores': [],
                'segments': []
            }
        
        # Step 2: Extract from segments
        for i, seg in enumerate(segments):
            text_lower = seg['text'].lower()
            seg['aspects'] = []
            
            for aspect_name, aspect_info in aspect_data.items():
                keywords = aspect_info['keywords']
                
                for keyword in keywords:
                    if keyword in text_lower:
                        aspect_data[aspect_name]['count'] += 1
                        aspect_data[aspect_name]['segments'].append(i)
                        seg['aspects'].append(aspect_name)
                        
                        # Find sentences with this aspect
                        sentences = self.find_aspect_sentences(seg['text'], [keyword])
                        for sent in sentences:
                            aspect_data[aspect_name]['sentences'].append(sent)
                            # Get sentiment for this specific sentence
                            sent_sentiment = self.sentiment_analyzer.analyze_segment(sent)
                            aspect_data[aspect_name]['sentiment_scores'].append(sent_sentiment['compound'])
                        break
        
        # Step 3: Discover new aspects from noun phrases - WITH FILTERING
        discovered_aspects = {}
        noun_phrases = self.extract_noun_phrases(all_text)
        
        # Count occurrences for all noun phrases
        phrase_counts = {}
        for phrase in noun_phrases:
            count = sum(1 for seg in segments if phrase in seg['text'].lower())
            if count >= self.min_mentions:
                phrase_counts[phrase] = count
        
        # Sort by count and take top candidates
        sorted_phrases = sorted(phrase_counts.items(), key=lambda x: x[1], reverse=True)
        
        for phrase, count in sorted_phrases[:20]:  # Limit to top 20 discovered aspects
            # Skip if already in base aspects
            if any(phrase in keywords for keywords in self.BASE_ASPECTS.values()):
                continue
            
            # Additional validation
            if not self.is_valid_aspect(phrase):
                continue
            
            discovered_aspects[phrase] = {
                'count': count,
                'keywords': [phrase],
                'sentences': [],
                'sentiment_scores': [],
                'segments': []
            }
            
            # Find sentences and sentiment
            for i, seg in enumerate(segments):
                if phrase in seg['text'].lower():
                    discovered_aspects[phrase]['segments'].append(i)
                    sentences = self.find_aspect_sentences(seg['text'], [phrase])
                    for sent in sentences:
                        discovered_aspects[phrase]['sentences'].append(sent)
                        sent_sentiment = self.sentiment_analyzer.analyze_segment(sent)
                        discovered_aspects[phrase]['sentiment_scores'].append(sent_sentiment['compound'])
        
        # Step 4: Calculate aggregate sentiment for each aspect
        all_aspects = {**aspect_data, **discovered_aspects}
        
        aspect_summary = {}
        for aspect_name, data in all_aspects.items():
            if data['count'] == 0:
                continue
            
            sentiment_scores = data['sentiment_scores']
            if sentiment_scores:
                avg_sentiment = np.mean(sentiment_scores)
                sentiment_label = 'positive' if avg_sentiment >= 0.05 else ('negative' if avg_sentiment <= -0.05 else 'neutral')
            else:
                avg_sentiment = 0.0
                sentiment_label = 'neutral'
            
            aspect_summary[aspect_name] = {
                'count': data['count'],
                'avg_sentiment': float(avg_sentiment),
                'sentiment_label': sentiment_label,
                'positive_mentions': sum(1 for s in sentiment_scores if s >= 0.05),
                'negative_mentions': sum(1 for s in sentiment_scores if s <= -0.05),
                'neutral_mentions': sum(1 for s in sentiment_scores if -0.05 < s < 0.05),
                'example_sentences': data['sentences'][:3],  # Top 3 examples
                'segments': list(set(data['segments']))
            }
        
        # Sort by count
        aspect_summary = dict(sorted(aspect_summary.items(), key=lambda x: x[1]['count'], reverse=True))
        
        print(f"✓ Found {len(aspect_summary)} aspects ({len(discovered_aspects)} discovered)")
        
        return {
            'aspects': aspect_summary,
            'discovered': list(discovered_aspects.keys())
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
        X = self.vectorizer.fit_transform(texts)
        self.lda.fit(X)
        
        topic_dist = self.lda.transform(X)
        
        for i, seg in enumerate(segments):
            seg['topic'] = topic_dist[i].argmax()
            seg['topic_dist'] = topic_dist[i].tolist()
        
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
# 7. ENHANCED VISUALIZATION
# ============================================================================
class Visualizer:
    """Create visualizations for analysis results"""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_aspect_sentiment(self, aspect_data: Dict, video_title: str, save: bool = True):
        """Plot aspects with sentiment breakdown"""
        aspects = aspect_data['aspects']
        
        if not aspects:
            return
        
        # Prepare data
        aspect_names = []
        positive_counts = []
        negative_counts = []
        neutral_counts = []
        avg_sentiments = []
        
        for name, data in list(aspects.items())[:15]:  # Top 15
            aspect_names.append(name.title())
            positive_counts.append(data['positive_mentions'])
            negative_counts.append(data['negative_mentions'])
            neutral_counts.append(data['neutral_mentions'])
            avg_sentiments.append(data['avg_sentiment'])
        
        # Create stacked bar chart
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            y=aspect_names,
            x=positive_counts,
            name='Positive',
            orientation='h',
            marker=dict(color='green')
        ))
        
        fig.add_trace(go.Bar(
            y=aspect_names,
            x=neutral_counts,
            name='Neutral',
            orientation='h',
            marker=dict(color='gray')
        ))
        
        fig.add_trace(go.Bar(
            y=aspect_names,
            x=negative_counts,
            name='Negative',
            orientation='h',
            marker=dict(color='red')
        ))
        
        fig.update_layout(
            title=f"Aspect Sentiment Analysis - {video_title[:50]}",
            xaxis_title="Mentions",
            yaxis_title="Aspect",
            barmode='stack',
            height=600
        )
        
        if save:
            filename = os.path.join(self.output_dir, f"aspect_sentiment_{self._sanitize_filename(video_title)}.html")
            fig.write_html(filename)
            print(f"✓ Saved: {filename}")
        
        fig.show()
    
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
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.summarizer = pipeline("summarization", model=model_name)
            self.max_length = 512
            print("✓ Summarization model loaded")
        except Exception as e:
            print(f"⚠ Could not load summarization model: {e}")
            self.tokenizer = None
            self.summarizer = None
    
    def chunk_text(self, text: str, max_tokens: int = 450) -> List[str]:
        """Split text into chunks"""
        if not self.tokenizer:
            return [text]
            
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
        if not self.summarizer:
            # Fallback to simple truncation if model not available
            return text[:500] + "..." if len(text) > 500 else text
            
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
            except Exception as e:
                print(f"⚠ Summarization error: {e}")
                continue
        
        combined = ' '.join(summaries)
        
        if self.tokenizer and len(self.tokenizer.encode(combined)) > 450:
            try:
                final = self.summarizer(
                    combined,
                    max_length=max_length,
                    min_length=20,
                    do_sample=False,
                    truncation=True
                )
                return final[0]['summary_text']
            except:
                return combined
        
        return combined
    
    def generate_best_worst_summaries(self, segments: List[Dict], n: int = 5) -> Dict:
        """Generate summaries for best and worst segments"""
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
        
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.config.AUDIO_DIR, exist_ok=True)
        
        self.metadata_extractor = YouTubeMetadataExtractor()
        self.transcriber = AudioTranscriber(self.config.WHISPER_MODEL, self.config.AUDIO_DIR)
        self.segment_creator = SegmentCreator()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.aspect_extractor = EnhancedAspectExtractor(self.config.MIN_ASPECT_MENTIONS)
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
        
        # Extract metadata
        metadata = self.metadata_extractor.extract_metadata(video_url)
        if not metadata:
            print(f"✗ Skipping video due to metadata extraction failure")
            return None
        result['metadata'] = metadata
        
        # Download audio
        audio_path = self.transcriber.download_audio(video_url, metadata['video_id'])
        if not audio_path:
            print(f"✗ Skipping video due to audio download failure")
            return None
        
        # Transcribe
        transcript = self.transcriber.transcribe_with_timestamps(audio_path)
        result['transcript'] = transcript
        
        # Create segments
        segments = self.segment_creator.create_segments(transcript, self.config.SEGMENT_DURATION)
        
        # Analyze sentiment
        segments, global_sentiment = self.sentiment_analyzer.analyze_segments(segments)
        result['segments'] = segments
        result['global_sentiment'] = global_sentiment
        
        # Extract aspects
        aspect_data = self.aspect_extractor.extract_aspects_with_sentiment(segments)
        result['aspects'] = aspect_data
        
        # Topic modeling
        topic_data = self.topic_modeler.fit_topics(segments)
        result['topics'] = topic_data
        
        # Generate summaries
        summaries = self.summarizer.generate_best_worst_summaries(segments)
        result['summaries'] = summaries
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        self.visualizer.plot_aspect_sentiment(aspect_data, metadata['title'])
        self.visualizer.plot_sentiment_distribution(segments, metadata['title'])
        self.visualizer.plot_sentiment_timeline(segments, metadata['title'])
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
        """Display summary dashboard with aspect-level sentiment"""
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
            aspect_data = result['aspects']
            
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
            
            # Enhanced aspect display with sentiment
            print(f"\n🏷️  ASPECT-LEVEL SENTIMENT ANALYSIS:")
            print(f"{'─'*70}")
            
            aspects = aspect_data['aspects']
            top_aspects = list(aspects.items())[:10]
            
            for aspect_name, data in top_aspects:
                sentiment_emoji = {
                    'positive': '✅',
                    'negative': '❌',
                    'neutral': '➖'
                }.get(data['sentiment_label'], '➖')
                
                print(f"\n  {sentiment_emoji} {aspect_name.upper()}")
                print(f"     Mentions: {data['count']} | "
                      f"Sentiment: {data['sentiment_label'].title()} ({data['avg_sentiment']:.2f})")
                print(f"     👍 Positive: {data['positive_mentions']} | "
                      f"➖ Neutral: {data['neutral_mentions']} | "
                      f"👎 Negative: {data['negative_mentions']}")
                
                if data['example_sentences']:
                    print(f"     Example: \"{data['example_sentences'][0][:100]}...\"")
            
            # Show discovered aspects
            if aspect_data.get('discovered'):
                print(f"\n🔍 DISCOVERED ASPECTS:")
                discovered = aspect_data['discovered'][:5]
                for asp in discovered:
                    asp_data = aspects.get(asp, {})
                    if asp_data:
                        print(f"  • {asp.title()} ({asp_data['count']} mentions, "
                              f"{asp_data['sentiment_label']} sentiment)")
            
            print()
    
    def save_results(self, filename: str = "analysis_results.json"):
        """Save results to JSON file"""
        filepath = os.path.join(self.config.OUTPUT_DIR, filename)
        
        clean_results = []
        for r in self.results:
            # Get top aspects only for cleaner JSON
            top_aspects = {}
            for aspect_name, data in list(r['aspects']['aspects'].items())[:15]:
                top_aspects[aspect_name] = {
                    'count': data['count'],
                    'avg_sentiment': data['avg_sentiment'],
                    'sentiment_label': data['sentiment_label'],
                    'positive_mentions': data['positive_mentions'],
                    'negative_mentions': data['negative_mentions'],
                    'neutral_mentions': data['neutral_mentions'],
                    'example_sentences': data['example_sentences']
                }
            
            clean_r = {
                'metadata': r['metadata'],
                'global_sentiment': r['global_sentiment'],
                'aspects': top_aspects,
                'discovered_aspects': r['aspects'].get('discovered', [])[:10],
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
        "https://youtu.be/K71CXAO636U?si=SsVQBfzT-fcbJXnC"
        # Add more URLs here
    ]
    
    # Initialize configuration
    config = Config()
    config.WHISPER_MODEL = "base"  # Change to "small", "medium", or "large" for better accuracy
    config.SEGMENT_DURATION = 30
    config.N_TOPICS = 5
    config.MIN_ASPECT_MENTIONS = 2  # Minimum mentions to consider an aspect
    
    # Initialize and run pipeline
    pipeline = YouTubeAnalysisPipeline(config)
    results = pipeline.analyze_multiple_videos(video_urls)
    
    # Display dashboard
    pipeline.display_dashboard()
    
    # Save results
    pipeline.save_results()

if __name__ == "__main__":
    main()