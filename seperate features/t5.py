import os
import json
import re
from datetime import timedelta
from typing import List, Dict, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import yt_dlp
import whisper
import torch
from transformers import pipeline, AutoTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import spacy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from wordcloud import WordCloud


class Config:
    WHISPER_MODEL = "base"
    SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    SUMMARIZATION_MODEL = "Falconsai/text_summarization"
    SEGMENT_DURATION = 30
    N_TOPICS = 5
    OUTPUT_DIR = "output"
    AUDIO_DIR = "audio_files"
    MIN_ASPECT_MENTIONS = 2
    EXTRACTIVE_SUMMARY_SENTENCES = 10


class YouTubeMetadataExtractor:
    @staticmethod
    def extract_metadata(video_url: str) -> Dict:
        ydl_opts = {'quiet': True, 'no_warnings': True, 'extract_flat': False}
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(video_url, download=False)
                return {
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
        except Exception as e:
            return None


class AudioTranscriber:
    def __init__(self, model_name: str = "base", audio_dir: str = "audio_files"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.audio_dir = audio_dir
        os.makedirs(audio_dir, exist_ok=True)
        self.model = whisper.load_model(model_name).to(self.device)
        
    def download_audio(self, video_url: str, video_id: str) -> str:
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
            for ext in ['m4a', 'webm', 'mp3']:
                file_path = f'{output_path}.{ext}'
                if os.path.exists(file_path):
                    return file_path
        except:
            return None
    
    def transcribe_with_timestamps(self, audio_path: str) -> Dict:
        return self.model.transcribe(audio_path, word_timestamps=True, verbose=False)


class SegmentCreator:
    @staticmethod
    def create_segments(transcript: Dict, segment_duration: int = 30) -> List[Dict]:
        segments = []
        current_segment = {'start': 0, 'end': segment_duration, 'text': '', 'words': []}
        
        for segment in transcript['segments']:
            if segment['start'] < current_segment['end']:
                current_segment['text'] += ' ' + segment['text'].strip()
                current_segment['words'].extend(segment.get('words', []))
            else:
                if current_segment['text'].strip():
                    segments.append(current_segment.copy())
                current_segment = {
                    'start': current_segment['end'],
                    'end': current_segment['end'] + segment_duration,
                    'text': segment['text'].strip(),
                    'words': segment.get('words', [])
                }
        
        if current_segment['text'].strip():
            segments.append(current_segment)
        return segments


class SentimentAnalyzer:
    def __init__(self, model_name: str = None):
        self.vader = SentimentIntensityAnalyzer()
        self.transformer_sentiment = None
        if model_name:
            try:
                self.transformer_sentiment = pipeline("sentiment-analysis", model=model_name, truncation=True, max_length=512)
            except:
                pass
    
    def analyze_segment(self, text: str) -> Dict:
        vader_scores = self.vader.polarity_scores(text)
        compound = vader_scores['compound']
        label = 'positive' if compound >= 0.05 else ('negative' if compound <= -0.05 else 'neutral')
        
        result = {'label': label, 'scores': vader_scores, 'compound': compound}
        if self.transformer_sentiment and len(text) > 10:
            try:
                trans_result = self.transformer_sentiment(text[:512])[0]
                result['transformer_label'] = trans_result['label'].lower()
                result['transformer_score'] = trans_result['score']
            except:
                pass
        return result
    
    def analyze_segments(self, segments: List[Dict]) -> Tuple[List[Dict], Dict]:
        for seg in segments:
            seg['sentiment'] = self.analyze_segment(seg['text'])
        all_text = ' '.join([s['text'] for s in segments])
        return segments, self.analyze_segment(all_text)


class EnhancedSummarizer:
    def __init__(self, model_name: str = "Falconsai/text_summarization"):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.summarizer = pipeline("summarization", model=model_name)
        except:
            self.tokenizer = None
            self.summarizer = None
    
    def extractive_summarization(self, text: str, n_sentences: int = 10) -> str:
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 20]
        if len(sentences) <= n_sentences:
            return text
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
        try:
            tfidf_matrix = vectorizer.fit_transform(sentences)
            sentence_scores = tfidf_matrix.sum(axis=1).A1
            top_indices = sorted(sentence_scores.argsort()[-n_sentences:][::-1])
            return ' '.join([sentences[i] for i in top_indices])
        except:
            return ' '.join(sentences[:n_sentences])
    
    def abstractive_summarization(self, text: str, max_length: int = 150) -> str:
        if not self.summarizer or len(text.strip()) < 100:
            return text[:500] + "..."
        
        chunks = self._chunk_text(text, max_tokens=450)
        summaries = []
        for chunk in chunks[:3]:
            try:
                result = self.summarizer(chunk, max_length=max_length, min_length=30, do_sample=False, truncation=True)
                summaries.append(result[0]['summary_text'])
            except:
                continue
        return ' '.join(summaries) if summaries else text[:500] + "..."
    
    def _chunk_text(self, text: str, max_tokens: int = 450) -> List[str]:
        if not self.tokenizer:
            return [text[:2000]]
        
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks, current_chunk, current_length = [], [], 0
        
        for sent in sentences:
            sent_tokens = len(self.tokenizer.encode(sent, add_special_tokens=False))
            if current_length + sent_tokens > max_tokens and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk, current_length = [sent], sent_tokens
            else:
                current_chunk.append(sent)
                current_length += sent_tokens
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        return chunks
    
    def generate_comprehensive_summary(self, segments: List[Dict]) -> Dict:
        sorted_segs = sorted(segments, key=lambda x: x['sentiment']['compound'])
        worst_5, best_5 = sorted_segs[:5], sorted_segs[-5:][::-1]
        
        all_text = ' '.join([s['text'] for s in segments])
        best_text = ' '.join([s['text'] for s in best_5])
        worst_text = ' '.join([s['text'] for s in worst_5])
        
        extractive_overall = self.extractive_summarization(all_text, n_sentences=10)
        abstractive_overall = self.abstractive_summarization(extractive_overall, max_length=200)
        
        return {
            'comprehensive_summary': {
                'extractive': extractive_overall,
                'abstractive': abstractive_overall,
                'combined': f"{abstractive_overall}\n\nKey Details: {extractive_overall}"
            },
            'positive_highlights': {
                'extractive': self.extractive_summarization(best_text, n_sentences=5),
                'abstractive': self.abstractive_summarization(self.extractive_summarization(best_text, n_sentences=5), max_length=100),
                'segments': best_5
            },
            'negative_points': {
                'extractive': self.extractive_summarization(worst_text, n_sentences=5),
                'abstractive': self.abstractive_summarization(self.extractive_summarization(worst_text, n_sentences=5), max_length=100),
                'segments': worst_5
            },
            'key_takeaways': self.extractive_summarization(' '.join([s['text'] for s in segments[len(segments)//3:2*len(segments)//3]]), n_sentences=5),
            'full_transcript': all_text
        }


class ImprovedAspectExtractor:
    BASE_ASPECTS = {
        'quality': ['quality', 'durability', 'build quality', 'reliable', 'sturdy', 'solid', 'well made'],
        'design': ['design', 'look', 'appearance', 'aesthetic', 'style', 'finish', 'elegant', 'sleek'],
        'performance': ['performance', 'speed', 'fast', 'slow', 'efficient', 'powerful', 'responsive'],
        'features': ['feature', 'functionality', 'capability', 'option', 'setting', 'mode'],
        'price': ['price', 'cost', 'expensive', 'cheap', 'worth', 'value', 'money', 'affordable'],
        'battery': ['battery', 'battery life', 'charge', 'charging', 'power'],
        'screen': ['screen', 'display', 'brightness', 'resolution', 'panel'],
        'camera': ['camera', 'photo', 'picture', 'video recording', 'lens'],
        'size': ['size', 'dimension', 'compact', 'large', 'small', 'portable', 'lightweight'],
        'ease_of_use': ['easy', 'simple', 'intuitive', 'user friendly', 'complicated', 'difficult'],
    }
    
    def __init__(self, min_mentions: int = 2):
        self.min_mentions = min_mentions
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            self.nlp = None
    
    def extract_contextual_example(self, sentences: List[str], aspect_keywords: List[str]) -> str:
        if not sentences:
            return "No specific mention found"
        
        scored_sentences = []
        for sent in sentences:
            sent_lower = sent.lower()
            score = sum(2 for keyword in aspect_keywords if keyword in sent_lower)
            score += sum(1 for word in ['good', 'bad', 'great', 'poor', 'excellent', 'terrible', 'love', 'hate'] if word in sent_lower)
            score += 1 if any(char.isdigit() for char in sent) else 0
            score -= 2 if len(sent.split()) < 5 else 0
            scored_sentences.append((score, sent))
        
        return max(scored_sentences, key=lambda x: x[0])[1] if scored_sentences else sentences[0]
    
    def extract_aspects_with_context(self, segments: List[Dict]) -> Dict:
        aspect_data = {name: {'count': 0, 'keywords': keywords, 'all_sentences': [], 'sentiment_scores': [], 'segments': []}
                      for name, keywords in self.BASE_ASPECTS.items()}
        
        for i, seg in enumerate(segments):
            text_lower = seg['text'].lower()
            sentences = [s.strip() for s in re.split(r'[.!?]+', seg['text']) if len(s.strip()) > 10]
            
            for aspect_name, aspect_info in aspect_data.items():
                for keyword in aspect_info['keywords']:
                    if keyword in text_lower:
                        aspect_data[aspect_name]['count'] += 1
                        aspect_data[aspect_name]['segments'].append(i)
                        relevant_sentences = [s for s in sentences if keyword in s.lower()]
                        aspect_data[aspect_name]['all_sentences'].extend(relevant_sentences)
                        for sent in relevant_sentences:
                            aspect_data[aspect_name]['sentiment_scores'].append(self.sentiment_analyzer.polarity_scores(sent)['compound'])
                        break
        
        aspect_summary = {}
        for aspect_name, data in aspect_data.items():
            if data['count'] < self.min_mentions:
                continue
            
            avg_sentiment = np.mean(data['sentiment_scores']) if data['sentiment_scores'] else 0.0
            sentiment_label = 'positive' if avg_sentiment >= 0.05 else ('negative' if avg_sentiment <= -0.05 else 'neutral')
            
            aspect_summary[aspect_name] = {
                'count': data['count'],
                'avg_sentiment': float(avg_sentiment),
                'sentiment_label': sentiment_label,
                'positive_mentions': sum(1 for s in data['sentiment_scores'] if s >= 0.05),
                'negative_mentions': sum(1 for s in data['sentiment_scores'] if s <= -0.05),
                'neutral_mentions': sum(1 for s in data['sentiment_scores'] if -0.05 < s < 0.05),
                'best_example': self.extract_contextual_example(data['all_sentences'][:20], data['keywords']),
                'segments': list(set(data['segments']))
            }
        
        return {'aspects': dict(sorted(aspect_summary.items(), key=lambda x: x[1]['count'], reverse=True))}


class IntelligentTopicModeler:
    def __init__(self, n_topics: int = 5):
        self.n_topics = n_topics
        self.vectorizer = TfidfVectorizer(max_features=150, stop_words='english', ngram_range=(1, 2), min_df=2)
        self.lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
    
    def generate_topic_label(self, top_words: List[str]) -> str:
        words_str = ' '.join(top_words).lower()
        labels = {
            ('battery', 'charge', 'power', 'life'): "Battery & Power",
            ('screen', 'display', 'brightness', 'resolution'): "Display & Screen",
            ('camera', 'photo', 'picture', 'video'): "Camera & Photography",
            ('price', 'cost', 'worth', 'value', 'money'): "Pricing & Value",
            ('design', 'look', 'build', 'quality'): "Design & Build Quality",
            ('performance', 'speed', 'fast', 'processor'): "Performance & Speed",
            ('feature', 'function', 'capability', 'option'): "Features & Functionality",
            ('size', 'weight', 'portable', 'compact'): "Size & Portability",
            ('software', 'app', 'interface', 'ui'): "Software & Interface",
            ('watch', 'wear', 'wrist'): "Wearable Experience",
        }
        for keywords, label in labels.items():
            if any(word in words_str for word in keywords):
                return label
        return f"{top_words[0].title()} & {top_words[1].title()}"
    
    def fit_topics(self, segments: List[Dict]) -> Dict:
        texts = [seg['text'] for seg in segments]
        try:
            X = self.vectorizer.fit_transform(texts)
            self.lda.fit(X)
            topic_dist = self.lda.transform(X)
        except:
            return {'topics': [{'id': 0, 'label': 'General Discussion', 'top_words': [], 'num_segments': len(segments)}], 'topic_distribution': np.ones((len(segments), 1))}
        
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
                'label': self.generate_topic_label(top_words),
                'top_words': top_words[:8],
                'word_weights': [float(topic[i]) for i in top_indices[:8]],
                'num_segments': sum(1 for s in segments if s.get('topic') == topic_idx)
            })
        
        return {'topics': sorted(topics, key=lambda x: x['num_segments'], reverse=True), 'topic_distribution': topic_dist}


class Visualizer:
    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_aspect_sentiment(self, aspect_data: Dict, video_title: str, save: bool = True):
        aspects = aspect_data['aspects']
        if not aspects:
            return
        
        aspect_names = []
        positive_counts, negative_counts, neutral_counts = [], [], []
        
        for name, data in list(aspects.items())[:15]:
            aspect_names.append(name.title())
            positive_counts.append(data['positive_mentions'])
            negative_counts.append(data['negative_mentions'])
            neutral_counts.append(data['neutral_mentions'])
        
        fig = go.Figure()
        fig.add_trace(go.Bar(y=aspect_names, x=positive_counts, name='Positive', orientation='h', marker=dict(color='green')))
        fig.add_trace(go.Bar(y=aspect_names, x=neutral_counts, name='Neutral', orientation='h', marker=dict(color='gray')))
        fig.add_trace(go.Bar(y=aspect_names, x=negative_counts, name='Negative', orientation='h', marker=dict(color='red')))
        fig.update_layout(title=f"Aspect Sentiment - {video_title[:50]}", xaxis_title="Mentions", yaxis_title="Aspect", barmode='stack', height=600)
        
        if save:
            fig.write_html(os.path.join(self.output_dir, f"aspect_sentiment_{self._sanitize_filename(video_title)}.html"))
        fig.show()
    
    def plot_sentiment_timeline(self, segments: List[Dict], video_title: str, save: bool = True):
        times = [(s['start'] + s['end']) / 2 for s in segments]
        compounds = [s['sentiment']['compound'] for s in segments]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=times, y=compounds, mode='lines+markers', name='Sentiment', line=dict(color='blue', width=2), marker=dict(size=8)))
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(title=f"Sentiment Timeline - {video_title[:50]}", xaxis_title="Time (seconds)", yaxis_title="Sentiment Score", yaxis_range=[-1, 1])
        
        if save:
            fig.write_html(os.path.join(self.output_dir, f"sentiment_timeline_{self._sanitize_filename(video_title)}.html"))
        fig.show()
    
    def plot_wordcloud(self, text: str, title: str, save: bool = True):
        wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(text)
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title[:50], fontsize=16)
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.output_dir, f"wordcloud_{self._sanitize_filename(title)}.png"), dpi=150, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        return re.sub(r'[^\w\s-]', '', filename).strip()[:50]


class YouTubeAnalysisPipeline:
    def __init__(self, config: Config = None):
        self.config = config if config else Config()
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.config.AUDIO_DIR, exist_ok=True)
        
        self.metadata_extractor = YouTubeMetadataExtractor()
        self.transcriber = AudioTranscriber(self.config.WHISPER_MODEL, self.config.AUDIO_DIR)
        self.segment_creator = SegmentCreator()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.aspect_extractor = ImprovedAspectExtractor(self.config.MIN_ASPECT_MENTIONS)
        self.topic_modeler = IntelligentTopicModeler(self.config.N_TOPICS)
        self.summarizer = EnhancedSummarizer(self.config.SUMMARIZATION_MODEL)
        self.visualizer = Visualizer(self.config.OUTPUT_DIR)
        self.results = []
    
    def analyze_video(self, video_url: str) -> Dict:
        result = {'url': video_url}
        
        metadata = self.metadata_extractor.extract_metadata(video_url)
        if not metadata:
            return None
        result['metadata'] = metadata
        
        audio_path = self.transcriber.download_audio(video_url, metadata['video_id'])
        if not audio_path:
            return None
        
        transcript = self.transcriber.transcribe_with_timestamps(audio_path)
        result['transcript'] = transcript
        
        segments = self.segment_creator.create_segments(transcript, self.config.SEGMENT_DURATION)
        segments, global_sentiment = self.sentiment_analyzer.analyze_segments(segments)
        result['segments'] = segments
        result['global_sentiment'] = global_sentiment
        
        aspect_data = self.aspect_extractor.extract_aspects_with_context(segments)
        result['aspects'] = aspect_data
        
        topic_data = self.topic_modeler.fit_topics(segments)
        result['topics'] = topic_data
        
        summaries = self.summarizer.generate_comprehensive_summary(segments)
        result['summaries'] = summaries
        
        self.visualizer.plot_aspect_sentiment(aspect_data, metadata['title'])
        self.visualizer.plot_sentiment_timeline(segments, metadata['title'])
        all_text = ' '.join([s['text'] for s in segments])
        self.visualizer.plot_wordcloud(all_text, f"Word Cloud - {metadata['title']}")
        
        if os.path.exists(audio_path):
            os.remove(audio_path)
        
        return result
    
    def analyze_multiple_videos(self, video_urls: List[str]) -> List[Dict]:
        self.results = []
        for url in video_urls:
            result = self.analyze_video(url)
            if result:
                self.results.append(result)
        return self.results
    
    def display_dashboard(self):
        if not self.results:
            return
        
        print("\n" + "="*70)
        print(" "*20 + "PRODUCT REVIEW ANALYSIS")
        print("="*70 + "\n")
        
        for i, result in enumerate(self.results, 1):
            meta = result['metadata']
            summaries = result['summaries']
            aspect_data = result['aspects']
            topics = result['topics']['topics']
            
            print(f"\nVIDEO {i}: {meta['title']}")
            print(f"Author: {meta['author']} | Duration: {meta['duration_string']} | Views: {meta['view_count']:,}")
            print(f"\nSUMMARY: {summaries['comprehensive_summary']['abstractive']}")
            print(f"\nPOSITIVE: {summaries['positive_highlights']['abstractive']}")
            print(f"NEGATIVE: {summaries['negative_points']['abstractive']}")
            
            print(f"\nASPECTS:")
            for aspect_name, data in list(aspect_data['aspects'].items())[:8]:
                emoji = '✅' if data['sentiment_label'] == 'positive' else ('❌' if data['sentiment_label'] == 'negative' else '➖')
                print(f"  {emoji} {aspect_name.upper()}: {data['count']} mentions ({data['sentiment_label']}) - \"{data['best_example'][:80]}...\"")
            
            print(f"\nTOPICS:")
            for topic in topics[:5]:
                print(f"  • {topic['label']}: {', '.join(topic['top_words'][:5])}")
            print()
    
    def save_results(self, filename: str = "analysis_results.json"):
        filepath = os.path.join(self.config.OUTPUT_DIR, filename)
        clean_results = []
        
        for r in self.results:
            top_aspects = {name: {k: v for k, v in data.items() if k != 'segments'} 
                          for name, data in list(r['aspects']['aspects'].items())[:15]}
            
            clean_results.append({
                'metadata': r['metadata'],
                'global_sentiment': r['global_sentiment'],
                'aspects': top_aspects,
                'summaries': {
                    'comprehensive': r['summaries']['comprehensive_summary']['abstractive'],
                    'positive_highlights': r['summaries']['positive_highlights']['abstractive'],
                    'negative_points': r['summaries']['negative_points']['abstractive'],
                    'key_takeaways': r['summaries']['key_takeaways']
                },
                'num_segments': len(r['segments']),
                'topics': r['topics']['topics']
            })
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(clean_results, f, indent=2, ensure_ascii=False)


def main():
    video_urls = [
        "https://youtu.be/tlGdNOtdVoU?si=GHnzm5l4XNw5yZ77",
        "https://youtu.be/K71CXAO636U?si=SsVQBfzT-fcbJXnC"
    ]
    
    config = Config()
    pipeline = YouTubeAnalysisPipeline(config)
    results = pipeline.analyze_multiple_videos(video_urls)
    pipeline.display_dashboard()
    pipeline.save_results()


if __name__ == "__main__":
    main()