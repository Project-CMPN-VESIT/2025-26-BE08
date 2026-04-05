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

import re
from typing import List, Dict, Tuple
from collections import defaultdict
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


import re
import json
import os
from typing import List, Dict
from collections import defaultdict
import numpy as np
import plotly.graph_objects as go
from datetime import datetime



class ProductExtractor:
    """Extract product names from video metadata and content with strict validation."""
    
    # Specific product patterns with brand+model
    PRODUCT_PATTERNS = [
        # Apple products
        r'(?i)\b(iphone)\s+(\d+)\s*(pro\s*max|pro|plus|mini)?\b',
        r'(?i)\b(ipad)\s+(pro|air|mini)?\s*(\d+)?\b',
        r'(?i)\b(macbook)\s+(pro|air)\s*(\d+)?\b',
        r'(?i)\b(apple\s*watch)\s+(ultra|series\s*\d+|se)\b',
        r'(?i)\b(airpods)\s+(pro|max|\d+)?\b',
        
        # Samsung products - IMPROVED PATTERNS
        r'(?i)\b(galaxy)\s+(m\d+|a\d+|s\d+|z\s*(?:fold|flip)\s*\d+|watch\s*\d*(?:\s*ultra)?|buds\s*(?:pro|\d+)?)\b',
        r'(?i)\b(samsung\s+galaxy)\s+(m\d+|a\d+|s\d+|note\s*\d+|watch\s*\d*)\b',
        
        # Google products
        r'(?i)\b(pixel)\s+(\d+[a-z]?)\s*(pro|xl|a)?\b',
        r'(?i)\b(google\s+pixel)\s+(\d+)\s*(pro|xl)?\b',
        
        # Other brands
        r'(?i)\b(oneplus)\s+(\d+[a-z]?)\s*(pro|t)?\b',
        r'(?i)\b(nothing\s+phone)\s+(\d+[a-z]?)\b',
        r'(?i)\b(xiaomi|redmi)\s+(\d+[a-z]?)\s*(pro|ultra)?\b',
        
        # Smart devices
        r'(?i)\b(echo)\s+(dot|show|studio)\s*(\d+)?\b',
        r'(?i)\b(nest)\s+(hub|mini|audio)\b',
        r'(?i)\b(kindle)\s+(paperwhite|oasis|scribe)?\b',
    ]
    
    # Known valid brands (MUST have one of these)
    KNOWN_BRANDS = {
        'apple', 'iphone', 'ipad', 'macbook', 'airpods', 'samsung', 'galaxy',
        'google', 'pixel', 'oneplus', 'xiaomi', 'redmi', 'nothing', 'oppo',
        'vivo', 'realme', 'sony', 'nokia', 'motorola', 'asus', 'lg',
        'amazon', 'echo', 'kindle', 'nest', 'dyson', 'bose', 'jbl',
        'playstation', 'xbox', 'nintendo', 'tesla', 'fitbit', 'garmin'
    }
    
    # INVALID words that should NEVER be products
    FORBIDDEN_WORDS = {
        'review', 'unboxing', 'comparison', 'vs', 'versus', 'after', 'before',
        'the', 'this', 'that', 'these', 'those', 'both', 'many', 'some', 'all',
        'first', 'second', 'best', 'worst', 'top', 'new', 'old', 'latest',
        'honest', 'real', 'full', 'complete', 'ultimate', 'detailed', 'months',
        'weeks', 'days', 'years', 'worth', 'buying', 'should', 'must', 'video'
    }
    
    @staticmethod
    def clean_product_name(product: str) -> str:
        """Clean and normalize product name."""
        # Remove extra spaces
        product = re.sub(r'\s+', ' ', product).strip()
        
        # Remove trailing/leading common words
        product = re.sub(r'^\s*(the|a|an)\s+', '', product, flags=re.IGNORECASE)
        product = re.sub(r'\s+(review|unboxing)$', '', product, flags=re.IGNORECASE)
        
        return product.title()
    
    @staticmethod
    def is_valid_product(product: str) -> bool:
        """Validate if extracted text is actually a product."""
        product_lower = product.lower()
        words = product_lower.split()
        
        # Must not be empty or too short
        if not product or len(product) < 3:
            return False
        
        # Must not contain forbidden words
        if any(forbidden in words for forbidden in ProductExtractor.FORBIDDEN_WORDS):
            return False
        
        # Must not be ONLY forbidden words
        if all(word in ProductExtractor.FORBIDDEN_WORDS for word in words):
            return False
        
        # Must contain a known brand OR a model number
        has_brand = any(brand in product_lower for brand in ProductExtractor.KNOWN_BRANDS)
        has_model_number = bool(re.search(r'\d+', product))
        
        if not (has_brand or has_model_number):
            return False
        
        # Must not be too long (likely a sentence)
        if len(words) > 6:
            return False
        
        # Must not be standalone generic words
        generic_standalone = {'pro', 'max', 'ultra', 'plus', 'mini', 'lite', 'air'}
        if len(words) == 1 and product_lower in generic_standalone:
            return False
        
        return True
    
    @staticmethod
    def extract_from_tags(tags: list) -> List[str]:
        """Extract products from video tags (most reliable source)."""
        products = []
        
        for tag in (tags or []):
            tag_clean = ProductExtractor.clean_product_name(tag)
            
            # Tags are usually accurate, so lighter validation
            if ProductExtractor.is_valid_product(tag_clean):
                products.append(tag_clean)
        
        return products[:2]  # Max 2 from tags
    
    @staticmethod
    def extract_from_title(title: str) -> List[str]:
        """Extract products from title using strict patterns."""
        products = set()
        
        # Method 1: Pattern matching (most reliable)
        for pattern in ProductExtractor.PRODUCT_PATTERNS:
            matches = re.findall(pattern, title)
            for match in matches:
                if isinstance(match, tuple):
                    # Join tuple parts (brand + model)
                    product = ' '.join([m.strip() for m in match if m.strip()])
                else:
                    product = match.strip()
                
                product = ProductExtractor.clean_product_name(product)
                
                if ProductExtractor.is_valid_product(product):
                    products.add(product)
        
        if products:
            return list(products)
        
        # Method 2: Brand + next 1-2 words (fallback)
        title_lower = title.lower()
        for brand in ProductExtractor.KNOWN_BRANDS:
            if brand in title_lower:
                # Find brand position and extract context
                pattern = rf'\b{re.escape(brand)}\s+([a-z0-9]+(?:\s+[a-z0-9]+)?)\b'
                match = re.search(pattern, title_lower, re.IGNORECASE)
                
                if match:
                    context = match.group(1)
                    # Validate context is not a forbidden word
                    if context.lower() not in ProductExtractor.FORBIDDEN_WORDS:
                        product = f"{brand.title()} {context.title()}"
                        if ProductExtractor.is_valid_product(product):
                            products.add(product)
                            break
        
        return list(products)[:2]
    
    @staticmethod
    def extract_products(title: str, description: str = "", tags: list = None) -> List[str]:
        """Main extraction method with prioritization."""
        
        # Priority 1: Tags (most accurate)
        products_from_tags = ProductExtractor.extract_from_tags(tags)
        if products_from_tags:
            return products_from_tags
        
        # Priority 2: Title patterns
        products_from_title = ProductExtractor.extract_from_title(title)
        if products_from_title:
            return products_from_title
        
        # Priority 3: Description (if available)
        if description:
            products_from_desc = ProductExtractor.extract_from_title(description[:200])
            if products_from_desc:
                return products_from_desc[:1]  # Max 1 from description
        
        # Last resort: Generic extraction with strict validation
        # Look for capitalized phrases near beginning of title
        first_words = ' '.join(title.split()[:8])
        capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z0-9][a-z0-9]*){1,2}\b', first_words)
        
        for cap in capitalized:
            if ProductExtractor.is_valid_product(cap):
                return [cap]
        
        # Ultimate fallback
        return ["Unknown Product"]


class CrossVideoComparator:
    """Compare products across multiple video analyses."""
    
    def __init__(self, results: List[Dict]):
        self.results = results
        self.product_map = self._map_products()
        self.comparison_type = self._determine_comparison_type()
    
    def _map_products(self) -> Dict:
        """Map each video to its primary product(s) with deduplication."""
        product_map = {}
        
        for i, result in enumerate(self.results):
            meta = result['metadata']
            
            # Extract products using enhanced extractor
            products = ProductExtractor.extract_products(
                meta['title'], 
                meta.get('description', ''),
                meta.get('tags', [])
            )
            
            # Deduplicate similar products within same video
            unique_products = []
            for product in products:
                product_lower = product.lower()
                
                # Check if too similar to existing
                is_duplicate = False
                for existing in unique_products:
                    existing_lower = existing.lower()
                    
                    # Check various similarity conditions
                    if (product_lower == existing_lower or
                        product_lower in existing_lower or
                        existing_lower in product_lower or
                        # Check if same base product (e.g., "Galaxy" matches "Galaxy Watch")
                        (len(product_lower.split()) > 1 and 
                        product_lower.split()[0] == existing_lower.split()[0] and
                        any(char.isdigit() for char in product_lower))):
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    unique_products.append(product)
            
            # Store only up to 2 unique products per video
            product_map[i] = {
                'products': unique_products[:2],
                'title': meta['title'],
                'author': meta['author'],
                'video_id': meta['video_id']
            }
            
            # DEBUG: Print inside loop for each video
            print(f"\n🔍 Video {i}: {meta['title']}")
            print(f"   Extracted: {products}")
            print(f"   After dedup: {unique_products}")
        
        return product_map
    
    def _determine_comparison_type(self) -> str:
        """Determine if videos review same or different products with improved matching."""
        
        if len(self.results) == 1:
            return "same_product"
        
        # Collect all products
        all_products = []
        for info in self.product_map.values():
            all_products.extend(info['products'])
        
        # Remove "Unknown Product"
        all_products = [p for p in all_products if p != "Unknown Product"]
        
        if len(all_products) < 2:
            return "same_product"
        
        # Normalize and group similar products
        product_groups = defaultdict(list)
        
        for product in all_products:
            product_lower = product.lower()
            
            # Extract full model identifier (brand + model number/name)
            # For "samsung galaxy m33" -> "samsung galaxy m33"
            # For "samsung galaxy a16" -> "samsung galaxy a16"
            words = product_lower.split()
            
            # Use first 3 words or until we have brand+model (e.g., "samsung galaxy m33")
            # This prevents "samsung galaxy m33" and "samsung galaxy a16" from grouping together
            if len(words) >= 3:
                # Use brand + series + model (e.g., "samsung galaxy m33")
                base_name = ' '.join(words[:3])
            elif len(words) == 2:
                # Use both words
                base_name = ' '.join(words[:2])
            else:
                # Single word
                base_name = words[0] if words else product_lower
            
            # Group by this more specific base name
            product_groups[base_name].append(product)
        
        # Debug output
        print(f"\n🔍 Product grouping:")
        for base, products in product_groups.items():
            print(f"   '{base}': {products}")
        
        # Find largest group
        max_group_size = max(len(group) for group in product_groups.values())
        total_videos = len(self.results)
        
        # If largest group covers 80%+ of videos (stricter threshold), it's same product
        threshold = 0.8
        is_same = max_group_size >= total_videos * threshold
        
        print(f"   Max group size: {max_group_size}/{total_videos} (threshold: {threshold})")
        print(f"   Decision: {'SAME product' if is_same else 'DIFFERENT products'}")
        
        return "same_product" if is_same else "different_products"

    
    def _compare_same_product(self) -> Dict:
        """Compare reviews of the same product across multiple reviewers."""
        # Find the most mentioned product
        product_counts = defaultdict(int)
        for info in self.product_map.values():
            for product in info['products']:
                product_counts[product] += 1
        
        main_product = max(product_counts.items(), key=lambda x: x[1])[0]
        
        # Aggregate aspects across all videos
        aspect_aggregation = defaultdict(lambda: {
            'sentiments': [], 'counts': [], 'examples': [], 
            'reviewers': [], 'pos_mentions': [], 'neg_mentions': []
        })
        
        for i, result in enumerate(self.results):
            aspects = result['aspects']['aspects']
            reviewer = self.product_map[i]['author']
            
            for aspect_name, data in aspects.items():
                aspect_aggregation[aspect_name]['sentiments'].append(data['avg_sentiment'])
                aspect_aggregation[aspect_name]['counts'].append(data['count'])
                aspect_aggregation[aspect_name]['examples'].append(data['best_example'])
                aspect_aggregation[aspect_name]['reviewers'].append(reviewer)
                aspect_aggregation[aspect_name]['pos_mentions'].append(data['positive_mentions'])
                aspect_aggregation[aspect_name]['neg_mentions'].append(data['negative_mentions'])
        
        # Calculate consensus
        aspect_comparison = {}
        for aspect_name, agg_data in aspect_aggregation.items():
            sentiments = agg_data['sentiments']
            avg_sentiment = np.mean(sentiments)
            std_sentiment = np.std(sentiments) if len(sentiments) > 1 else 0
            
            # Consensus check: low standard deviation = agreement
            consensus = "Strong Agreement" if std_sentiment < 0.2 else (
                "Moderate Agreement" if std_sentiment < 0.4 else "Disagreement"
            )
            
            aspect_comparison[aspect_name] = {
                'avg_sentiment': float(avg_sentiment),
                'std_sentiment': float(std_sentiment),
                'consensus': consensus,
                'sentiment_label': 'positive' if avg_sentiment >= 0.05 else (
                    'negative' if avg_sentiment <= -0.05 else 'neutral'
                ),
                'total_mentions': sum(agg_data['counts']),
                'reviewer_sentiments': dict(zip(agg_data['reviewers'], sentiments)),
                'best_examples': agg_data['examples'][:3],
                'total_positive': sum(agg_data['pos_mentions']),
                'total_negative': sum(agg_data['neg_mentions'])
            }
        
        # Overall verdict
        overall_sentiment = np.mean([data['avg_sentiment'] for data in aspect_comparison.values()])
        agreed_aspects = [name for name, data in aspect_comparison.items() 
                         if data['consensus'] == "Strong Agreement"]
        disputed_aspects = [name for name, data in aspect_comparison.items() 
                           if data['consensus'] == "Disagreement"]
        
        return {
            'type': 'same_product',
            'product': main_product,
            'num_reviewers': len(self.results),
            'reviewers': [self.product_map[i]['author'] for i in range(len(self.results))],
            'overall_sentiment': float(overall_sentiment),
            'overall_label': 'positive' if overall_sentiment >= 0.05 else (
                'negative' if overall_sentiment <= -0.05 else 'mixed'
            ),
            'aspects': dict(sorted(aspect_comparison.items(), 
                                  key=lambda x: x[1]['total_mentions'], reverse=True)),
            'agreed_aspects': agreed_aspects,
            'disputed_aspects': disputed_aspects,
            'verdict': self._generate_verdict(main_product, aspect_comparison, agreed_aspects, disputed_aspects)
        }
    
    def _compare_different_products(self) -> Dict:
        """Compare different products across videos."""
        product_comparison = defaultdict(lambda: {
            'videos': [], 'reviewers': [], 'aspects': defaultdict(lambda: {
                'sentiment': [], 'mentions': [], 'examples': []
            }), 'overall_sentiments': [], 'summaries': []
        })
        
        # Map each product to its data
        for i, result in enumerate(self.results):
            products = self.product_map[i]['products']
            reviewer = self.product_map[i]['author']
            
            for product in products:
                product_comparison[product]['videos'].append(i)
                product_comparison[product]['reviewers'].append(reviewer)
                product_comparison[product]['overall_sentiments'].append(
                    result['global_sentiment']['compound']
                )
                product_comparison[product]['summaries'].append(
                    result['summaries']['comprehensive_summary']['abstractive']
                )
                
                # Aggregate aspects
                for aspect_name, data in result['aspects']['aspects'].items():
                    product_comparison[product]['aspects'][aspect_name]['sentiment'].append(
                        data['avg_sentiment']
                    )
                    product_comparison[product]['aspects'][aspect_name]['mentions'].append(
                        data['count']
                    )
                    product_comparison[product]['aspects'][aspect_name]['examples'].append(
                        data['best_example']
                    )
        
        # Build comparison table
        comparison_table = {}
        for product, data in product_comparison.items():
            avg_sentiment = np.mean(data['overall_sentiments'])
            
            # Top aspects
            aspect_summary = {}
            for aspect_name, aspect_data in data['aspects'].items():
                aspect_summary[aspect_name] = {
                    'avg_sentiment': float(np.mean(aspect_data['sentiment'])),
                    'total_mentions': sum(aspect_data['mentions']),
                    'label': 'positive' if np.mean(aspect_data['sentiment']) >= 0.05 else (
                        'negative' if np.mean(aspect_data['sentiment']) <= -0.05 else 'neutral'
                    ),
                    'best_example': aspect_data['examples'][0] if aspect_data['examples'] else ""
                }
            
            # Sort aspects by mentions
            top_aspects = dict(sorted(aspect_summary.items(), 
                                     key=lambda x: x[1]['total_mentions'], reverse=True)[:10])
            
            comparison_table[product] = {
                'reviewers': list(set(data['reviewers'])),
                'num_videos': len(data['videos']),
                'overall_sentiment': float(avg_sentiment),
                'overall_label': 'positive' if avg_sentiment >= 0.05 else (
                    'negative' if avg_sentiment <= -0.05 else 'mixed'
                ),
                'aspects': top_aspects,
                'summary': data['summaries'][0] if data['summaries'] else "",
                'strengths': [name for name, asp in top_aspects.items() 
                             if asp['label'] == 'positive'][:5],
                'weaknesses': [name for name, asp in top_aspects.items() 
                              if asp['label'] == 'negative'][:5]
            }
        
        # Find common aspects across products
        all_aspects = set()
        for product_data in comparison_table.values():
            all_aspects.update(product_data['aspects'].keys())
        
        common_aspects = {}
        for aspect in all_aspects:
            aspect_by_product = {}
            for product, data in comparison_table.items():
                if aspect in data['aspects']:
                    aspect_by_product[product] = {
                        'sentiment': data['aspects'][aspect]['avg_sentiment'],
                        'label': data['aspects'][aspect]['label'],
                        'mentions': data['aspects'][aspect]['total_mentions']
                    }
            
            if len(aspect_by_product) >= 2:  # Mentioned in at least 2 products
                common_aspects[aspect] = aspect_by_product
        
        # Winner analysis
        winner = max(comparison_table.items(), key=lambda x: x[1]['overall_sentiment'])
        
        return {
            'type': 'different_products',
            'num_products': len(comparison_table),
            'products': list(comparison_table.keys()),
            'comparison_table': comparison_table,
            'common_aspects': common_aspects,
            'winner': {
                'product': winner[0],
                'sentiment': winner[1]['overall_sentiment'],
                'strengths': winner[1]['strengths']
            },
            'recommendation': self._generate_recommendation(comparison_table, common_aspects)
        }
    
    def _generate_verdict(self, product: str, aspects: Dict, agreed: List, disputed: List) -> str:
        """Generate a verdict for same-product comparison."""
        positive_aspects = [name for name, data in aspects.items() 
                           if data['sentiment_label'] == 'positive' and name in agreed]
        negative_aspects = [name for name, data in aspects.items() 
                           if data['sentiment_label'] == 'negative' and name in agreed]
        
        verdict = f"Reviewers generally agree on {product}. "
        
        if positive_aspects:
            verdict += f"Consensus strengths: {', '.join(positive_aspects[:3])}. "
        if negative_aspects:
            verdict += f"Common concerns: {', '.join(negative_aspects[:3])}. "
        if disputed:
            verdict += f"Disagreement on: {', '.join(disputed[:2])}."
        
        return verdict.strip()
    
    def _generate_recommendation(self, comparison: Dict, common_aspects: Dict) -> str:
        """Generate recommendations for different products."""
        sorted_products = sorted(comparison.items(), 
                                key=lambda x: x[1]['overall_sentiment'], reverse=True)
        
        best = sorted_products[0]
        rec = f"Based on {len(sorted_products)} product(s), {best[0]} leads with "
        rec += f"overall {best[1]['overall_label']} sentiment. "
        
        if best[1]['strengths']:
            rec += f"Key strengths: {', '.join(best[1]['strengths'][:3])}. "
        
        if len(sorted_products) > 1:
            rec += f"Alternatives include {sorted_products[1][0]}."
        
        return rec
    
    def save_results(self, output_dir: str = "output", filename: str = None):
        """Save comprehensive comparison results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Get comparison data
        comparison_data = self.compare()
        
        # Generate timestamp for filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = filename or f"comparison_{timestamp}"
        
        # 1. Save raw JSON data
        json_path = os.path.join(output_dir, f"{base_filename}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(comparison_data, f, indent=2, ensure_ascii=False)
        
        # 2. Save detailed text report
        report = self.generate_report()
        report_path = os.path.join(output_dir, f"{base_filename}_report.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        # 3. Save product mapping
        product_map_path = os.path.join(output_dir, f"{base_filename}_product_map.json")
        with open(product_map_path, 'w', encoding='utf-8') as f:
            json.dump(self.product_map, f, indent=2, ensure_ascii=False)
        
        # 4. Save summary statistics
        stats = self._generate_statistics(comparison_data)
        stats_path = os.path.join(output_dir, f"{base_filename}_statistics.json")
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        # 5. Generate and save visualizations
        try:
            self.visualize_comparison(output_dir)
            viz_path = os.path.join(output_dir, 
                                   f"{'same' if comparison_data['type'] == 'same_product' else 'different'}_product_comparison.html")
        except Exception as e:
            viz_path = f"Visualization failed: {str(e)}"
        
        # 6. Create a comprehensive markdown report
        md_report = self._generate_markdown_report(comparison_data)
        md_path = os.path.join(output_dir, f"{base_filename}_report.md")
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(md_report)
        
        # Return summary of saved files
        saved_files = {
            'json_data': json_path,
            'text_report': report_path,
            'product_mapping': product_map_path,
            'statistics': stats_path,
            'visualization': viz_path,
            'markdown_report': md_path,
            'output_directory': output_dir,
            'timestamp': timestamp,
            'comparison_type': comparison_data['type']
        }
        
        print(f"\n✅ Results saved successfully!")
        print(f"📁 Output directory: {output_dir}")
        print(f"📊 Files created:")
        for file_type, path in saved_files.items():
            if file_type not in ['output_directory', 'timestamp', 'comparison_type']:
                print(f"   • {file_type}: {os.path.basename(path)}")
        
        return saved_files
    
    def _generate_statistics(self, comparison_data: Dict) -> Dict:
        """Generate statistical summary of the comparison."""
        stats = {
            'generated_at': datetime.now().isoformat(),
            'comparison_type': comparison_data['type'],
            'total_videos': len(self.results)
        }
        
        if comparison_data['type'] == 'same_product':
            stats.update({
                'product': comparison_data['product'],
                'num_reviewers': comparison_data['num_reviewers'],
                'overall_sentiment': comparison_data['overall_sentiment'],
                'overall_label': comparison_data['overall_label'],
                'total_aspects': len(comparison_data['aspects']),
                'agreed_aspects': len(comparison_data['agreed_aspects']),
                'disputed_aspects': len(comparison_data['disputed_aspects']),
                'aspect_breakdown': {
                    'positive': len([a for a in comparison_data['aspects'].values() 
                                   if a['sentiment_label'] == 'positive']),
                    'negative': len([a for a in comparison_data['aspects'].values() 
                                   if a['sentiment_label'] == 'negative']),
                    'neutral': len([a for a in comparison_data['aspects'].values() 
                                  if a['sentiment_label'] == 'neutral'])
                }
            })
        else:
            stats.update({
                'num_products': comparison_data['num_products'],
                'products': comparison_data['products'],
                'winner': comparison_data['winner']['product'],
                'winner_sentiment': comparison_data['winner']['sentiment'],
                'common_aspects_count': len(comparison_data['common_aspects']),
                'product_sentiments': {
                    product: data['overall_sentiment'] 
                    for product, data in comparison_data['comparison_table'].items()
                }
            })
        
        return stats
    
    def _generate_markdown_report(self, comparison_data: Dict) -> str:
        """Generate a markdown-formatted comprehensive report."""
        md = f"# Product Comparison Report\n\n"
        md += f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        md += f"**Comparison Type:** {comparison_data['type'].replace('_', ' ').title()}\n\n"
        md += "---\n\n"
        
        if comparison_data['type'] == 'same_product':
            md += f"## 📱 Product: {comparison_data['product']}\n\n"
            md += f"**Reviewers:** {', '.join(comparison_data['reviewers'])}\n\n"
            md += f"**Overall Sentiment:** {comparison_data['overall_label'].upper()} "
            md += f"({comparison_data['overall_sentiment']:.2f})\n\n"
            
            md += "## 🤝 Verdict\n\n"
            md += f"{comparison_data['verdict']}\n\n"
            
            md += "## ✅ Consensus Strengths\n\n"
            for aspect in comparison_data['agreed_aspects'][:5]:
                data = comparison_data['aspects'][aspect]
                if data['sentiment_label'] == 'positive':
                    md += f"- **{aspect.title()}**: {data['avg_sentiment']:.2f} "
                    md += f"({data['consensus']}, {data['total_mentions']} mentions)\n"
            
            md += "\n## ❌ Common Concerns\n\n"
            for aspect in comparison_data['agreed_aspects'][:5]:
                data = comparison_data['aspects'][aspect]
                if data['sentiment_label'] == 'negative':
                    md += f"- **{aspect.title()}**: {data['avg_sentiment']:.2f} "
                    md += f"({data['consensus']}, {data['total_mentions']} mentions)\n"
            
            if comparison_data['disputed_aspects']:
                md += "\n## ⚖️ Disputed Aspects\n\n"
                for aspect in comparison_data['disputed_aspects'][:3]:
                    data = comparison_data['aspects'][aspect]
                    md += f"- **{aspect.title()}**: Reviewers disagree "
                    md += f"(std: {data['std_sentiment']:.2f})\n"
            
            md += "\n## 📊 Detailed Aspect Analysis\n\n"
            md += "| Aspect | Avg Sentiment | Consensus | Mentions | Label |\n"
            md += "|--------|---------------|-----------|----------|-------|\n"
            for aspect, data in list(comparison_data['aspects'].items())[:10]:
                md += f"| {aspect.title()} | {data['avg_sentiment']:.2f} | "
                md += f"{data['consensus']} | {data['total_mentions']} | "
                md += f"{data['sentiment_label'].title()} |\n"
        
        else:  # different_products
            md += f"## 🔍 Comparing {comparison_data['num_products']} Products\n\n"
            md += f"**Products:** {', '.join(comparison_data['products'])}\n\n"
            
            md += "## 🏆 Winner\n\n"
            winner = comparison_data['winner']
            md += f"**{winner['product']}** (Sentiment: {winner['sentiment']:.2f})\n\n"
            md += f"**Key Strengths:** {', '.join(winner['strengths'][:3])}\n\n"
            
            md += "## 📊 Product Comparison Table\n\n"
            md += "| Product | Sentiment | Label | Videos | Strengths | Weaknesses |\n"
            md += "|---------|-----------|-------|--------|-----------|------------|\n"
            for product, data in comparison_data['comparison_table'].items():
                md += f"| {product} | {data['overall_sentiment']:.2f} | "
                md += f"{data['overall_label'].title()} | {data['num_videos']} | "
                md += f"{', '.join(data['strengths'][:2])} | "
                md += f"{', '.join(data['weaknesses'][:2])} |\n"
            
            md += f"\n## 💡 Recommendation\n\n"
            md += f"{comparison_data['recommendation']}\n\n"
            
            if comparison_data['common_aspects']:
                md += "## 🔄 Common Aspects Across Products\n\n"
                for aspect, products in list(comparison_data['common_aspects'].items())[:5]:
                    md += f"### {aspect.title()}\n\n"
                    for prod, info in products.items():
                        md += f"- **{prod}**: {info['label'].title()} "
                        md += f"({info['sentiment']:.2f}, {info['mentions']} mentions)\n"
                    md += "\n"
        
        md += "\n---\n\n"
        md += "*Report generated by CrossVideoComparator*\n"
        
        return md
    
    def visualize_comparison(self, output_dir: str = "output"):
        """Create visualizations for product comparison."""
        comparison_data = self.compare()
        
        if comparison_data['type'] == 'same_product':
            self._visualize_same_product(comparison_data, output_dir)
        else:
            self._visualize_different_products(comparison_data, output_dir)
    
    def _visualize_same_product(self, data: Dict, output_dir: str):
        """Visualize same-product comparison."""
        aspects = data['aspects']
        aspect_names = list(aspects.keys())[:10]
        
        # Radar chart of reviewer sentiments
        fig = go.Figure()
        
        for reviewer in data['reviewers']:
            sentiments = []
            for aspect_name in aspect_names:
                reviewer_sents = aspects[aspect_name]['reviewer_sentiments']
                sentiments.append(reviewer_sents.get(reviewer, 0))
            
            fig.add_trace(go.Scatterpolar(
                r=sentiments,
                theta=aspect_names,
                fill='toself',
                name=reviewer
            ))
        
        fig.update_layout(
            title=f"Reviewer Comparison: {data['product']}",
            polar=dict(radialaxis=dict(visible=True, range=[-1, 1])),
            showlegend=True,
            height=600
        )
        
        fig.write_html(f"{output_dir}/same_product_comparison.html")
        print(f"✅ Visualization saved: same_product_comparison.html")
    
    def _visualize_different_products(self, data: Dict, output_dir: str):
        """Visualize different products comparison."""
        products = list(data['comparison_table'].keys())
        
        # Get common aspects
        common_aspects = list(data['common_aspects'].keys())[:8]
        
        if not common_aspects:
            # Fallback: use top aspects from each product
            all_aspects = set()
            for product_data in data['comparison_table'].values():
                all_aspects.update(list(product_data['aspects'].keys())[:5])
            common_aspects = list(all_aspects)[:8]
        
        # Create heatmap
        heatmap_data = []
        for aspect in common_aspects:
            row = []
            for product in products:
                product_data = data['comparison_table'][product]
                if aspect in product_data['aspects']:
                    row.append(product_data['aspects'][aspect]['avg_sentiment'])
                else:
                    row.append(0)
            heatmap_data.append(row)
        
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=products,
            y=common_aspects,
            colorscale='RdYlGn',
            zmid=0,
            text=heatmap_data,
            texttemplate='%{text:.2f}',
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="Product Comparison: Aspect Sentiments",
            xaxis_title="Products",
            yaxis_title="Aspects",
            height=600
        )
        
        fig.write_html(f"{output_dir}/different_products_comparison.html")
        print(f"✅ Visualization saved: different_products_comparison.html")
    
    def generate_report(self) -> str:
        """Generate a text report of the comparison."""
        comparison_data = self.compare()
        
        report = "\n" + "="*80 + "\n"
        report += " " * 25 + "PRODUCT COMPARISON REPORT\n"
        report += "="*80 + "\n\n"
        
        if comparison_data['type'] == 'same_product':
            report += f"📱 PRODUCT: {comparison_data['product']}\n"
            report += f"👥 REVIEWERS: {', '.join(comparison_data['reviewers'])}\n"
            report += f"📊 OVERALL SENTIMENT: {comparison_data['overall_label'].upper()} "
            report += f"({comparison_data['overall_sentiment']:.2f})\n\n"
            
            report += "🤝 VERDICT:\n"
            report += f"   {comparison_data['verdict']}\n\n"
            
            report += "✅ AGREED STRENGTHS:\n"
            for aspect in comparison_data['agreed_aspects'][:5]:
                data = comparison_data['aspects'][aspect]
                if data['sentiment_label'] == 'positive':
                    report += f"   • {aspect.upper()}: {data['avg_sentiment']:.2f} "
                    report += f"({data['consensus']})\n"
            
            report += "\n❌ COMMON CONCERNS:\n"
            for aspect in comparison_data['agreed_aspects'][:5]:
                data = comparison_data['aspects'][aspect]
                if data['sentiment_label'] == 'negative':
                    report += f"   • {aspect.upper()}: {data['avg_sentiment']:.2f} "
                    report += f"({data['consensus']})\n"
            
            if comparison_data['disputed_aspects']:
                report += "\n⚖️ DISPUTED ASPECTS:\n"
                for aspect in comparison_data['disputed_aspects'][:3]:
                    data = comparison_data['aspects'][aspect]
                    report += f"   • {aspect.upper()}: Reviewers disagree "
                    report += f"(std: {data['std_sentiment']:.2f})\n"
        
        else:  # different_products
            report += f"🔍 COMPARING {comparison_data['num_products']} PRODUCTS\n"
            report += f"📦 PRODUCTS: {', '.join(comparison_data['products'])}\n\n"
            
            report += "🏆 WINNER:\n"
            winner = comparison_data['winner']
            report += f"   {winner['product']} (Sentiment: {winner['sentiment']:.2f})\n"
            report += f"   Strengths: {', '.join(winner['strengths'][:3])}\n\n"
            
            report += "📊 PRODUCT BREAKDOWN:\n"
            for product, data in comparison_data['comparison_table'].items():
                report += f"\n   {product.upper()} ({data['overall_label']})\n"
                report += f"   Reviewed by: {', '.join(data['reviewers'])}\n"
                report += f"   Sentiment: {data['overall_sentiment']:.2f}\n"
                report += f"   Videos: {data['num_videos']}\n"
                report += f"   Strengths: {', '.join(data['strengths'][:3])}\n"
                if data['weaknesses']:
                    report += f"   Weaknesses: {', '.join(data['weaknesses'][:3])}\n"
            
            report += f"\n💡 RECOMMENDATION:\n"
            report += f"   {comparison_data['recommendation']}\n"
        
        report += "\n" + "="*80 + "\n"
        return report

    def compare(self) -> Dict:
        """
        Main dispatcher method — decides whether to run same-product or different-product comparison.
        Returns a structured dictionary with comparison data.
        """
        try:
            if self.comparison_type == "same_product":
                print("\n🔄 Performing SAME PRODUCT comparison...")
                return self._compare_same_product()
            else:
                print("\n🔄 Performing DIFFERENT PRODUCTS comparison...")
                return self._compare_different_products()
        except Exception as e:
            print(f"⚠️ Error during compare(): {str(e)}")
            return {"error": str(e), "type": "unknown"}

    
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
    
# def main_with_comparison():
#     """Enhanced main function with product comparison."""
    
#     # Your existing video URLs
#     video_urls = [
#         "https://youtu.be/tlGdNOtdVoU?si=GHnzm5l4XNw5yZ77",
#         "https://youtu.be/K71CXAO636U?si=SsVQBfzT-fcbJXnC"
#     ]
    
#     # Initialize pipeline
#     config = Config()
#     pipeline = YouTubeAnalysisPipeline(config)
    
#     # Analyze all videos
#     print("Analyzing videos...")
#     results = pipeline.analyze_multiple_videos(video_urls)
    
#     # Show individual video analysis
#     print("\n📹 INDIVIDUAL VIDEO ANALYSIS")
#     pipeline.display_dashboard()
    
#     # NEW: Cross-video product comparison
#     print("\n🔄 CROSS-VIDEO PRODUCT COMPARISON")
#     comparator = CrossVideoComparator(results)
    
#     # Generate and display comparison report
#     report = comparator.generate_report()
#     print(report)
    
#     # Create comparison visualizations
#     comparator.visualize_comparison(config.OUTPUT_DIR)
    
#     # Get detailed comparison data
#     comparison_data = comparator.compare()
    
#     # Save everything
#     pipeline.save_results()
    
#     # Save comparison data separately
#     comparison_filepath = os.path.join(config.OUTPUT_DIR, "product_comparison.json")
#     with open(comparison_filepath, 'w', encoding='utf-8') as f:
#         json.dump(comparison_data, f, indent=2, ensure_ascii=False)
    
#     print(f"\n✅ Analysis complete! Check the '{config.OUTPUT_DIR}' folder for results.")
#     print(f"   - Individual analysis: analysis_results.json")
#     print(f"   - Product comparison: product_comparison.json")
#     print(f"   - Visualizations: *.html and *.png files")


# if __name__ == "__main__":
#     # main()
#     main_with_comparison()

def main_with_comparison():
    """Enhanced main function with product comparison."""
    
    # Your existing video URLs
    video_urls = [
        "https://youtu.be/6YWdYawsnNo?si=DyQmCPxfVHQvPdVw",
        "https://youtu.be/ZLIjzl4JqJI?si=Nco9sQWeEgrjbBIc"
    ]
    
    # Initialize pipeline
    config = Config()
    pipeline = YouTubeAnalysisPipeline(config)
    
    print("="*80)
    print("🎬 YOUTUBE VIDEO ANALYSIS WITH PRODUCT COMPARISON")
    print("="*80)
    print(f"\n📊 Analyzing {len(video_urls)} videos...")
    
    # Analyze all videos
    results = pipeline.analyze_multiple_videos(video_urls)
    
    if not results:
        print("❌ No results obtained from video analysis. Exiting.")
        return
    
    print(f"✅ Successfully analyzed {len(results)} video(s)\n")
    
    # Show individual video analysis
    print("\n" + "="*80)
    print("📹 INDIVIDUAL VIDEO ANALYSIS")
    print("="*80)
    pipeline.display_dashboard()
    
    # NEW: Cross-video product comparison
    print("\n" + "="*80)
    print("🔄 CROSS-VIDEO PRODUCT COMPARISON")
    print("="*80)
    
    try:
        # Create comparator with analyzed results
        comparator = CrossVideoComparator(results)
        
        # Generate and save all comparison results
        print("\n💾 Saving comparison results...")
        saved_files = comparator.save_results(
            output_dir=config.OUTPUT_DIR,
            filename=f"product_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        
        # Display the comparison report
        print("\n" + "="*80)
        print("📋 COMPARISON REPORT")
        print("="*80)
        report = comparator.generate_report()
        print(report)
        
        # Create comparison visualizations
        print("\n📊 Generating comparison visualizations...")
        comparator.visualize_comparison(config.OUTPUT_DIR)
        
        # Get detailed comparison data for additional processing if needed
        comparison_data = comparator.compare()
        
        # Display comparison summary
        print("\n" + "="*80)
        print("📈 COMPARISON SUMMARY")
        print("="*80)
        if comparison_data['type'] == 'same_product':
            print(f"✓ Product: {comparison_data['product']}")
            print(f"✓ Reviewers: {comparison_data['num_reviewers']}")
            print(f"✓ Overall Sentiment: {comparison_data['overall_label'].upper()}")
            print(f"✓ Aspects Analyzed: {len(comparison_data['aspects'])}")
            print(f"✓ Consensus Aspects: {len(comparison_data['agreed_aspects'])}")
        else:
            print(f"✓ Products Compared: {comparison_data['num_products']}")
            print(f"✓ Winner: {comparison_data['winner']['product']}")
            print(f"✓ Common Aspects: {len(comparison_data['common_aspects'])}")
        
    except Exception as e:
        print(f"⚠️ Error during comparison: {str(e)}")
        print("Continuing with individual analysis results...")
        saved_files = None
    
    # Save individual video analysis results
    print("\n💾 Saving individual analysis results...")
    pipeline.save_results()
    
    # Final summary
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\n📁 Results saved in: {config.OUTPUT_DIR}/")
    print("\n📄 Files created:")
    print("   Individual Analysis:")
    print("   • analysis_results.json - Complete analysis data")
    print("   • *.html - Interactive visualizations")
    print("   • *.png - Static charts (if generated)")
    
    if saved_files:
        print("\n   Product Comparison:")
        print(f"   • {os.path.basename(saved_files['json_data'])} - Raw comparison data")
        print(f"   • {os.path.basename(saved_files['text_report'])} - Text report")
        print(f"   • {os.path.basename(saved_files['markdown_report'])} - Markdown report")
        print(f"   • {os.path.basename(saved_files['statistics'])} - Statistics summary")
        print(f"   • {os.path.basename(saved_files['product_mapping'])} - Product mapping")
        viz_file = saved_files['visualization']
        if not viz_file.startswith('Visualization failed'):
            print(f"   • {os.path.basename(viz_file)} - Comparison visualization")
    
    print(f"\n🎉 All done! Check the '{config.OUTPUT_DIR}' folder for complete results.")
    
    return {
        'individual_results': results,
        'comparison_data': comparison_data if 'comparison_data' in locals() else None,
        'saved_files': saved_files,
        'output_directory': config.OUTPUT_DIR
    }




def main_custom_comparison(video_urls: list, output_dir: str = "output"):
    """Flexible main function with custom parameters.
    
    Args:
        video_urls: List of YouTube video URLs to analyze
        output_dir: Directory to save results (default: "output")
    
    Returns:
        Dictionary with results and saved file paths
    """
    
    # Initialize pipeline with custom output directory
    config = Config()
    config.OUTPUT_DIR = output_dir
    pipeline = YouTubeAnalysisPipeline(config)
    
    print(f"🎬 Analyzing {len(video_urls)} video(s)...")
    
    # Analyze videos
    results = pipeline.analyze_multiple_videos(video_urls)
    
    if not results or len(results) == 0:
        print("❌ No videos were successfully analyzed")
        return None
    
    print(f"✅ Analyzed {len(results)} video(s) successfully\n")
    
    # Individual analysis display
    pipeline.display_dashboard()
    
    # Product comparison
    print("\n" + "="*80)
    print("PRODUCT COMPARISON")
    print("="*80 + "\n")
    
    comparator = CrossVideoComparator(results)
    
    # Save comprehensive results
    saved_files = comparator.save_results(output_dir=output_dir)
    
    # Print report to console
    print(comparator.generate_report())
    
    # Save individual pipeline results
    pipeline.save_results()
    
    # Return everything
    return {
        'results': results,
        'comparison': comparator.compare(),
        'saved_files': saved_files,
        'output_dir': output_dir
    }


# Example usage
if __name__ == "__main__":
    # Option 1: Full featured main function
    results = main_with_comparison()
    # video_urls = [
    #     "https://youtu.be/6YWdYawsnNo?si=DyQmCPxfVHQvPdVw",
    #     "https://youtu.be/ZLIjzl4JqJI?si=Nco9sQWeEgrjbBIc"
    # ]
    
    # # Optional: specify a custom output directory name
    # output_dir = "comparison_results"
    
    # # Run the custom comparison pipeline
    # results = main_custom_comparison(video_urls, output_dir)