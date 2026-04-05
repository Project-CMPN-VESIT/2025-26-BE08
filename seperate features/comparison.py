import re
from typing import List, Dict, Tuple
from collections import defaultdict
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class ProductExtractor:
    """Extract product names from video metadata and content."""
    
    PRODUCT_PATTERNS = [
        r'(?i)(iphone|ipad|macbook|airpods|apple watch)\s*(\d+|\w+)?',
        r'(?i)(galaxy|samsung)\s*(s\d+|z\s*(?:fold|flip)\s*\d+|watch\s*\d*|buds\s*\w*)',
        r'(?i)(pixel)\s*(\d+\s*(?:pro|xl)?)',
        r'(?i)(oneplus)\s*(\d+\s*(?:pro|t)?)',
        r'(?i)(nothing)\s*(phone\s*\(\d+\))',
        r'(?i)(ps\d+|playstation\s*\d+|xbox\s*(?:series\s*[xs])?)',
        r'(?i)(nintendo\s*switch)',
        r'(?i)(watch\s*ultra\s*\d*|galaxy\s*watch\s*\d*)',
        r'(?i)(airpods\s*(?:pro|max)?)',
        r'(?i)(buds\s*(?:pro|live)?)',
    ]
    
    @staticmethod
    def extract_products(title: str, description: str = "") -> List[str]:
        """Extract product names from title and description."""
        text = f"{title} {description}".lower()
        products = set()
        
        for pattern in ProductExtractor.PRODUCT_PATTERNS:
            matches = re.findall(pattern, text)
            for match in matches:
                if isinstance(match, tuple):
                    product = ' '.join([m for m in match if m]).strip()
                else:
                    product = match.strip()
                if product:
                    products.add(product.title())
        
        # Fallback: extract capitalized phrases (likely product names)
        if not products:
            capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', title)
            products.update(capitalized[:2])  # Take first 2
        
        return list(products) if products else ["Unknown Product"]


class CrossVideoComparator:
    """Compare products across multiple video analyses."""
    
    def __init__(self, results: List[Dict]):
        self.results = results
        self.product_map = self._map_products()
        self.comparison_type = self._determine_comparison_type()
    
    def _map_products(self) -> Dict:
        """Map each video to its primary product(s)."""
        product_map = {}
        
        for i, result in enumerate(self.results):
            meta = result['metadata']
            products = ProductExtractor.extract_products(
                meta['title'], 
                meta.get('description', '')
            )
            product_map[i] = {
                'products': products,
                'title': meta['title'],
                'author': meta['author'],
                'video_id': meta['video_id']
            }
        
        return product_map
    
    def _determine_comparison_type(self) -> str:
        """Determine if videos review same or different products."""
        all_products = set()
        for info in self.product_map.values():
            all_products.update(info['products'])
        
        # If there's significant overlap, it's same product comparison
        product_counts = defaultdict(int)
        for info in self.product_map.values():
            for product in info['products']:
                product_counts[product] += 1
        
        max_count = max(product_counts.values()) if product_counts else 0
        
        if max_count >= len(self.results) * 0.7:  # 70% of videos mention same product
            return "same_product"
        else:
            return "different_products"
    
    def compare(self) -> Dict:
        """Execute appropriate comparison based on type."""
        if self.comparison_type == "same_product":
            return self._compare_same_product()
        else:
            return self._compare_different_products()
    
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
        fig.show()
    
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
        fig.show()
    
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
                report += f"   Strengths: {', '.join(data['strengths'][:3])}\n"
                if data['weaknesses']:
                    report += f"   Weaknesses: {', '.join(data['weaknesses'][:3])}\n"
            
            report += f"\n💡 RECOMMENDATION:\n"
            report += f"   {comparison_data['recommendation']}\n"
        
        report += "\n" + "="*80 + "\n"
        return report