import torch
import time
import json
from models.model_manager import ModelManager
from config import Config
from utils.logger import logger
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Test questions for NRSC domain
TEST_QUESTIONS = [
    "What is the primary mandate of NRSC?",
    "What satellites does NRSC operate?",
    "How does NRSC support disaster management?",
    "What are the main applications of remote sensing?",
    "Explain NRSC's role in agriculture monitoring.",
    "What is the significance of Cartosat satellites?",
    "How does NRSC contribute to urban planning?",
    "What services does Bhuvan provide?",
]

class ModelEvaluator:
    def __init__(self):
        self.model_manager = ModelManager(Config)
        self.results = {}
    
    def evaluate_model(self, model_key):
        """Evaluate a single model on all test questions."""
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating: {Config.MODELS[model_key]['name']}")
        logger.info(f"{'='*60}\n")
        
        results = {
            'model_name': Config.MODELS[model_key]['name'],
            'responses': [],
            'response_times': [],
            'response_lengths': [],
            'total_time': 0
        }
        
        start_total = time.time()
        
        for i, question in enumerate(TEST_QUESTIONS, 1):
            logger.info(f"Question {i}/{len(TEST_QUESTIONS)}: {question[:50]}...")
            
            start_time = time.time()
            result = self.model_manager.generate_response(model_key, question)
            end_time = time.time()
            
            response_time = end_time - start_time
            
            if result['success']:
                response = result['response']
                results['responses'].append({
                    'question': question,
                    'answer': response,
                    'time': response_time
                })
                results['response_times'].append(response_time)
                results['response_lengths'].append(len(response))
                logger.info(f"✅ Generated in {response_time:.2f}s ({len(response)} chars)\n")
            else:
                logger.error(f"❌ Failed: {result.get('error', 'Unknown error')}\n")
                results['response_times'].append(0)
                results['response_lengths'].append(0)
        
        results['total_time'] = time.time() - start_total
        results['avg_response_time'] = np.mean(results['response_times'])
        results['avg_response_length'] = np.mean(results['response_lengths'])
        
        return results
    
    def evaluate_all_models(self):
        """Evaluate all models."""
        for model_key in Config.MODELS.keys():
            self.results[model_key] = self.evaluate_model(model_key)
        
        return self.results
    
    def save_results(self, filename='evaluation_results.json'):
        """Save evaluation results to JSON."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"\n💾 Results saved to: {filename}")
        return filename
    
    def create_visualizations(self):
        """Create comparison visualizations."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('NRSC Model Comparison - Evaluation Results', fontsize=16, fontweight='bold')
        
        models = list(self.results.keys())
        model_names = [self.results[m]['model_name'] for m in models]
        colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']
        
        # 1. Average Response Time
        ax1 = axes[0, 0]
        avg_times = [self.results[m]['avg_response_time'] for m in models]
        bars1 = ax1.bar(model_names, avg_times, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Time (seconds)', fontweight='bold')
        ax1.set_title('Average Response Time', fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars1, avg_times):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{val:.1f}s', ha='center', va='bottom', fontweight='bold')
        
        # 2. Average Response Length
        ax2 = axes[0, 1]
        avg_lengths = [self.results[m]['avg_response_length'] for m in models]
        bars2 = ax2.bar(model_names, avg_lengths, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('Characters', fontweight='bold')
        ax2.set_title('Average Response Length', fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars2, avg_lengths):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                    f'{int(val)}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Response Time Distribution
        ax3 = axes[1, 0]
        x = np.arange(len(TEST_QUESTIONS))
        width = 0.25
        for i, model_key in enumerate(models):
            times = self.results[model_key]['response_times']
            ax3.bar(x + i*width, times, width, label=model_names[i], 
                   color=colors[i], alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Question Number', fontweight='bold')
        ax3.set_ylabel('Time (seconds)', fontweight='bold')
        ax3.set_title('Response Time per Question', fontweight='bold')
        ax3.set_xticks(x + width)
        ax3.set_xticklabels([f'Q{i+1}' for i in range(len(TEST_QUESTIONS))])
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # 4. Performance Summary
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        summary_text = "Performance Summary\n" + "="*40 + "\n\n"
        for i, model_key in enumerate(models):
            r = self.results[model_key]
            summary_text += f"{r['model_name']}:\n"
            summary_text += f"  • Avg Time: {r['avg_response_time']:.2f}s\n"
            summary_text += f"  • Avg Length: {int(r['avg_response_length'])} chars\n"
            summary_text += f"  • Total Time: {r['total_time']:.1f}s\n\n"
        
        # Find best performers
        fastest = min(models, key=lambda m: self.results[m]['avg_response_time'])
        most_detailed = max(models, key=lambda m: self.results[m]['avg_response_length'])
        
        summary_text += "Recommendations:\n"
        summary_text += f"⚡ Fastest: {self.results[fastest]['model_name']}\n"
        summary_text += f"📝 Most Detailed: {self.results[most_detailed]['model_name']}\n"
        
        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        
        # Save figure
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"model_comparison_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"📊 Visualization saved to: {filename}")
        
        plt.show()
        
        return filename

def main():
    logger.info("🚀 Starting Model Evaluation\n")
    
    evaluator = ModelEvaluator()
    
    # Run evaluation
    results = evaluator.evaluate_all_models()
    
    # Save results
    evaluator.save_results()
    
    # Create visualizations
    evaluator.create_visualizations()
    
    logger.info("\n✅ Evaluation Complete!")

if __name__ == "__main__":
    main()
