import json
import os
from typing import List, Dict
import re

class QAToLlamaRAGConverter:
    """
    Convert QA pairs to Llama 3.1 RAG format with context injection.
    """
    
    def __init__(self, input_file: str, output_file: str = None):
        """
        Initialize converter.
        
        Args:
            input_file: Path to QA pairs JSON/JSONL file
            output_file: Output path (optional)
        """
        self.input_file = input_file
        
        if output_file:
            self.output_file = output_file
        else:
            base_name = os.path.splitext(input_file)[0]
            self.output_file = f"{base_name}_llama_rag_format.jsonl"
        
        self.qa_pairs = []
        self.converted_data = []
    
    def load_qa_pairs(self):
        """Load QA pairs from JSON or JSONL file."""
        print(f"📂 Loading QA pairs from: {self.input_file}")
        
        if self.input_file.endswith('.jsonl'):
            with open(self.input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        self.qa_pairs.append(json.loads(line))
                    except:
                        pass
        else:
            with open(self.input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    self.qa_pairs = data
                elif isinstance(data, dict):
                    self.qa_pairs = data.get('qa_pairs', data.get('data', []))
        
        print(f"✅ Loaded {len(self.qa_pairs)} QA pairs")
    
    def extract_context_from_answer(self, answer: str, question: str = "") -> str:
        """
        Extract or create context chunk that would be retrieved by RAG.
        
        Args:
            answer: The answer text (serves as retrieved context)
            question: Question for reference
            
        Returns:
            Context chunk formatted for RAG
        """
        # The answer itself is the "retrieved context"
        # In a real RAG system, this would come from vector DB
        # Here we simulate it by using the answer as context
        
        context = answer.strip()
        
        # Add source attribution if available
        # Format context to look like a retrieved chunk
        formatted_context = f"Retrieved Context:\n{context}"
        
        return formatted_context
    
    def format_answer_with_structure(self, answer: str, question: str = "") -> str:
        """
        Format answer with markdown structure for better readability.
        
        Args:
            answer: Raw answer text
            question: Question text for context
            
        Returns:
            Formatted answer
        """
        answer = answer.strip()
        
        # Check if already has markdown
        if '###' in answer or '\n-' in answer or '\n•' in answer:
            return answer
        
        # Detect if answer has multiple sentences/points
        sentences = re.split(r'[.!?]\s+', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) >= 3:
            return self._auto_structure_answer(answer, question, sentences)
        
        return answer
    
    def _auto_structure_answer(self, answer: str, question: str, sentences: List[str]) -> str:
        """Auto-structure answer with headings and bullets."""
        # Extract main topic from question
        main_topic = self._extract_main_topic(question)
        
        formatted = ""
        
        # Add main heading if identified
        if main_topic:
            formatted += f"### {main_topic}\n"
        
        # Add introduction (first sentence)
        if sentences:
            formatted += sentences[0] + ".\n\n"
        
        # Add remaining as bullet points if enough content
        if len(sentences) > 2:
            for item in sentences[1:]:
                item = item.strip().rstrip('.')
                if item:
                    formatted += f"- {item}\n"
        else:
            # Not enough for bullets, add as paragraph
            formatted += " ".join(sentences[1:])
        
        return formatted.strip()
    
    def _extract_main_topic(self, question: str) -> str:
        """Extract main topic from question."""
        patterns = {
            r'what is (?:the )?(.+?)\?': lambda m: m.group(1).title(),
            r'what are (?:the )?(.+?)\?': lambda m: m.group(1).title(),
            r'describe (?:the )?(.+?)[\?\.]': lambda m: m.group(1).title(),
            r'explain (?:the )?(.+?)[\?\.]': lambda m: m.group(1).title(),
        }
        
        question_lower = question.lower()
        
        for pattern, extractor in patterns.items():
            match = re.search(pattern, question_lower)
            if match:
                topic = extractor(match)
                topic = re.sub(r'\s+of\s+.*$', '', topic)
                topic = topic.strip()
                if 5 < len(topic) < 50:
                    return topic
        
        return ""
    
    def convert_to_llama_rag_format(self):
        """Convert QA pairs to Llama 3.1 RAG format."""
        print(f"\n🔄 Converting {len(self.qa_pairs)} QA pairs to Llama RAG format...")
        
        for idx, qa in enumerate(self.qa_pairs):
            question = qa.get('question', '').strip()
            answer = qa.get('answer', '').strip()
            
            if not question or not answer:
                continue
            
            # Extract context (in real RAG, this comes from vector DB)
            rag_context = self.extract_context_from_answer(answer, question)
            
            # Format the final answer
            formatted_answer = self.format_answer_with_structure(answer, question)
            
            # Create Llama RAG format text
            llama_rag_text = self._create_llama_rag_text(question, rag_context, formatted_answer)
            
            # Store as training example
            training_example = {
                "text": llama_rag_text
            }
            
            # Optional: Also store structured version
            structured_version = {
                "text": llama_rag_text,
                "metadata": {
                    "question": question,
                    "source_url": qa.get('source_url', ''),
                    "source_title": qa.get('source_title', ''),
                    "question_type": qa.get('question_type', ''),
                    "difficulty": qa.get('difficulty', '')
                }
            }
            
            self.converted_data.append(structured_version)
            
            if (idx + 1) % 100 == 0:
                print(f"   Processed {idx + 1}/{len(self.qa_pairs)} pairs...")
        
        print(f"✅ Converted {len(self.converted_data)} QA pairs")
    
    def _create_llama_rag_text(self, question: str, context: str, answer: str) -> str:
        """
        Create the Llama 3.1 RAG format text.
        
        Args:
            question: User question
            context: Retrieved context from RAG
            answer: Final structured answer
            
        Returns:
            Formatted Llama RAG text
        """
        llama_text = f"""<|begin_of_text|>
<|start_header_id|>system<|end_header_id|>
You are the official NRSC assistant. Answer only using provided context. If the answer is not found, clearly state that.
<|eot_id|>

<|start_header_id|>user<|end_header_id|>
{question}
<|eot_id|>

<|start_header_id|>assistant to=RAG_CONTEXT<|end_header_id|>
{context}
<|eot_id|>

<|start_header_id|>assistant<|end_header_id|>
{answer}
<|eot_id|>"""
        
        return llama_text
    
    def save_to_jsonl(self):
        """Save converted data to JSONL file."""
        print(f"\n💾 Saving to: {self.output_file}")
        
        with open(self.output_file, 'w', encoding='utf-8') as f:
            for entry in self.converted_data:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        print(f"✅ Saved {len(self.converted_data)} entries")
    
    def save_plain_text_version(self):
        """Save a plain text version for easy inspection."""
        text_output = self.output_file.replace('.jsonl', '_readable.txt')
        
        print(f"\n📄 Saving readable version to: {text_output}")
        
        with open(text_output, 'w', encoding='utf-8') as f:
            for idx, entry in enumerate(self.converted_data[:10]):  # First 10 samples
                f.write(f"{'='*80}\n")
                f.write(f"EXAMPLE {idx + 1}\n")
                f.write(f"{'='*80}\n\n")
                f.write(entry['text'])
                f.write(f"\n\n{'='*80}\n\n")
        
        print(f"✅ Saved first 10 examples in readable format")
    
    def save_sample_preview(self, num_samples: int = 5):
        """Save sample entries to preview file."""
        preview_file = self.output_file.replace('.jsonl', '_preview.json')
        
        sample_data = self.converted_data[:num_samples]
        
        with open(preview_file, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, indent=2, ensure_ascii=False)
        
        print(f"📋 Saved {num_samples} samples to: {preview_file}")
    
    def print_sample(self, num_samples: int = 2):
        """Print sample converted entries."""
        print(f"\n{'='*80}")
        print(f"📋 SAMPLE LLAMA RAG FORMAT ENTRIES")
        print(f"{'='*80}\n")
        
        for idx, entry in enumerate(self.converted_data[:num_samples]):
            print(f"[EXAMPLE {idx + 1}]")
            print("-" * 80)
            print(entry['text'])
            print("-" * 80)
            print()
    
    def get_statistics(self) -> Dict:
        """Get conversion statistics."""
        stats = {
            'total_entries': len(self.converted_data),
            'avg_text_length': 0,
            'avg_context_length': 0,
            'avg_answer_length': 0,
        }
        
        text_lengths = []
        
        for entry in self.converted_data:
            text = entry['text']
            text_lengths.append(len(text))
        
        if text_lengths:
            stats['avg_text_length'] = sum(text_lengths) / len(text_lengths)
        
        return stats
    
    def print_statistics(self):
        """Print conversion statistics."""
        stats = self.get_statistics()
        
        print(f"\n{'='*80}")
        print("📊 CONVERSION STATISTICS")
        print(f"{'='*80}")
        print(f"Total Training Examples: {stats['total_entries']}")
        print(f"Average Example Length: {stats['avg_text_length']:.1f} characters")
        print(f"Format: Llama 3.1 RAG with context injection")
        print(f"{'='*80}\n")
    
    def run(self):
        """Run complete conversion process."""
        self.load_qa_pairs()
        self.convert_to_llama_rag_format()
        self.save_to_jsonl()
        self.save_plain_text_version()
        self.save_sample_preview()
        self.print_statistics()
        self.print_sample(num_samples=2)
        
        print(f"\n{'='*80}")
        print("✅ CONVERSION COMPLETE!")
        print(f"{'='*80}")
        print(f"📁 Main output: {self.output_file}")
        print(f"📄 Readable version: {self.output_file.replace('.jsonl', '_readable.txt')}")
        print(f"📋 Preview: {self.output_file.replace('.jsonl', '_preview.json')}")
        print(f"🎯 Ready for Llama 3.1 fine-tuning with RAG!")
        print(f"{'='*80}\n")


def main():
    """Main execution function."""
    
    # ============================================
    # CONFIGURATION
    # ============================================
    
    # Input: Your QA pairs file
    INPUT_FILE = '/Users/apple/Desktop/NRSC Working/QA generator/qa_output/qa_pairs_incremental_20260226_110131.jsonl'
    
    # Output: Llama RAG format
    OUTPUT_FILE = '/Users/apple/Desktop/NRSC Working/QA generator/qa_output/nrsc_llama_rag_format.jsonl'
    
    # ============================================
    
    print("="*80)
    print("🦙 QA PAIRS TO LLAMA 3.1 RAG FORMAT CONVERTER")
    print("="*80)
    print(f"Input:  {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print("="*80 + "\n")
    
    try:
        converter = QAToLlamaRAGConverter(
            input_file=INPUT_FILE,
            output_file=OUTPUT_FILE
        )
        
        converter.run()
        
    except FileNotFoundError as e:
        print(f"❌ Error: Input file not found")
        print(f"   {e}")
        print(f"\n💡 Update INPUT_FILE path in the script")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()