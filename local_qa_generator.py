import json
import os
from typing import List, Dict
import time
from tqdm import tqdm
from datetime import datetime
import ollama
import sys
import re
import os
print("Running file:", __file__)
print("Current working directory:", os.getcwd())
print("Input path:", INPUT_JSON_FILE)

class LocalLLMQAGenerator:
    """
    Enhanced Local LLM-powered QA generation using Ollama Llama 3.1:8b.
    - Filters out Hindi text
    - Combines all content: paragraphs, headings, tables, and lists
    - Generates comprehensive QA pairs from ALL content types
    """
    
    def __init__(
        self, 
        json_file_path: str, 
        model: str = "llama3.1:8b",
        output_dir: str = "qa_output",
        resume_from_checkpoint: bool = True
    ):
        """
        Initialize with JSON file and local LLM model.
        
        Args:
            json_file_path: Path to scraped JSON data
            model: Ollama model name
            output_dir: Directory to save outputs
            resume_from_checkpoint: Whether to resume from last checkpoint
        """
        self.print_header()
        
        # Load data
        print(f"📂 Loading data from: {json_file_path}")
        if not os.path.exists(json_file_path):
            raise FileNotFoundError(f"Input file not found: {json_file_path}")
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        total_pages = len(self.data.get('pages', []))
        print(f"✅ Loaded {total_pages} pages from JSON")
        
        self.model = model
        self.qa_pairs = []
        
        # Create output directory
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Session files
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = timestamp
        self.incremental_file = os.path.join(
            self.output_dir, 
            f"qa_pairs_incremental_{timestamp}.jsonl"
        )
        self.checkpoint_file = os.path.join(
            self.output_dir, 
            f"checkpoint_{timestamp}.json"
        )
        self.error_log = os.path.join(self.output_dir, "error_log.jsonl")
        self.skipped_log = os.path.join(self.output_dir, "skipped_pages.jsonl")
        
        # Test Ollama connection
        print(f"\n🤖 Testing Ollama connection with model: {model}")
        self.test_ollama_connection()
        
        # Tracking
        self.processed_pages = 0
        self.skipped_pages = 0
        self.successful_generations = 0
        self.failed_generations = 0
        self.start_time = time.time()
        
        # Resume capability
        self.resume_checkpoint = None
        if resume_from_checkpoint:
            self.resume_checkpoint = self.load_latest_checkpoint()
        
        print(f"\n📁 Output files:")
        print(f"   • Incremental: {self.incremental_file}")
        print(f"   • Checkpoint: {self.checkpoint_file}")
        print(f"   • Error log: {self.error_log}")
        print(f"   • Skipped pages: {self.skipped_log}")
        print("="*70 + "\n")
    
    def print_header(self):
        """Print header banner."""
        print("\n" + "="*70)
        print("🚀 LOCAL LLM QA GENERATOR - NRSC DATA (ENHANCED v2)")
        print("="*70)
        print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("✨ Features: Hindi filtering + Full context (paras, lists, tables)")
        print("="*70)
    
    def test_ollama_connection(self):
        """Test connection to Ollama and model availability."""
        try:
            response = ollama.chat(
                model=self.model,
                messages=[{'role': 'user', 'content': 'Test'}],
                options={'num_predict': 10}
            )
            print(f"✅ Ollama connection successful!")
            print(f"✅ Model loaded: {self.model}")
        except Exception as e:
            print(f"\n❌ ERROR: Cannot connect to Ollama")
            print(f"   Error: {e}")
            print(f"\n💡 Troubleshooting:")
            print(f"   1. Make sure Ollama is running:")
            print(f"      → Run: ollama serve")
            print(f"   2. Make sure model is downloaded:")
            print(f"      → Run: ollama pull {self.model}")
            print(f"   3. Test manually:")
            print(f"      → Run: ollama run {self.model} 'Hello'")
            sys.exit(1)
    
    def load_latest_checkpoint(self):
        """Load the latest checkpoint if exists."""
        checkpoints = [f for f in os.listdir(self.output_dir) if f.startswith('checkpoint_')]
        if not checkpoints:
            return None
        
        latest = max(checkpoints, key=lambda x: os.path.getmtime(os.path.join(self.output_dir, x)))
        checkpoint_path = os.path.join(self.output_dir, latest)
        
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
        
        print(f"📥 Found checkpoint: {latest}")
        print(f"   • Processed pages: {checkpoint.get('processed_pages', 0)}")
        print(f"   • Total QA pairs: {checkpoint.get('total_qa_pairs', 0)}")
        
        response = input("Resume from checkpoint? (y/n): ").strip().lower()
        if response == 'y':
            return checkpoint
        return None
    
    def is_hindi_text(self, text: str) -> bool:
        """Check if text contains primarily Hindi/Devanagari characters."""
        if not text:
            return False
        
        hindi_chars = re.findall(r'[\u0900-\u097F]', text)
        total_chars = len(re.findall(r'\w', text))
        
        if total_chars == 0:
            return False
        
        hindi_ratio = len(hindi_chars) / total_chars
        return hindi_ratio > 0.3
    
    def filter_english_text(self, text: str) -> str:
        """Filter out Hindi text and return only English content."""
        text = re.sub(r'[\u0900-\u097F]+', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def format_table(self, table: Dict) -> str:
        """
        Format table data into readable text for QA generation.
        
        Args:
            table: Table dictionary with headers and rows
            
        Returns:
            Formatted table as text
        """
        if not table:
            return ""
        
        headers = table.get('headers', [])
        rows = table.get('rows', [])
        
        if not headers and not rows:
            return ""
        
        # Filter out Hindi content
        headers = [self.filter_english_text(h) for h in headers if not self.is_hindi_text(str(h))]
        
        formatted_rows = []
        for row in rows:
            filtered_row = [self.filter_english_text(str(cell)) for cell in row if not self.is_hindi_text(str(cell))]
            if filtered_row and len(' '.join(filtered_row).strip()) > 10:
                formatted_rows.append(filtered_row)
        
        if not headers and not formatted_rows:
            return ""
        
        # Format as markdown-style table
        table_text = "TABLE:\n"
        
        if headers:
            table_text += "| " + " | ".join(headers) + " |\n"
            table_text += "|" + "|".join(["---" for _ in headers]) + "|\n"
        
        for row in formatted_rows:
            if headers:
                # Pad row to match header count
                while len(row) < len(headers):
                    row.append("")
                row = row[:len(headers)]
            table_text += "| " + " | ".join(row) + " |\n"
        
        return table_text
    
    def format_lists(self, lists: Dict) -> str:
        """
        Format lists (ordered and unordered) into readable text.
        
        Args:
            lists: Dictionary containing ordered_lists and unordered_lists
            
        Returns:
            Formatted lists as text
        """
        formatted_text = ""
        
        # Unordered lists
        unordered_lists = lists.get('unordered_lists', [])
        for ul_idx, ul in enumerate(unordered_lists):
            items = ul.get('items', [])
            if not items:
                continue
            
            english_items = []
            for item in items:
                if not self.is_hindi_text(item):
                    filtered_item = self.filter_english_text(item)
                    if len(filtered_item.strip()) > 10:
                        english_items.append(filtered_item)
            
            if english_items:
                formatted_text += f"\nLIST {ul_idx + 1}:\n"
                for item in english_items:
                    formatted_text += f"• {item}\n"
        
        # Ordered lists
        ordered_lists = lists.get('ordered_lists', [])
        for ol_idx, ol in enumerate(ordered_lists):
            items = ol.get('items', [])
            if not items:
                continue
            
            english_items = []
            for item in items:
                if not self.is_hindi_text(item):
                    filtered_item = self.filter_english_text(item)
                    if len(filtered_item.strip()) > 10:
                        english_items.append(filtered_item)
            
            if english_items:
                formatted_text += f"\nORDERED LIST {ol_idx + 1}:\n"
                for idx, item in enumerate(english_items, 1):
                    formatted_text += f"{idx}. {item}\n"
        
        return formatted_text
    
    def combine_page_content(self, page: Dict) -> Dict:
        """
        Combine ALL content from a page: paragraphs, headings, tables, and lists.
        Filters out Hindi content.
        
        Args:
            page: Page dictionary from scraped data
            
        Returns:
            Dictionary with combined content and metadata
        """
        url = page.get('url', '')
        title = page.get('title', 'Untitled')
        
        # Filter title
        title_english = self.filter_english_text(title)
        
        # === PARAGRAPHS ===
        paragraphs = page.get('paragraphs', [])
        english_paragraphs = []
        
        for para in paragraphs:
            if not para:
                continue
            
            if self.is_hindi_text(para):
                continue
            
            filtered_para = self.filter_english_text(para)
            
            if len(filtered_para.strip()) > 30:
                english_paragraphs.append(filtered_para)
        
        # === HEADINGS ===
        headings = page.get('headings', {})
        all_headings = []
        for level, heading_list in headings.items():
            for heading in heading_list:
                if not self.is_hindi_text(heading):
                    filtered_heading = self.filter_english_text(heading)
                    if len(filtered_heading.strip()) > 3:
                        all_headings.append(filtered_heading)
        
        # === TABLES ===
        tables = page.get('tables', [])
        formatted_tables = []
        for table in tables:
            formatted_table = self.format_table(table)
            if formatted_table and len(formatted_table.strip()) > 20:
                formatted_tables.append(formatted_table)
        
        # === LISTS ===
        lists = page.get('lists', {})
        formatted_lists = self.format_lists(lists)
        
        # Count list items
        list_item_count = 0
        for ul in lists.get('unordered_lists', []):
            list_item_count += len([item for item in ul.get('items', []) if not self.is_hindi_text(item)])
        for ol in lists.get('ordered_lists', []):
            list_item_count += len([item for item in ol.get('items', []) if not self.is_hindi_text(item)])
        
        # === BUILD COMBINED CONTENT ===
        combined_content_parts = []
        
        # Add title
        if title_english:
            combined_content_parts.append(f"TITLE: {title_english}")
        
        # Add headings
        if all_headings:
            combined_content_parts.append(f"SECTIONS: {' | '.join(all_headings)}")
        
        # Add paragraphs
        if english_paragraphs:
            combined_content_parts.append("CONTENT:\n" + "\n\n".join(english_paragraphs))
        
        # Add tables
        if formatted_tables:
            combined_content_parts.append("TABLES:\n" + "\n\n".join(formatted_tables))
        
        # Add lists
        if formatted_lists and len(formatted_lists.strip()) > 20:
            combined_content_parts.append("LISTS:" + formatted_lists)
        
        combined_text = "\n\n".join(combined_content_parts)
        
        return {
            'url': url,
            'title': title_english,
            'combined_content': combined_text,
            'num_paragraphs': len(english_paragraphs),
            'num_tables': len(formatted_tables),
            'num_list_items': list_item_count,
            'num_headings': len(all_headings),
            'total_length': len(combined_text),
            'has_tables': len(formatted_tables) > 0,
            'has_lists': list_item_count > 0,
        }
    
    def create_prompt(self, combined_content: str, page_info: Dict) -> str:
        """Create an optimized prompt for full page context including tables and lists."""
        # Determine number of questions based on content
        base_questions = max(5, min(15, page_info['num_paragraphs']))
        
        # Add more questions if tables or lists present
        if page_info['has_tables']:
            base_questions += 3
        if page_info['has_lists']:
            base_questions += 2
        
        num_questions = min(base_questions, 20)  # Cap at 20
        
        table_instruction = ""
        if page_info['has_tables']:
            table_instruction = "\n   - Generate questions about data in tables (comparisons, specific values, trends)"
        
        list_instruction = ""
        if page_info['has_lists']:
            list_instruction = "\n   - Generate questions about items in lists (enumeration, specific items, relationships)"
        
        return f"""You are an expert at creating comprehensive training question-answer pairs for AI chatbot fine-tuning about NRSC (National Remote Sensing Centre) and ISRO.

**TASK**: Generate {num_questions} diverse, comprehensive question-answer pairs from the ENTIRE page content below, including ALL content types (paragraphs, tables, and lists).

**PAGE CONTENT**:
{combined_content}

**PAGE METADATA**:
- Title: {page_info['title']}
- Paragraphs: {page_info['num_paragraphs']}
- Tables: {page_info['num_tables']}
- List Items: {page_info['num_list_items']}

**REQUIREMENTS**:
1. Generate EXACTLY {num_questions} questions covering ALL content types:
   - Questions from paragraphs and main content
   - Questions from tables (if present){table_instruction}
   - Questions from lists (if present){list_instruction}

2. Use diverse question types:
   - **Factual**: "What is...?", "Who are...?", "Which..."
   - **Temporal**: "When did...?", "What year...?"
   - **Spatial**: "Where is...?", "Which location...?"
   - **Causal**: "Why did...?", "What caused...?"
   - **Descriptive**: "Describe...", "Explain..."
   - **Comparative**: "Compare...", "What is the difference between...?"
   - **Enumeration**: "List...", "What are all the...?"
   - **Data-specific**: "What is the value of...?", "How many...?"

3. Questions should:
   - Be natural and conversational
   - Test understanding of ALL content (paras + tables + lists)
   - Require synthesis of information
   - Cover different difficulty levels

4. Answers must:
   - Be comprehensive (2-5 sentences minimum)
   - Synthesize information from entire page
   - Include specific data from tables when relevant
   - Reference list items when relevant
   - Be accurate and complete

**OUTPUT FORMAT** (Return ONLY valid JSON array, no other text):
[
  {{
    "question": "What is the primary mandate of NRSC?",
    "answer": "Complete answer synthesizing information from content",
    "question_type": "factual",
    "difficulty": "medium",
    "covers_sections": ["introduction"],
    "source_type": "paragraph"
  }},
  {{
    "question": "According to the table, what are the key statistics?",
    "answer": "Answer with specific data from table",
    "question_type": "data-specific",
    "difficulty": "easy",
    "covers_sections": ["statistics"],
    "source_type": "table"
  }},
  {{
    "question": "What are the main features listed?",
    "answer": "Answer enumerating items from list",
    "question_type": "enumeration",
    "difficulty": "easy",
    "covers_sections": ["features"],
    "source_type": "list"
  }}
]

Generate the JSON array with EXACTLY {num_questions} comprehensive questions covering paragraphs, tables, and lists:"""
    
    def generate_qa_from_page(
        self, 
        page_info: Dict,
        retry_count: int = 3
    ) -> List[Dict]:
        """
        Generate comprehensive QA pairs from entire page content including tables and lists.
        """
        combined_content = page_info['combined_content']
        
        # Skip if content too short
        if len(combined_content.strip()) < 100:
            return []
        
        prompt = self.create_prompt(combined_content, page_info)
        
        for attempt in range(retry_count):
            try:
                # Call Ollama
                response = ollama.chat(
                    model=self.model,
                    messages=[
                        {
                            'role': 'system',
                            'content': 'You are an expert at creating comprehensive training data from all content types (paragraphs, tables, lists). Always return valid JSON arrays only, with no additional text. Generate questions that test understanding of ALL content including tabular data and list items.'
                        },
                        {
                            'role': 'user',
                            'content': prompt
                        }
                    ],
                    options={
                        'temperature': 0.7,
                        'top_p': 0.9,
                        'num_predict': 5000,  # Increased for more content
                    }
                )
                
                result = response['message']['content']
                
                # Clean response
                result_clean = result.strip()
                
                # Remove markdown code blocks
                if result_clean.startswith('```json'):
                    result_clean = result_clean[7:]
                elif result_clean.startswith('```'):
                    result_clean = result_clean[3:]
                if result_clean.endswith('```'):
                    result_clean = result_clean[:-3]
                result_clean = result_clean.strip()
                
                # Try to find JSON array
                if '[' in result_clean and ']' in result_clean:
                    start_idx = result_clean.find('[')
                    end_idx = result_clean.rfind(']') + 1
                    result_clean = result_clean[start_idx:end_idx]
                
                # Parse JSON
                qa_list = json.loads(result_clean)
                
                # Handle dict wrapper
                if isinstance(qa_list, dict):
                    qa_list = qa_list.get('questions', qa_list.get('qa_pairs', qa_list.get('data', [])))
                
                # Validate
                if not isinstance(qa_list, list):
                    raise ValueError("Response is not a list")
                
                # Add metadata
                for qa in qa_list:
                    if 'question' in qa and 'answer' in qa:
                        qa['source_url'] = page_info.get('url', '')
                        qa['source_title'] = page_info.get('title', '')
                        qa['model_used'] = self.model
                        qa['content_type'] = 'full_page_context'
                        qa['num_source_paragraphs'] = page_info['num_paragraphs']
                        qa['num_source_tables'] = page_info['num_tables']
                        qa['num_source_list_items'] = page_info['num_list_items']
                        qa['has_table_data'] = page_info['has_tables']
                        qa['has_list_data'] = page_info['has_lists']
                
                # Filter valid QA pairs
                qa_list = [qa for qa in qa_list if 'question' in qa and 'answer' in qa and len(qa['answer']) > 50]
                
                if len(qa_list) > 0:
                    self.save_qa_immediately(qa_list, page_info)
                    self.successful_generations += 1
                    return qa_list
                else:
                    raise ValueError("No valid QA pairs found")
                
            except json.JSONDecodeError as e:
                print(f"      ⚠️  JSON error (attempt {attempt+1}/{retry_count})")
                if attempt == retry_count - 1:
                    self.log_error(combined_content[:500], page_info, f"JSON Error: {e}", result if 'result' in locals() else "")
                    self.failed_generations += 1
                time.sleep(2)
                
            except Exception as e:
                print(f"      ⚠️  Error (attempt {attempt+1}/{retry_count}): {str(e)[:100]}")
                if attempt == retry_count - 1:
                    self.log_error(combined_content[:500], page_info, str(e), "")
                    self.failed_generations += 1
                time.sleep(2)
        
        return []
    
    def save_qa_immediately(self, qa_list: List[Dict], page_info: Dict):
        """Save QA pairs immediately to incremental file."""
        if not qa_list:
            return
        
        with open(self.incremental_file, 'a', encoding='utf-8') as f:
            for qa in qa_list:
                qa['generated_at'] = datetime.now().isoformat()
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        self.save_checkpoint(page_info)
    
    def save_checkpoint(self, page_info: Dict):
        """Save progress checkpoint."""
        checkpoint_data = {
            'session_id': self.session_id,
            'processed_pages': self.processed_pages,
            'skipped_pages': self.skipped_pages,
            'successful_generations': self.successful_generations,
            'failed_generations': self.failed_generations,
            'total_qa_pairs': len(self.load_incremental_file()),
            'last_processed': {
                'title': page_info.get('title', ''),
                'url': page_info.get('url', '')
            },
            'timestamp': datetime.now().isoformat(),
            'elapsed_time': time.time() - self.start_time
        }
        
        with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
    
    def log_error(self, text: str, page_info: Dict, error: str, raw_response: str):
        """Log errors to error file."""
        error_entry = {
            'text_preview': text[:300],
            'page_info': {
                'title': page_info.get('title', ''),
                'url': page_info.get('url', ''),
            },
            'error': error,
            'raw_response': raw_response[:500] if raw_response else "",
            'timestamp': datetime.now().isoformat()
        }
        
        with open(self.error_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(error_entry, ensure_ascii=False) + '\n')
    
    def log_skipped_page(self, page_info: Dict, reason: str):
        """Log skipped pages."""
        skip_entry = {
            'title': page_info.get('title', ''),
            'url': page_info.get('url', ''),
            'reason': reason,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(self.skipped_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(skip_entry, ensure_ascii=False) + '\n')
    
    def generate_all_qa_pairs(self) -> List[Dict]:
        """Main generation loop - processes entire pages with full context."""
        print("🎬 Starting QA Generation Process...")
        print("   Strategy: Full page context (paragraphs + tables + lists)")
        print("   Language: English only (Hindi filtered)")
        print("="*70)
        
        pages = self.data.get('pages', [])
        total_pages = len(pages)
        
        # Determine start point
        start_page = 0
        if self.resume_checkpoint:
            start_page = self.resume_checkpoint.get('processed_pages', 0)
            print(f"▶️  Resuming from page {start_page + 1}/{total_pages}\n")
        
        # Process pages
        for page_idx in range(start_page, total_pages):
            page = pages[page_idx]
            
            # Combine page content
            page_info = self.combine_page_content(page)
            
            content_types = []
            if page_info['num_paragraphs'] > 0:
                content_types.append(f"{page_info['num_paragraphs']} paras")
            if page_info['num_tables'] > 0:
                content_types.append(f"{page_info['num_tables']} tables")
            if page_info['num_list_items'] > 0:
                content_types.append(f"{page_info['num_list_items']} list items")
            
            print(f"\n📄 Page {page_idx + 1}/{total_pages}: {page_info['title'][:60]}")
            print(f"   📊 Content: {', '.join(content_types)}, {page_info['total_length']} chars")
            
            # Skip if insufficient content
            if page_info['total_length'] < 100:
                print(f"   ⏭️  Skipped: Insufficient English content")
                self.log_skipped_page(page_info, "Insufficient English content")
                self.skipped_pages += 1
                self.processed_pages += 1
                continue
            
            # Generate QA pairs
            print(f"   🔄 Generating QA pairs from all content types...", end=" ")
            qa_list = self.generate_qa_from_page(page_info)
            
            if len(qa_list) > 0:
                print(f"✓ {len(qa_list)} QA pairs")
                self.qa_pairs.extend(qa_list)
                
                # Show sample
                if qa_list:
                    sample_q = qa_list[0]['question'][:80]
                    source_type = qa_list[0].get('source_type', 'unknown')
                    print(f"   💬 Sample ({source_type}): {sample_q}...")
            else:
                print(f"✗ Failed")
            
            self.processed_pages += 1
            
            # Print summary
            print(f"   ✅ Progress: {self.processed_pages}/{total_pages} pages")
            print(f"   📊 Total QA pairs: {len(self.qa_pairs)}")
            print(f"   ⏱️  Elapsed: {self.format_time(time.time() - self.start_time)}")
            if (self.successful_generations + self.failed_generations) > 0:
                success_rate = self.successful_generations/(self.successful_generations + self.failed_generations)*100
                print(f"   🎯 Success: {self.successful_generations}/{self.successful_generations + self.failed_generations} ({success_rate:.1f}%)")
            
            time.sleep(0.5)
        
        return self.qa_pairs
    
    def format_time(self, seconds: float) -> str:
        """Format seconds to readable time."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours}h {minutes}m {secs}s"
    
    def load_incremental_file(self) -> List[Dict]:
        """Load all QA pairs from incremental file."""
        qa_pairs = []
        if os.path.exists(self.incremental_file):
            with open(self.incremental_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        qa_pairs.append(json.loads(line))
                    except:
                        pass
        return qa_pairs
    
    def export_to_json(self, output_file: str):
        """Export all QA pairs to consolidated JSON."""
        all_qa_pairs = self.load_incremental_file()
        
        # Count by source type
        source_counts = {}
        for qa in all_qa_pairs:
            source_type = qa.get('source_type', 'unknown')
            source_counts[source_type] = source_counts.get(source_type, 0) + 1
        
        output_data = {
            'metadata': {
                'total_qa_pairs': len(all_qa_pairs),
                'model': self.model,
                'generated_at': datetime.now().isoformat(),
                'session_id': self.session_id,
                'processed_pages': self.processed_pages,
                'skipped_pages': self.skipped_pages,
                'successful_generations': self.successful_generations,
                'failed_generations': self.failed_generations,
                'strategy': 'full_page_context_with_tables_and_lists',
                'language': 'English only (Hindi filtered)',
                'source_type_distribution': source_counts,
            },
            'qa_pairs': all_qa_pairs
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Exported {len(all_qa_pairs)} QA pairs to: {output_file}")
    
    def export_for_finetuning(self, output_file: str, format_type: str = "openai"):
        """Export in fine-tuning format."""
        all_qa_pairs = self.load_incremental_file()
        formatted_data = []
        
        for qa in all_qa_pairs:
            if format_type == "openai":
                formatted_data.append({
                    'messages': [
                        {
                            'role': 'system',
                            'content': 'You are a knowledgeable assistant about NRSC (National Remote Sensing Centre) and ISRO. Provide accurate, detailed information.'
                        },
                        {
                            'role': 'user',
                            'content': qa['question']
                        },
                        {
                            'role': 'assistant',
                            'content': qa['answer']
                        }
                    ]
                })
            
            elif format_type == "huggingface":
                formatted_data.append({
                    'instruction': qa['question'],
                    'input': '',
                    'output': qa['answer'],
                    'metadata': {
                        'question_type': qa.get('question_type', ''),
                        'difficulty': qa.get('difficulty', ''),
                        'source_url': qa.get('source_url', ''),
                        'source_type': qa.get('source_type', ''),
                    }
                })
            
            elif format_type == "llama":
                formatted_data.append({
                    'text': f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{qa['question']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n{qa['answer']}<|eot_id|>"
                })
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in formatted_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"✅ Exported {len(formatted_data)} pairs in {format_type} format to: {output_file}")
    
    def print_final_statistics(self):
        """Print final statistics."""
        all_qa_pairs = self.load_incremental_file()
        
        stats = {
            'total_qa_pairs': len(all_qa_pairs),
            'question_types': {},
            'difficulty_levels': {},
            'source_types': {},
            'avg_answer_length': 0,
            'avg_question_length': 0
        }
        
        answer_lengths = []
        question_lengths = []
        
        for qa in all_qa_pairs:
            q_type = qa.get('question_type', 'unknown')
            difficulty = qa.get('difficulty', 'unknown')
            source_type = qa.get('source_type', 'unknown')
            
            stats['question_types'][q_type] = stats['question_types'].get(q_type, 0) + 1
            stats['difficulty_levels'][difficulty] = stats['difficulty_levels'].get(difficulty, 0) + 1
            stats['source_types'][source_type] = stats['source_types'].get(source_type, 0) + 1
            
            answer_lengths.append(len(qa['answer']))
            question_lengths.append(len(qa['question']))
        
        if answer_lengths:
            stats['avg_answer_length'] = sum(answer_lengths) / len(answer_lengths)
        if question_lengths:
            stats['avg_question_length'] = sum(question_lengths) / len(question_lengths)
        
        print("\n" + "="*70)
        print("📊 FINAL STATISTICS")
        print("="*70)
        print(f"Model: {self.model}")
        print(f"Strategy: Full Page Context (paragraphs + tables + lists)")
        print(f"Language: English only (Hindi filtered)")
        print(f"\nPages Processed: {self.processed_pages}")
        print(f"Pages Skipped: {self.skipped_pages}")
        print(f"Total QA Pairs Generated: {stats['total_qa_pairs']}")
        print(f"Successful: {self.successful_generations}")
        print(f"Failed: {self.failed_generations}")
        print(f"Total Time: {self.format_time(time.time() - self.start_time)}")
        print(f"\nAverage Question Length: {stats['avg_question_length']:.1f} chars")
        print(f"Average Answer Length: {stats['avg_answer_length']:.1f} chars")
        
        print(f"\nQuestion Types:")
        for q_type, count in sorted(stats['question_types'].items(), key=lambda x: x[1], reverse=True):
            percentage = (count / stats['total_qa_pairs'] * 100) if stats['total_qa_pairs'] > 0 else 0
            print(f"  • {q_type}: {count} ({percentage:.1f}%)")
        
        print(f"\nDifficulty Levels:")
        for difficulty, count in sorted(stats['difficulty_levels'].items(), key=lambda x: x[1], reverse=True):
            percentage = (count / stats['total_qa_pairs'] * 100) if stats['total_qa_pairs'] > 0 else 0
            print(f"  • {difficulty}: {count} ({percentage:.1f}%)")
        
        print(f"\nSource Types:")
        for source, count in sorted(stats['source_types'].items(), key=lambda x: x[1], reverse=True):
            percentage = (count / stats['total_qa_pairs'] * 100) if stats['total_qa_pairs'] > 0 else 0
            print(f"  • {source}: {count} ({percentage:.1f}%)")
        
        print("="*70)


def main():
    """Main execution function."""
    
    INPUT_JSON_FILE = '/Users/apple/Desktop/NRSC Working/QA generator/qa_output/qa_pairs_incremental_20260226_110131.jsonl'
    OUTPUT_DIR = 'qa_output'
    MODEL = 'llama3.1:8b'
    
    print("Starting Enhanced Local LLM QA Generation...")
    print("✨ Features:")
    print("   • Hindi text filtering")
    print("   • Full page context")
    print("   • Paragraphs + Tables + Lists coverage")
    
    try:
        generator = LocalLLMQAGenerator(
            json_file_path=INPUT_JSON_FILE,
            model=MODEL,
            output_dir=OUTPUT_DIR,
            resume_from_checkpoint=True
        )
        
        qa_pairs = generator.generate_all_qa_pairs()
        
        generator.print_final_statistics()
        
        print("\n📦 Exporting to multiple formats...")
        generator.export_to_json(os.path.join(OUTPUT_DIR, 'qa_pairs_final.json'))
        generator.export_for_finetuning(os.path.join(OUTPUT_DIR, 'qa_pairs_openai.jsonl'), format_type="openai")
        generator.export_for_finetuning(os.path.join(OUTPUT_DIR, 'qa_pairs_huggingface.jsonl'), format_type="huggingface")
        generator.export_for_finetuning(os.path.join(OUTPUT_DIR, 'qa_pairs_llama.jsonl'), format_type="llama")
        
        print("\n" + "="*70)
        print("🎉 QA GENERATION COMPLETE!")
        print("="*70)
        print(f"✅ Generated {len(qa_pairs)} QA pairs")
        print(f"✅ Coverage: Paragraphs + Tables + Lists")
        print(f"✅ Language: English only")
        print(f"📁 Output: {OUTPUT_DIR}")
        print("="*70 + "\n")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted - Progress saved!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()