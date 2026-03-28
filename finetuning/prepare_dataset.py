# src/finetuning/prepare_dataset.py
import json
from pathlib import Path
from typing import List, Dict
from datasets import Dataset
import pandas as pd

class FineTuningDatasetPreparer:
    def __init__(self):
        self.instruction_template = """<|im_start|>system
You are a helpful assistant for NRSC (National Remote Sensing Centre), ISRO. You provide accurate information about remote sensing, satellite data, geospatial services, and NRSC's activities.<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""
    
    def prepare_dataset(self, training_data: List[Dict], output_path: Path):
        """
        Prepare dataset for fine-tuning in JSONL format
        """
        formatted_data = []
        
        for item in training_data:
            formatted_text = self.instruction_template.format(
                instruction=item['instruction'],
                output=item['output']
            )
            
            formatted_data.append({
                "text": formatted_text,
                "instruction": item['instruction'],
                "output": item['output']
            })
        
        # Save as JSONL
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in formatted_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"Saved {len(formatted_data)} training examples to {output_path}")
        
        return formatted_data
    
    def create_hf_dataset(self, jsonl_path: Path):
        """Create HuggingFace dataset from JSONL"""
        data = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
        
        df = pd.DataFrame(data)
        dataset = Dataset.from_pandas(df)
        
        return dataset