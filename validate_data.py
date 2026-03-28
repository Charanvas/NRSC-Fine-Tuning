# scripts/validate_finetuning_data.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
from collections import Counter
from src.config import config

def validate_finetuning_data():
    """Validate fine-tuning dataset for duplicates and quality"""
    
    finetuning_path = config.PROCESSED_DATA_DIR / "finetuning_data.json"
    
    if not finetuning_path.exists():
        print(f"File not found: {finetuning_path}")
        return
    
    with open(finetuning_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print("="*60)
    print("Fine-tuning Dataset Validation Report")
    print("="*60)
    
    print(f"\nTotal examples: {len(data)}")
    
    # Check for duplicate instructions
    instructions = [item['instruction'] for item in data]
    instruction_counts = Counter(instructions)
    duplicates = {k: v for k, v in instruction_counts.items() if v > 1}
    
    print(f"\nUnique instructions: {len(instruction_counts)}")
    print(f"Duplicate instructions: {len(duplicates)}")
    
    if duplicates:
        print("\nTop 10 most duplicated instructions:")
        for instruction, count in sorted(duplicates.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  - ({count}x) {instruction[:80]}...")
    
    # Check for duplicate instruction+output pairs
    qa_pairs = [(item['instruction'], item['output']) for item in data]
    qa_hashes = [hash(qa) for qa in qa_pairs]
    qa_counts = Counter(qa_hashes)
    qa_duplicates = sum(1 for count in qa_counts.values() if count > 1)
    
    print(f"\nUnique Q&A pairs: {len(qa_counts)}")
    print(f"Duplicate Q&A pairs: {qa_duplicates}")
    
    # Check content distribution by type
    types = [item.get('metadata', {}).get('type', 'unknown') for item in data]
    type_counts = Counter(types)
    
    print("\nExamples by type:")
    for type_name, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / len(data)) * 100
        print(f"  - {type_name}: {count} ({percentage:.1f}%)")
    
    # Check output lengths
    output_lengths = [len(item['output']) for item in data]
    avg_length = sum(output_lengths) / len(output_lengths)
    min_length = min(output_lengths)
    max_length = max(output_lengths)
    
    print(f"\nOutput length statistics:")
    print(f"  - Average: {avg_length:.0f} characters")
    print(f"  - Min: {min_length} characters")
    print(f"  - Max: {max_length} characters")
    
    # Show sample examples
    print("\n" + "="*60)
    print("Sample Examples:")
    print("="*60)
    
    for i, item in enumerate(data[:3], 1):
        print(f"\nExample {i}:")
        print(f"Type: {item.get('metadata', {}).get('type', 'unknown')}")
        print(f"Instruction: {item['instruction']}")
        print(f"Output (first 200 chars): {item['output'][:200]}...")
        print("-"*60)
    
    # Calculate deduplication recommendations
    unique_qa_ratio = len(qa_counts) / len(data)
    
    print("\n" + "="*60)
    print("Recommendations:")
    print("="*60)
    
    if unique_qa_ratio < 0.9:
        print(f"⚠️  Low uniqueness ratio ({unique_qa_ratio:.2%})")
        print("   Consider reprocessing with stricter deduplication")
    else:
        print(f"✓ Good uniqueness ratio ({unique_qa_ratio:.2%})")
    
    if len(data) < 1000:
        print("⚠️  Small dataset - may need more training examples")
    elif len(data) > 50000:
        print("⚠️  Very large dataset - consider sampling for efficiency")
    else:
        print(f"✓ Good dataset size ({len(data)} examples)")

if __name__ == "__main__":
    validate_finetuning_data()