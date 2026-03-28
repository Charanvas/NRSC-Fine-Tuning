# scripts/3_prepare_finetuning.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import config
from src.finetuning.prepare_dataset import FineTuningDatasetPreparer
import json

def main():
    print("="*50)
    print("Step 3: Preparing Fine-tuning Dataset")
    print("="*50)
    
    # Load processed fine-tuning data
    finetuning_data_path = config.PROCESSED_DATA_DIR / "finetuning_data.json"
    
    if not finetuning_data_path.exists():
        print(f"✗ Fine-tuning data not found at {finetuning_data_path}")
        print("Please run 1_process_data.py first")
        return
    
    with open(finetuning_data_path, 'r', encoding='utf-8') as f:
        finetuning_data = json.load(f)
    
    # Prepare dataset
    preparer = FineTuningDatasetPreparer()
    
    output_path = config.PROCESSED_DATA_DIR / "finetuning_dataset.jsonl"
    formatted_data = preparer.prepare_dataset(finetuning_data, output_path)
    
    print(f"\n✓ Prepared {len(formatted_data)} examples")
    print(f"✓ Saved to {output_path}")
    
    # Show sample
    print("\n" + "-"*50)
    print("Sample formatted example:")
    print("-"*50)
    print(formatted_data[0]['text'][:500] + "...")
    
    print("\n" + "="*50)
    print("Fine-tuning dataset prepared!")
    print("="*50)
    print("\nNext steps:")
    print("1. Upload finetuning_dataset.jsonl to your fine-tuning platform")
    print("2. Fine-tune Qwen2.5-3B model")
    print("3. Download the fine-tuned model")
    print(f"4. Place it in: {config.FINETUNED_MODEL_PATH}")

if __name__ == "__main__":
    main()