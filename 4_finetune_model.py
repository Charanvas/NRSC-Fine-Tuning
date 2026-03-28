# scripts/4_finetune_model.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import config
from src.finetuning.train import ModelFineTuner
from src.finetuning.prepare_dataset import FineTuningDatasetPreparer

def main():
    print("="*50)
    print("Step 4: Fine-tuning Model")
    print("="*50)
    print("\nNote: This requires significant GPU resources")
    print("Consider using cloud platforms like Google Colab, AWS, or HuggingFace")
    
    # Load dataset
    jsonl_path = config.PROCESSED_DATA_DIR / "finetuning_dataset.jsonl"
    
    if not jsonl_path.exists():
        print(f"✗ Dataset not found at {jsonl_path}")
        print("Please run 3_prepare_finetuning.py first")
        return
    
    preparer = FineTuningDatasetPreparer()
    dataset = preparer.create_hf_dataset(jsonl_path)
    
    print(f"\n✓ Loaded dataset with {len(dataset)} examples")
    
    # Initialize trainer
    trainer = ModelFineTuner(
        model_name=config.BASE_MODEL_NAME,
        output_dir=config.FINETUNED_MODEL_PATH,
        lora_r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT
    )
    
    # Load model
    trainer.load_model()
    
    # Train
    print("\nStarting training...")
    trainer.train(
        train_dataset=dataset,
        num_epochs=config.NUM_EPOCHS,
        batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE
    )
    
    print("\n" + "="*50)
    print("Fine-tuning complete!")
    print(f"Model saved to: {config.FINETUNED_MODEL_PATH}")
    print("="*50)

if __name__ == "__main__":
    main()