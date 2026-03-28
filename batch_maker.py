import json
import os
from typing import List

class DataBatchSplitter:
    """Split JSONL data into batches for incremental training."""
    
    def __init__(self, input_file: str, batch_size: int = 250, output_dir: str = "training_batches"):
        self.input_file = input_file
        self.batch_size = batch_size
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def load_data(self) -> List[dict]:
        """Load JSONL data."""
        data = []
        with open(self.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line))
                except:
                    pass
        return data
    
    def split_into_batches(self):
        """Split data into batches."""
        print(f"📂 Loading data from: {self.input_file}")
        data = self.load_data()
        total_samples = len(data)
        
        print(f"✅ Loaded {total_samples} samples")
        
        num_batches = (total_samples + self.batch_size - 1) // self.batch_size
        print(f"📦 Creating {num_batches} batches of {self.batch_size} samples each")
        
        batch_files = []
        
        for i in range(num_batches):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, total_samples)
            batch_data = data[start_idx:end_idx]
            
            # Save batch
            batch_file = os.path.join(self.output_dir, f"batch_{i+1:02d}.jsonl")
            with open(batch_file, 'w', encoding='utf-8') as f:
                for item in batch_data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
            batch_files.append(batch_file)
            print(f"   ✓ Batch {i+1}: {len(batch_data)} samples → {batch_file}")
        
        # Create batch info file
        info_file = os.path.join(self.output_dir, "batch_info.json")
        batch_info = {
            'total_samples': total_samples,
            'batch_size': self.batch_size,
            'num_batches': num_batches,
            'batches': [
                {
                    'batch_num': i+1,
                    'file': os.path.basename(batch_files[i]),
                    'samples': len(data[i*self.batch_size:min((i+1)*self.batch_size, total_samples)])
                }
                for i in range(num_batches)
            ]
        }
        
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(batch_info, f, indent=2)
        
        print(f"\n✅ Created {num_batches} batches")
        print(f"📄 Batch info saved to: {info_file}")
        
        return batch_files

# Run this on your local machine
if __name__ == "__main__":
    INPUT_FILE = "qa_output/nrsc_llama_rag_format.jsonl"  # Your QA file
    BATCH_SIZE = 250
    OUTPUT_DIR = "training_batches"
    
    splitter = DataBatchSplitter(INPUT_FILE, BATCH_SIZE, OUTPUT_DIR)
    batch_files = splitter.split_into_batches()
    
    print("\n" + "="*60)
    print("✅ BATCH SPLITTING COMPLETE!")
    print("="*60)
    print(f"📁 Upload these files to Google Drive:")
    print(f"   {OUTPUT_DIR}/")
    print("="*60)