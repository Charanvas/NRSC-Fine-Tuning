import os
import json
from pathlib import Path

def check_adapter_structure(adapter_path):
    """Check if adapter has correct structure."""
    print(f"\n🔍 Checking adapter at: {adapter_path}\n")
    print("=" * 60)
    
    if not os.path.exists(adapter_path):
        print(f"❌ Adapter path does not exist!")
        return False
    
    # List all files
    print("\n📁 Files in adapter directory:")
    for item in os.listdir(adapter_path):
        item_path = os.path.join(adapter_path, item)
        size = os.path.getsize(item_path) / (1024 * 1024)  # MB
        print(f"  ✓ {item} ({size:.2f} MB)")
    
    # Check required files
    print("\n📋 Checking required files:")
    required_files = {
        'adapter_config.json': 'Adapter configuration',
        'adapter_model.safetensors': 'Adapter weights (safetensors)',
        'adapter_model.bin': 'Adapter weights (pytorch)'
    }
    
    for file, description in required_files.items():
        file_path = os.path.join(adapter_path, file)
        if os.path.exists(file_path):
            print(f"  ✅ {file} - {description}")
        else:
            if file == 'adapter_model.bin':
                print(f"  ⚠️  {file} - {description} (optional if .safetensors exists)")
            else:
                print(f"  ❌ {file} - {description} (MISSING)")
    
    # Read and display config
    config_path = os.path.join(adapter_path, 'adapter_config.json')
    if os.path.exists(config_path):
        print("\n⚙️  Adapter Configuration:")
        with open(config_path, 'r') as f:
            config = json.load(f)
            for key, value in config.items():
                print(f"  • {key}: {value}")
    
    print("\n" + "=" * 60)
    
    # Determine if valid
    has_config = os.path.exists(os.path.join(adapter_path, 'adapter_config.json'))
    has_weights = (
        os.path.exists(os.path.join(adapter_path, 'adapter_model.safetensors')) or
        os.path.exists(os.path.join(adapter_path, 'adapter_model.bin'))
    )
    
    if has_config and has_weights:
        print("\n✅ Adapter structure looks VALID!")
        return True
    else:
        print("\n❌ Adapter structure is INVALID!")
        if not has_config:
            print("  Missing: adapter_config.json")
        if not has_weights:
            print("  Missing: adapter weights file")
        return False

if __name__ == "__main__":
    print("🔧 NRSC Adapter Structure Checker\n")
    
    # Check all three adapters
    adapters = [
        "./adapters/llama3.2-3b-nrsc",
        "./adapters/llama3.2-1b-nrsc",
        "./adapters/qwen2.5-3b-nrsc"
    ]
    
    for adapter_path in adapters:
        check_adapter_structure(adapter_path)
        print("\n")