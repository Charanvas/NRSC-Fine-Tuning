import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Application configuration."""
    
    # Flask settings
    SECRET_KEY = os.getenv('SECRET_KEY', 'nrsc-playground-secret-key-2024')
    DEBUG = os.getenv('FLASK_DEBUG', 'True') == 'True'
    
    # Model settings
    MODELS = {
        'llama3.2-3b': {
            'name': 'Llama 3.2 3B',
            'base_model': 'llama3.2:3b',
            'adapter_path': './adapters/llama3.2-3b-nrsc',
            'color': '#FF6B6B',
            'icon': '🦙'
        },
        'llama3.2-1b': {
            'name': 'Llama 3.2 1B',
            'base_model': 'llama3.2:1b',
            'adapter_path': './adapters/llama3.2-1b-nrsc',
            'color': '#4ECDC4',
            'icon': '🦙'
        },
        'qwen2.5-3b': {
            'name': 'Qwen 2.5 3B',
            'base_model': 'qwen2.5:3b',
            'adapter_path': './adapters/qwen2.5-3b-nrsc',
            'color': '#95E1D3',
            'icon': '🤖'
        }
    }
    
    # Generation settings
    MAX_NEW_TOKENS = int(os.getenv('MAX_NEW_TOKENS', 1024))
    TEMPERATURE = float(os.getenv('TEMPERATURE', 0.7))
    TOP_P = float(os.getenv('TOP_P', 0.9))
    
    # Cache settings
    MODEL_CACHE_DIR = os.getenv('MODEL_CACHE_DIR', './model_cache')