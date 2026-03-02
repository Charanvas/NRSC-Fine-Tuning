# NRSC Model Playground

A Flask-based web application for interacting with fine-tuned Large Language Models (LLMs) specialized in National Remote Sensing Centre (NRSC) domain knowledge.

## Overview

This application provides a chat interface to query multiple LLM models that have been fine-tuned with NRSC-specific knowledge using LoRA (Low-Rank Adaptation) adapters. It supports running models on Apple Silicon (MPS) or CPU.

## Features

- **Multiple Model Support**: Interact with Llama 3.2 (1B/3B) and Qwen 2.5 (3B) models
- **LoRA Adapter Integration**: Fine-tuned models with NRSC domain expertise
- **REST API**: Clean API endpoints for chat, model info, and health checks
- **Web Interface**: User-friendly chat interface with model selection
- **Device Optimization**: Automatic detection and use of MPS (Apple Silicon) or CPU
- **Model Evaluation**: Built-in tools for comparing model performance

## Architecture

```
git/
├── app.py                 # Flask application entry point
├── config.py             # Configuration settings
├── requirements.txt      # Python dependencies
├── models/
│   ├── model_manager.py  # Model loading and inference logic
│   └── adapter_loader.py # LoRA adapter loading
├── utils/
│   └── logger.py         # Logging utilities
├── templates/
│   └── index.html        # Web interface
├── static/
│   ├── css/
│   ├── js/
│   └── images/
└── adapters/             # LoRA adapter weights (not in repo)
```

## Prerequisites

- Python 3.8+
- PyTorch 2.1.0+
- 8GB+ RAM (16GB+ recommended for 3B models)
- Apple Silicon Mac (for MPS acceleration) or CPU

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd git
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables** (optional)
```bash
cp .env.example .env
# Edit .env with your settings
```

5. **Place LoRA adapters**
```
./adapters/
├── llama3.2-3b-nrsc/
├── llama3.2-1b-nrsc/
└── qwen2.5-3b-nrsc/
```

## Configuration

Edit `config.py` or set environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `SECRET_KEY` | auto-generated | Flask secret key |
| `FLASK_DEBUG` | True | Debug mode |
| `MAX_NEW_TOKENS` | 1024 | Maximum response length |
| `TEMPERATURE` | 0.7 | Sampling temperature |
| `TOP_P` | 0.9 | Nucleus sampling parameter |
| `MODEL_CACHE_DIR` | ./model_cache | Model cache directory |

## Usage

### Starting the Server

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Web Interface

Navigate to `http://localhost:5000` in your browser to access the chat interface.

### API Endpoints

#### POST /api/chat
Send a question to a model.

**Request:**
```json
{
  "question": "What is NRSC?",
  "model": "llama3.2-3b"
}
```

**Response:**
```json
{
  "success": true,
  "response": "NRSC (National Remote Sensing Centre)...",
  "model": "Llama 3.2 3B",
  "has_adapter": true,
  "device": "mps"
}
```

#### GET /api/models
Get available models.

**Response:**
```json
{
  "success": true,
  "models": {
    "llama3.2-3b": {
      "name": "Llama 3.2 3B",
      "color": "#FF6B6B",
      "icon": "🦙"
    }
  }
}
```

#### GET /api/health
Health check endpoint.

**Response:**
```json
{
  "success": true,
  "status": "healthy",
  "device": "mps"
}
```

## Available Models

| Model | Parameters | Base Model | Adapter Path |
|-------|-----------|------------|--------------|
| Llama 3.2 3B | 3B | llama3.2:3b | ./adapters/llama3.2-3b-nrsc |
| Llama 3.2 1B | 1B | llama3.2:1b | ./adapters/llama3.2-1b-nrsc |
| Qwen 2.5 3B | 3B | qwen2.5:3b | ./adapters/qwen2.5-3b-nrsc |

## Model Evaluation

Run model comparison:

```bash
python evaluate_models.py
```

This generates:
- JSON results with metrics
- Comparison visualization chart

## Development

### Project Structure

- **app.py**: Flask routes and application setup
- **config.py**: Centralized configuration
- **models/model_manager.py**: Model inference and prompt formatting
- **models/adapter_loader.py**: LoRA adapter loading logic
- **utils/logger.py**: Logging configuration
- **templates/**: HTML templates
- **static/**: CSS, JavaScript, and images

### Adding a New Model

1. Add model configuration to `config.py`:
```python
'new-model': {
    'name': 'New Model',
    'base_model': 'model:tag',
    'adapter_path': './adapters/new-model-nrsc',
    'color': '#HEXCOLOR',
    'icon': '🤖'
}
```

2. Place adapter weights in `./adapters/new-model-nrsc/`

3. Update prompt formatting in `model_manager.py` if needed

## Troubleshooting

### Model Loading Issues
- Ensure adapter paths exist and contain valid weights
- Check available memory (models require 4-8GB RAM)
- Verify PyTorch installation with MPS support

### Generation Errors
- Reduce `MAX_NEW_TOKENS` for memory constraints
- Check model compatibility with tokenizer
- Review logs for detailed error messages

### Performance Issues
- Use smaller models (1B) on limited hardware
- Reduce batch size or sequence length
- Enable MPS acceleration on Apple Silicon

## Dependencies

Key dependencies:
- Flask 3.0.0 - Web framework
- PyTorch 2.1.0 - Deep learning framework
- Transformers 4.36.0 - HuggingFace models
- PEFT 0.7.1 - Parameter-efficient fine-tuning
- Accelerate 0.25.0 - Model acceleration

See `requirements.txt` for complete list.

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Contact

[Add contact information here]

## Acknowledgments

- Built for National Remote Sensing Centre (NRSC)
- Uses Meta's Llama and Alibaba's Qwen models
- Powered by HuggingFace Transformers and PEFT
