from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from config import Config
from models.model_manager import ModelManager
from utils.logger import logger
import torch

app = Flask(__name__)
app.config.from_object(Config)
CORS(app)

# Initialize model manager
model_manager = ModelManager(Config)

@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html', models=Config.MODELS)

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat requests."""
    try:
        data = request.json
        question = data.get('question', '').strip()
        model_key = data.get('model', 'llama3.2-3b')
        
        if not question:
            return jsonify({
                'success': False,
                'error': 'Question cannot be empty'
            }), 400
        
        if model_key not in Config.MODELS:
            return jsonify({
                'success': False,
                'error': 'Invalid model selected'
            }), 400
        
        logger.info(f"📨 Received question for {model_key}: {question[:100]}...")
        
        # Generate response
        result = model_manager.generate_response(model_key, question)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"❌ Error in chat endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get available models."""
    return jsonify({
        'success': True,
        'models': Config.MODELS
    })

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'success': True,
        'status': 'healthy',
        'device': 'mps' if torch.backends.mps.is_available() else 'cpu'
    })

if __name__ == '__main__':
    logger.info("🚀 Starting NRSC Model Playground...")
    logger.info(f"🖥️ Device: {'MPS (Apple Silicon)' if torch.backends.mps.is_available() else 'CPU'}")
    app.run(host='0.0.0.0', port=5000, debug=Config.DEBUG)