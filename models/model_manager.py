import torch
from utils.logger import logger
from models.adapter_loader import AdapterLoader

class ModelManager:
    """Manage multiple models and handle inference - FIXED for Qwen."""
    
    def __init__(self, config):
        self.config = config
        self.adapter_loader = AdapterLoader()
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"🖥️ Using device: {self.device}")
    
    def format_prompt(self, question, model_key):
        """Format prompt based on model type."""
        
        system_message = """You are the official NRSC (National Remote Sensing Centre) assistant. 
Answer questions accurately and comprehensively based on your knowledge about NRSC's mandate, services, satellites, and remote sensing applications.
Provide detailed, informative responses with specific examples and technical details where relevant.
Aim for thorough explanations that cover multiple aspects of the topic."""
        
        if 'llama' in model_key.lower():
            prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_message}<|eot_id|><|start_header_id|>user<|end_header_id|>

{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        elif 'qwen' in model_key.lower():
            prompt = f"""<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
"""
        else:
            prompt = f"### Question: {question}\n\n### Answer:"
        
        return prompt
    
    def extract_response(self, full_response, model_key):
        """Extract clean response from model output."""
        
        if 'llama' in model_key.lower():
            # Try different separators
            separators = [
                'assistant<|end_header_id|>\n\n',
                'assistant<|end_header_id|>',
                '<|start_header_id|>assistant<|end_header_id|>',
            ]
            
            for sep in separators:
                if sep in full_response:
                    response = full_response.split(sep)[-1].strip()
                    break
            else:
                response = full_response
            
            # Clean up
            response = response.replace('<|eot_id|>', '').strip()
            
        elif 'qwen' in model_key.lower():
            # Qwen response extraction
            if '<|im_start|>assistant' in full_response:
                response = full_response.split('<|im_start|>assistant')[-1]
                response = response.split('<|im_end|>')[0].strip()
            elif 'assistant\n' in full_response:
                response = full_response.split('assistant\n')[-1].strip()
            else:
                response = full_response
            
            # Clean up
            response = response.replace('<|im_end|>', '').strip()
            
        else:
            response = full_response.split("### Answer:")[-1].strip()
        
        # Ensure response ends with proper punctuation
        response = self.ensure_complete_sentence(response)
        
        return response
    
    def ensure_complete_sentence(self, text):
        """Ensure text ends with proper punctuation."""
        text = text.strip()
        if not text:
            return text
        
        # Check if ends with sentence-ending punctuation
        if text[-1] not in '.!?':
            # Find last complete sentence
            last_period = max(text.rfind('.'), text.rfind('!'), text.rfind('?'))
            if last_period > len(text) * 0.5:  # If found in latter half
                text = text[:last_period + 1]
            else:
                text += '.'  # Add period if no sentence ending found
        
        return text
    
    def generate_response(self, model_key, question):
        """Generate response using specified model."""
        
        try:
            # Load model if not already loaded
            model_data = self.adapter_loader.load_model_with_adapter(
                model_key,
                self.config.MODELS[model_key]
            )
            
            model = model_data['model']
            tokenizer = model_data['tokenizer']
            is_qwen = model_data.get('is_qwen', False)
            model_device = model_data.get('device', self.device)
            has_adapter = model_data.get('has_adapter', False)
            
            logger.info(f"🤔 Generating with {model_key} on {model_device}")
            if not has_adapter:
                logger.warning(f"⚠️ Using BASE model (adapter not loaded)")
            
            # Format prompt
            prompt = self.format_prompt(question, model_key)
            
            # Tokenize - use appropriate dtype based on device
            dtype = torch.float32 if model_device.type == "cpu" else torch.float16
            
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            )
            
            # Move inputs to model device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
            
            # Generate
            logger.info(f"🎯 Starting generation...")
            
            generation_config = {
                'max_new_tokens': self.config.MAX_NEW_TOKENS,
                'temperature': self.config.TEMPERATURE,
                'top_p': self.config.TOP_P,
                'do_sample': True,
                'pad_token_id': tokenizer.pad_token_id,
                'eos_token_id': tokenizer.eos_token_id,
                'repetition_penalty': 1.1,
            }
            
            # Special settings for Qwen on CPU
            if is_qwen and model_device.type == "cpu":
                logger.info(f"🤖 Using Qwen CPU-optimized settings")
                generation_config['max_new_tokens'] = min(768, generation_config['max_new_tokens'])
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    **generation_config
                )
            
            # Decode
            full_response = tokenizer.decode(outputs[0], skip_special_tokens=False)
            
            # Extract clean response
            response = self.extract_response(full_response, model_key)
            
            logger.info(f"✅ Generated {len(response)} characters")
            
            return {
                'success': True,
                'response': response,
                'model': self.config.MODELS[model_key]['name'],
                'has_adapter': has_adapter,
                'device': str(model_device)
            }
            
        except Exception as e:
            logger.error(f"❌ Generation error: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            
            return {
                'success': False,
                'error': str(e),
                'model': model_key
            }