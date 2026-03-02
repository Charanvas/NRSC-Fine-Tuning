import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig
from utils.logger import logger
import os

class AdapterLoader:
    """Fixed adapter loader for M1 Mac with Qwen support."""
    
    def __init__(self):
        self.loaded_models = {}
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"🖥️ Using device: {self.device}")
    
    def get_base_model_name(self, ollama_model_name):
        """Map model names to HuggingFace model IDs."""
        model_mapping = {
            'llama3.2:3b': 'meta-llama/Llama-3.2-3B-Instruct',
            'llama3.2:1b': 'meta-llama/Llama-3.2-1B-Instruct',
            'qwen2.5:3b': 'Qwen/Qwen2.5-3B-Instruct'
        }
        return model_mapping.get(ollama_model_name, ollama_model_name)
    
    def is_qwen_model(self, model_name):
        """Check if model is a Qwen model."""
        return 'qwen' in model_name.lower()
    
    def load_base_model_safe(self, base_model_name, is_qwen=False):
        """Load base model with proper settings for M1 Mac."""
        
        logger.info(f"🔧 Loading base model: {base_model_name}")
        
        # Use consistent loading strategy to avoid meta tensor issues
        logger.info(f"📥 Loading model without device_map to avoid meta tensors...")
        
        try:
            model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16,
                device_map=None,  # Avoid meta tensors
                trust_remote_code=True,
                low_cpu_mem_usage=False  # Load directly to avoid meta device
            )
            
            # Move to appropriate device
            if self.device == "mps":
                logger.info(f"🔄 Moving model to MPS...")
                model = model.to("mps")
                logger.info(f"✅ Model successfully on MPS")
            else:
                logger.info(f"💡 Keeping model on CPU")
                model = model.to("cpu")
            
            return model
            
        except Exception as e:
            logger.error(f"❌ Loading failed: {e}")
            logger.info(f"🔄 Trying CPU-only loading...")
            
            model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float32,
                device_map="cpu",
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            return model
    
    def load_adapter_safe(self, base_model, adapter_path, is_qwen=False):
        """Load and merge adapter with proper error handling."""
        
        try:
            logger.info(f"🔗 Loading adapter from: {adapter_path}")
            
            # Get the device of base model
            base_device = next(base_model.parameters()).device
            logger.info(f"📍 Base model is on: {base_device}")
            
            # Load adapter with consistent settings
            logger.info(f"📥 Loading adapter...")
            peft_model = PeftModel.from_pretrained(
                base_model,
                adapter_path,
                is_trainable=False
            )
            
            logger.info(f"⚡ Merging adapter with base model...")
            merged_model = peft_model.merge_and_unload()
            
            # Ensure merged model is on correct device
            if merged_model.device != base_device:
                logger.info(f"🔄 Moving merged model to {base_device}...")
                merged_model = merged_model.to(base_device)
            
            logger.info(f"✅ Adapter merged successfully!")
            return merged_model, True
            
        except Exception as e:
            logger.error(f"❌ Adapter loading failed: {str(e)}")
            logger.info(f"💡 Continuing with base model only...")
            return base_model, False
    
    def load_model_with_adapter(self, model_key, config):
        """Main method to load model with optional adapter."""
        
        if model_key in self.loaded_models:
            logger.info(f"✅ Model {model_key} already loaded")
            return self.loaded_models[model_key]
        
        try:
            logger.info(f"🚀 Loading model: {config['name']}")
            
            adapter_path = config.get('adapter_path')
            base_model_config = config.get('base_model')
            
            # Determine base model name
            if adapter_path and os.path.exists(adapter_path):
                try:
                    peft_config = PeftConfig.from_pretrained(adapter_path)
                    base_model_name = peft_config.base_model_name_or_path
                    logger.info(f"📦 Base model from adapter config: {base_model_name}")
                except:
                    base_model_name = self.get_base_model_name(base_model_config)
                    logger.info(f"📦 Using mapped base model: {base_model_name}")
            else:
                base_model_name = self.get_base_model_name(base_model_config)
                logger.info(f"📦 Using default base model: {base_model_name}")
            
            # Check if Qwen model
            is_qwen = self.is_qwen_model(model_key) or self.is_qwen_model(base_model_name)
            
            # Load tokenizer
            logger.info(f"📝 Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(
                base_model_name,
                trust_remote_code=True,
                use_fast=True
            )
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id
            
            logger.info(f"✅ Tokenizer loaded")
            
            # Load base model with appropriate method
            base_model = self.load_base_model_safe(base_model_name, is_qwen)
            logger.info(f"✅ Base model loaded")
            
            # Try to load adapter if available
            has_adapter = False
            if adapter_path and os.path.exists(adapter_path):
                model, has_adapter = self.load_adapter_safe(base_model, adapter_path, is_qwen)
            else:
                logger.info(f"⚠️ No adapter found, using base model only")
                model = base_model
            
            # Set to eval mode
            model.eval()
            
            # Final device placement
            final_device = next(model.parameters()).device
            logger.info(f"📍 Final model location: {final_device}")
            
            self.loaded_models[model_key] = {
                'model': model,
                'tokenizer': tokenizer,
                'config': config,
                'has_adapter': has_adapter,
                'is_qwen': is_qwen,
                'device': final_device
            }
            
            status = "with fine-tuned adapter" if has_adapter else "BASE MODEL (no adapter)"
            logger.info(f"✅ Successfully loaded {config['name']} ({status})")
            logger.info(f"🎯 Ready for inference on {final_device}")
            
            return self.loaded_models[model_key]
            
        except Exception as e:
            logger.error(f"❌ Critical error loading {model_key}: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def unload_model(self, model_key):
        """Unload model to free memory."""
        if model_key in self.loaded_models:
            model_info = self.loaded_models[model_key]
            device = model_info.get('device', 'unknown')
            
            del self.loaded_models[model_key]
            
            # Clear cache based on device
            if device == torch.device('mps'):
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info(f"🗑️ Unloaded model: {model_key}")
    
    def unload_all_except(self, model_key):
        """Unload all models except specified one."""
        keys_to_unload = [k for k in self.loaded_models.keys() if k != model_key]
        for key in keys_to_unload:
            self.unload_model(key)