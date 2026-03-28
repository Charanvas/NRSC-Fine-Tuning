# scripts/5_run_chatbot.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import config
from src.inference.chatbot import NRSCChatbot

def main():
    print("="*50)
    print("NRSC Chatbot")
    print("="*50)
    
    # Check if fine-tuned model exists
    if not config.FINETUNED_MODEL_PATH.exists():
        print(f"\n✗ Fine-tuned model not found at {config.FINETUNED_MODEL_PATH}")
        print("\nPlease ensure you have:")
        print("1. Fine-tuned the model (locally or online)")
        print("2. Downloaded and placed it in the correct directory")
        return
    
    # Initialize chatbot
    print("\nInitializing chatbot...")
    chatbot = NRSCChatbot(
        finetuned_model_path=config.FINETUNED_MODEL_PATH,
        json2_db_path=config.JSON2_DB_PATH,
        pdf_db_path=config.PDF_DB_PATH,
        max_new_tokens=config.MAX_NEW_TOKENS,
        temperature=config.TEMPERATURE
    )
    
    # Start interactive chat
    chatbot.interactive_chat()

if __name__ == "__main__":
    main()