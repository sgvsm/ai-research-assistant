# Cell 2: Environment Setup
# ============================================================================
# Mount Google Drive, set project paths, and authenticate Hugging Face.
# ============================================================================

from google.colab import drive
import os
from huggingface_hub import login

# Mount Google Drive
drive.mount('/content/drive')

# Set up project paths
PROJECT_PATH = '/content/drive/MyDrive/democracy-backsliding-collab'
PDF_PATH = f'{PROJECT_PATH}/pdfs'
PARSED_PATH = f'{PROJECT_PATH}/parsed'
MODELS_PATH = f'{PROJECT_PATH}/models'
EMBEDDINGS_PATH = f'{PROJECT_PATH}/embeddings'
OUTPUTS_PATH = f'{PROJECT_PATH}/outputs'

# Authenticate with Hugging Face (needed for embedding/reranker models)
HF_TOKEN = input("Enter your Hugging Face token: ")
login(token=HF_TOKEN)

print(f"\n✅ Environment setup complete!")
print(f"📁 Project path: {PROJECT_PATH}")
print(f"\nNext: Run Cell 3 (Load Retrieval System)")
