# Cell 1: Install Dependencies
# ============================================================================
# Run this cell first to install all required packages.
# ============================================================================

!pip -q install dspy-ai openpyxl
!pip -q install faiss-cpu
!pip -q install sentence-transformers rerankers
!pip -q install huggingface_hub
!pip -q install pydantic tqdm tiktoken
!pip -q install anthropic  # For Claude/Anthropic provider support

print("✅ All dependencies installed")
print("\nNext: Run Cell 2 (Environment Setup)")
