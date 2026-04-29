# Cell 4: API Keys & Shared Configuration
# ============================================================================
# Enter API keys and define shared utilities used by Cell 5 and Cell 6.
# Model selection happens in each downstream cell, not here.
# ============================================================================

import dspy
from typing import List, Dict, Optional
import os

# ============================================================================
# SECTION 1: API Key Input (both optional — provide at least one)
# ============================================================================

print("🔑 Enter API keys (press Enter to skip a provider):\n")

openai_key = input("OpenAI API key (optional): ").strip()
anthropic_key = input("Anthropic API key (optional): ").strip()

if openai_key:
    os.environ['OPENAI_API_KEY'] = openai_key
    print("  ✅ OpenAI key set")

if anthropic_key:
    os.environ['ANTHROPIC_API_KEY'] = anthropic_key
    print("  ✅ Anthropic key set")

if not openai_key and not anthropic_key:
    raise ValueError("❌ At least one API key is required! Please re-run this cell.")

# ============================================================================
# SECTION 2: Available Providers & Model Selection Helper
# ============================================================================

PROVIDER_MODELS = {
    "openai": {
        "1": ("openai/gpt-5-mini", "GPT-5 Mini — fast, cost-effective"),
        "2": ("openai/gpt-5", "GPT-5 — higher quality"),
    },
    "anthropic": {
        "1": ("anthropic/claude-sonnet-4-20250514", "Claude Sonnet — fast, cost-effective"),
        "2": ("anthropic/claude-opus-4-20250514", "Claude Opus — highest quality"),
    }
}

available_providers = []
if openai_key:
    available_providers.append("openai")
if anthropic_key:
    available_providers.append("anthropic")

def select_and_configure_model():
    """Interactive model selection and DSPy configuration. Call from Cell 5 or Cell 6."""
    # Select provider
    if len(available_providers) == 1:
        provider = available_providers[0]
        print(f"\n📌 Using {provider.title()} (only key provided)")
    else:
        print(f"\n📌 Select LLM provider:")
        print(f"  1. OpenAI")
        print(f"  2. Anthropic (Claude)")
        choice = input("Enter choice (1 or 2): ").strip()
        provider = "anthropic" if choice == "2" else "openai"

    # Select model
    print(f"\n📌 Select {provider.title()} model:")
    for key, (model_id, description) in PROVIDER_MODELS[provider].items():
        print(f"  {key}. {description}")

    model_choice = input("Enter choice (1 or 2, default=1): ").strip() or "1"
    model_id, model_desc = PROVIDER_MODELS[provider].get(model_choice, PROVIDER_MODELS[provider]["1"])

    # Configure DSPy — reasoning models (GPT-5) require temperature=1.0 and max_tokens>=16000
    is_reasoning_model = "gpt-5" in model_id
    llm = dspy.LM(
        model=model_id,
        max_tokens=16000 if is_reasoning_model else 4000,
        temperature=1.0 if is_reasoning_model else 0.4,
        num_retries=5,         # Retry on rate limits
    )
    dspy.configure(lm=llm)

    print(f"\n✅ DSPy configured with: {model_desc}")
    print(f"   Model ID: {model_id}")
    print(f"   Max tokens: 4000 | Temperature: 0.4")
    return model_id, model_desc

print(f"\n✅ API keys ready. Available providers: {', '.join(p.title() for p in available_providers)}")
print(f"   Model selection will happen when you run Cell 5 or Cell 6.")

# ============================================================================
# SECTION 3: PoliticalScienceRetriever (DSPy wrapper for FAISS + reranker)
# ============================================================================

class PoliticalScienceRetriever(dspy.Retrieve):
    """Custom DSPy retriever using the FAISS index and reranker from Cell 3"""

    def __init__(self, k: int = 5):
        super().__init__(k=k)
        self.k = k
        self.last_results = []

    def forward(self, query_or_queries, k=None, **kwargs):
        """
        Retrieve passages using FAISS + reranker.

        Args:
            query_or_queries: Single query string or list of queries
            k: Number of results to return (overrides self.k)
            **kwargs: country, category filters

        Returns:
            dspy.Prediction with passages
        """
        k = k if k is not None else self.k

        # Handle single query or list
        if isinstance(query_or_queries, str):
            queries = [query_or_queries]
        else:
            queries = query_or_queries

        # Get filters from kwargs
        country = kwargs.get('country', None)
        category = kwargs.get('category', None)

        all_passages = []
        all_results = []

        for query in queries:
            # Use retrieve_and_rerank from Cell 3
            results = retrieve_and_rerank(
                query=query,
                top_k=k * 2,
                final_k=k,
                country_filter=country,
                category_filter=category
            )

            passages = [chunk['text'] for chunk in results]
            all_passages.extend(passages)
            all_results.extend(results)

        # Store metadata for later access
        self.last_results = all_results

        return dspy.Prediction(passages=all_passages)

# Quick test
retriever = PoliticalScienceRetriever(k=5)
print("\n✅ PoliticalScienceRetriever ready")
print(f"\nNext: Run Cell 5 (Scoring System) or Cell 6 (Interactive Q&A)")
