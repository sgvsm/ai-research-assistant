# Cell 3: Load FAISS Index and Setup Retrieval System
# ============================================================================
# Loads the pre-built FAISS index, embedding model, and reranker.
# Defines retrieve_and_rerank() used by all downstream cells.
# ============================================================================

import os
import pickle
import numpy as np
from typing import Optional, List, Dict
import faiss
from sentence_transformers import SentenceTransformer
from rerankers import Reranker

# ============================================================================
# SECTION 1: Load Embedding Model
# ============================================================================

print("Loading embedding model (BAAI/bge-m3)...")
embedder = SentenceTransformer('BAAI/bge-m3')
print("✅ Embedding model loaded")

# ============================================================================
# SECTION 2: Load FAISS Index and Chunk Metadata
# ============================================================================

index_path = f'{EMBEDDINGS_PATH}/faiss_index.bin'
meta_path = f'{EMBEDDINGS_PATH}/chunks_metadata.pkl'

if not os.path.exists(index_path) or not os.path.exists(meta_path):
    print(f"❌ Error: Index files not found at {EMBEDDINGS_PATH}")
    print("   Run data_preparation.py first to generate embeddings.")
    faiss_index = None
    chunks_data = []
else:
    faiss_index = faiss.read_index(index_path)
    with open(meta_path, 'rb') as f:
        chunks_data = pickle.load(f)
    print(f"✅ Loaded FAISS index with {faiss_index.ntotal} vectors")
    print(f"✅ Loaded {len(chunks_data)} chunk metadata entries")

# ============================================================================
# SECTION 3: Load Reranker
# ============================================================================

print("Loading reranker model (BAAI/bge-reranker-v2-m3)...")
try:
    reranker = Reranker('BAAI/bge-reranker-v2-m3', model_type='cross-encoder')
    print("✅ Reranker loaded")
except Exception as e:
    print(f"⚠️ Failed to load reranker: {e}")
    print("Attempting to fix dependencies...")
    os.system('pip install transformers torch')
    reranker = Reranker('BAAI/bge-reranker-v2-m3', model_type='cross-encoder')
    print("✅ Reranker loaded (after dependency fix)")

# ============================================================================
# SECTION 4: Retrieval Function
# ============================================================================

def retrieve_and_rerank(query: str,
                       top_k: int = 20,
                       final_k: int = 5,
                       country_filter: Optional[str] = None,
                       category_filter: Optional[str] = None,
                       country_weight: float = 2.0):
    """
    Retrieve relevant chunks and rerank them with optional country/category filtering.

    Args:
        query: Search query string
        top_k: Number of initial candidates from FAISS
        final_k: Number of results after reranking
        country_filter: Filter by country metadata (must match exactly)
        category_filter: Filter by category metadata
        country_weight: Boost factor for matching country

    Returns:
        List of reranked chunk dicts with scores
    """
    # Embed the query (sentence-transformers returns normalized numpy array)
    query_embedding = embedder.encode([query], normalize_embeddings=True)
    query_embedding = np.array(query_embedding, dtype='float32')

    # Search in FAISS
    search_k = top_k * 3 if (country_filter or category_filter) else top_k
    distances, indices = faiss_index.search(query_embedding, search_k)

    # Get retrieved chunks with filtering
    retrieved_chunks = []
    for idx, distance in zip(indices[0], distances[0]):
        if idx != -1 and idx < len(chunks_data):
            chunk = chunks_data[idx].copy()
            chunk['initial_score'] = float(distance)

            # Apply filtering
            if country_filter and chunk.get('country') != country_filter:
                continue
            if category_filter and chunk.get('category') != category_filter:
                continue

            # Apply country weighting
            if country_filter and chunk.get('country') == country_filter:
                chunk['initial_score'] *= country_weight

            retrieved_chunks.append(chunk)

            if len(retrieved_chunks) >= top_k:
                break

    # Rerank
    if len(retrieved_chunks) > 0:
        texts = [chunk['text'] for chunk in retrieved_chunks]
        try:
            rerank_results = reranker.rank(query, texts)

            reranked_chunks = []
            count = 0
            for result in rerank_results:
                if count >= final_k:
                    break
                chunk = retrieved_chunks[result.doc_id].copy()
                chunk['rerank_score'] = result.score
                reranked_chunks.append(chunk)
                count += 1

            return reranked_chunks
        except Exception as e:
            print(f"Reranking warning: {e}. Returning initial results.")
            return retrieved_chunks[:final_k]

    return []

# ============================================================================
# SECTION 5: Show Available Countries
# ============================================================================

if chunks_data:
    from collections import Counter
    country_counts = Counter(chunk.get('country', 'unknown') for chunk in chunks_data)
    print(f"\n📊 Available countries in corpus ({len(country_counts)} total):")
    for country, count in sorted(country_counts.items()):
        print(f"   {country}: {count} chunks")

print(f"\n✅ Retrieval system ready!")
print(f"Next: Run Cell 4 (LLM Provider Configuration)")