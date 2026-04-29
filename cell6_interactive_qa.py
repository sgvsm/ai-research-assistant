# Cell 6: Interactive Q&A on the Corpus
# ============================================================================
# Ask questions about countries in the corpus and get AI-generated answers
# with source citations. Uses the LLM provider configured in Cell 4.
#
# Requires: Cell 3 (retrieval), Cell 4 (LLM config + PoliticalScienceRetriever)
# ============================================================================

import dspy
from typing import Optional, List, Dict
from collections import Counter

# ============================================================================
# Select LLM model for Q&A
# ============================================================================
print("🤖 Interactive Q&A on the Corpus")
print("=" * 60)
select_and_configure_model()
print("=" * 60)

# ============================================================================
# SECTION 1: Q&A Signature and Module
# ============================================================================

class AnswerPoliticalQuestion(dspy.Signature):
    """Answer questions about democratization, democratic backsliding, and political transitions
    using retrieved academic documents. Provide comprehensive, evidence-based answers with
    references to specific findings from the source material."""

    context = dspy.InputField(desc="Retrieved passages from political science research documents, labeled with [Source N] tags")
    question = dspy.InputField(desc="Question about democratization, democratic backsliding, or political transitions")
    country = dspy.InputField(desc="Country being asked about (if specified), or 'All' for general questions")

    answer = dspy.OutputField(desc="Comprehensive, well-structured answer based on the provided context. Include inline citations like [Source 1], [Source 2] when referencing specific evidence.")

class CorpusQA(dspy.Module):
    """Interactive Q&A module that retrieves documents and generates answers"""

    def __init__(self, k: int = 10):
        super().__init__()
        self.retrieve = PoliticalScienceRetriever(k=k)
        self.generate = dspy.ChainOfThought(AnswerPoliticalQuestion)

    def forward(self, question: str, country: Optional[str] = None,
                category: Optional[str] = None):
        # Retrieve relevant passages
        context_pred = self.retrieve.forward(question, country=country, category=category)
        metadata = self.retrieve.last_results

        # Create context with source labels
        context_parts = []
        for i, (passage, meta) in enumerate(zip(context_pred.passages, metadata), 1):
            source_file = meta.get('source_file', 'unknown')
            source_country = meta.get('country', 'unknown')
            context_parts.append(f"[Source {i}: {source_file} — {source_country}]\n{passage}")

        context = "\n\n---\n\n".join(context_parts)

        # Generate answer
        result = self.generate(
            context=context,
            question=question,
            country=country or "All"
        )

        return result, metadata

# Initialize Q&A module
qa_module = CorpusQA(k=10)
print("✅ Interactive Q&A module ready\n")

# ============================================================================
# SECTION 2: Show Available Countries
# ============================================================================

print("🌎 Available countries in corpus:")
print("=" * 60)

country_counts = Counter(chunk.get('country', 'unknown') for chunk in chunks_data)
sorted_countries = sorted(country_counts.items())

for i, (country, count) in enumerate(sorted_countries, 1):
    print(f"  {i:>2}. {country:<45} ({count} chunks)")

print(f"\nTotal: {len(sorted_countries)} countries, {len(chunks_data)} chunks")

# ============================================================================
# SECTION 3: Interactive Query
# ============================================================================

print("\n" + "=" * 80)
print("📝 ASK A QUESTION")
print("=" * 80)

question = input("\nEnter your question: ").strip()

if not question:
    print("⚠️ No question entered. Re-run this cell to try again.")
else:
    country_input = input("Country filter (press Enter to search all): ").strip() or None
    category_input = input("Category filter — 'Cases Democratization' or 'Cases Democratic Backsliding' (Enter to skip): ").strip() or None

    print(f"\n{'=' * 80}")
    print(f"🔍 Question: {question}")
    if country_input:
        print(f"🌎 Country: {country_input}")
    if category_input:
        print(f"📂 Category: {category_input}")
    print(f"{'=' * 80}\n")
    print("⏳ Retrieving documents and generating answer...\n")

    # Run Q&A
    result, sources = qa_module(question, country=country_input, category=category_input)

    # Display answer
    print("🤖 ANSWER:")
    print("-" * 80)
    print(result.answer)

    # Display reasoning if available
    if hasattr(result, 'reasoning') and result.reasoning:
        print(f"\n💭 REASONING:")
        print("-" * 80)
        print(result.reasoning)

    # Display sources
    print(f"\n{'=' * 80}")
    print("📚 SOURCES CITED:")
    print("=" * 80)

    for i, meta in enumerate(sources, 1):
        print(f"\n[Source {i}]")
        print(f"  File: {meta.get('source_file', 'unknown')}")
        print(f"  Category: {meta.get('category', 'unknown')}")
        print(f"  Country: {meta.get('country', 'unknown')}")
        print(f"  Relevance: {meta.get('rerank_score', 0):.4f}")
        print(f"  Preview: {meta.get('text', '')[:150]}...")

    print(f"\n✅ Done! Re-run this cell to ask another question.")
