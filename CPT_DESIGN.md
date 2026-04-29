# Continued Pre-Training (CPT) — Knowledge Model Design Doc

## Purpose of this document

This file is the entry point for any new working session on the CPT phase of the
project. It describes what the existing pipeline is, what we want to build, the
design choices we have already settled on, the choices still open, and the
practical context (compute, corpus, integration target) needed to make further
decisions. Read this first; it should be enough to resume work without prior
chat history.

---

## 1. Project context

### 1.1 What the project does

We are building a two-model architecture to score countries on indicators of
democratic backsliding, specifically the collaboration vs. confrontation
relationship between state actors and non-state armed groups (criminal
organizations, militias, insurgent groups).

The downstream scoring task is implemented in `cell5_scoring_v2.py` using DSPy
modules backed by an API LLM (GPT-5 / Claude Sonnet class). It scores a set of
named indicators (truces, criminal_brokers, criminal_repression, etc.) for a
given country and time period, producing a composite score.

### 1.2 Existing pipeline (the cells in this directory)

- `cell1_dependencies.py` — package installs.
- `cell2_environment.py` — paths, environment variables, Drive mounting.
- `cell3_retrieval.py` — loads the FAISS index and the chunk metadata pickle,
  defines `retrieve_and_rerank()` with optional country/category filters and
  reranking via `BAAI/bge-reranker-v2-m3`.
- `cell4_llm_config.py` — configures the API LLM provider used by DSPy.
- `cell5_scoring_v2.py` — the scoring system. The relevant module for CPT is
  `ExpandLocalTerms`, a DSPy signature that asks the API LLM to produce a
  country-and-period-specific list of armed group names, leaders, operations,
  slang, etc. These terms are injected into FAISS queries to improve retrieval
  recall on country-specific entities. This is the single LLM call that the
  CPT model is intended to replace.
- `cell6_interactive_qa.py` — interactive query interface used for debugging.

### 1.3 Corpus characteristics

- Source: PDFs about democratic backsliding cases, organised by country in a
  folder structure such as `Cases Democratic Backsliding/Bolivia (2007-Present)/`.
- Language: predominantly **English**, with embedded Spanish names, terminology,
  and direct quotations. Treat the corpus as English-primary, Spanish-secondary.
- Already chunked using `tiktoken` (OpenAI tokenizer) at ~1000 tokens per chunk,
  written to `outputs/all_chunks.jsonl`, then embedded with
  `BAAI/bge-m3` and stored as a `faiss.IndexFlatIP` plus a pickled list of dicts.
- Each chunk dict carries at least: `text`, `country`, `category`, `source_file`,
  `source_path`, `chunk_index`, `token_count`. Available via `chunks_data` after
  running `cell3_retrieval.py`.

### 1.4 What "country" looks like in metadata

The `country` field can include a time period in parentheses
(e.g. `Colombia (2002–2010)`). Code in `cell5_scoring_v2.py` parses this for
period extraction. The CPT pipeline should preserve this convention exactly so
that the metadata header used at training matches what the downstream scorer
will pass at inference.

---

## 2. What we want to build

A "knowledge model": a small open-source language model whose weights have been
adapted via Continued Pre-Training (CPT) on the existing corpus, so that it has
absorbed corpus-specific named entities, terminology, and country/period
associations.

The knowledge model is **not** a reasoning model. Reasoning, scoring,
justification, and structured output remain the job of the API LLM (GPT-5 /
Claude Sonnet class) called via DSPy in `cell5_scoring_v2.py`.

### 2.1 Explicit non-goals

- No synthetic Q&A generation. CPT only — next-token prediction on raw corpus
  text.
- No instruction tuning, SFT, RLHF, DPO, or ORPO in this phase.
- No automated hyperparameter search.
- No rewrite of `cell5_scoring_v2.py` or the DSPy structure. The CPT model
  plugs into one specific call inside it.

### 2.2 Deliverables for the next coding session

- `cell7_cpt_training.py`: load `chunks_data`, format with metadata headers,
  tokenize, load the chosen base model, run LoRA-based CPT, save adapter
  weights and (optionally) a merged model.
- `cell8_cpt_eval.py`: load the CPT model, compute held-out perplexity per
  country, run a closed-book entity-recall test, and produce a base-vs-CPT
  qualitative comparison.

---

## 3. Design decisions already made

### 3.1 Base model: Qwen2.5-1.5B

Chosen because:
- The corpus is English-primary with Spanish secondary content (Latin American
  cases). Qwen2.5 handles both well and is among the strongest small models on
  multilingual benchmarks. SmolLM2 is English-only and was rejected for that
  reason; Phi-3.5-mini at 3.8B is borderline for free-tier Colab GPUs.
- 1.5B is the sweet spot between memorisation capacity (larger = more facts
  retained per LoRA update) and feasibility on a T4. The 0.5B variant was
  rejected as too small to retain corpus-specific knowledge meaningfully.
- 32K native context, Apache 2.0 licence.

Fallback if Qwen tokenisation behaves badly on the specific Spanish content:
Llama-3.2-1B.

### 3.2 Training method: LoRA, not full fine-tuning

- Full FT on a 1.5B model does not fit comfortably on a T4 alongside the
  optimiser state and a 2048-token sequence.
- LoRA is the standard approach for CPT on small corpora; it also reduces
  catastrophic forgetting of the base model's general capabilities.
- LoRA configuration baseline: `r=32`, `alpha=64`, target the attention
  projections **and** the MLP projections (`q_proj, k_proj, v_proj, o_proj,
  gate_proj, up_proj, down_proj`). MLPs carry most of the factual knowledge,
  so a CPT LoRA that only touches attention will underperform.
- Output: save adapter weights to Drive (~100-200MB). Optionally produce a
  merged full-weights checkpoint for easier downstream loading.

### 3.3 Framework: Unsloth (with HF/TRL fallback)

Unsloth gives ~2x speed and ~50% memory savings on the supported architectures
(Qwen2.5 and Llama-3.2 both supported). Use it if the install behaves on Colab;
fall back to plain `transformers` + `peft` + `trl` if it does not.

### 3.4 Training data formatting

Each training example is the metadata header followed by the chunk text:

```
[Country: <country>] [Period: <period>] [Category: <category>]

<chunk text>
```

- The header format is fixed because we will reuse it as the inference prompt
  for the integration target (see §3.6). Training and inference must use byte-
  identical prefixes.
- If the country field already contains a parenthesised period, parse it the
  same way `cell5_scoring_v2.py` does, so that `[Country: Colombia]
  [Period: 2002–2010]` is the canonical form rather than embedding the period
  inside the country.

### 3.5 Packing, shuffling, and split

- Pack chunks into sequences of **2048 tokens** (Qwen tokeniser, not tiktoken)
  separated by EOS.
- Pack within a single country and within a single source document. Do not
  cross country boundaries inside a sequence — that creates spurious cross-
  country associations.
- Shuffle at the **packed-sequence** level. Within each packed sequence, keep
  document order intact (sort by `chunk_index` within `source_file` before
  packing).
- Hold out **5–10% of chunks per country, per document** for validation,
  selected at random. We are measuring whether the model has memorised
  corpus content, not whether it generalises to unseen documents, so within-
  document hold-out is the right choice.

### 3.6 Integration target: query expansion in cell5 (option b)

The CPT model replaces the `ExpandLocalTerms` DSPy call in
`cell5_scoring_v2.py`. At inference, the prompt is:

```
[Country: <country>] [Period: <period>]

Key armed groups, leaders, and operations:
-
```

The model continues from the dash, producing a list of country- and period-
specific entities. The function `_get_expanded_terms` becomes a local model
call instead of a DSPy call; the rest of the scoring pipeline is unchanged.

Rejected alternatives:
- (a) Replacing FAISS retrieval with direct generation: too high a hallucination
  risk for a 1.5B CPT model. The corpus is the source of truth, not the model.
- (c) Fact-checking retrieved passages: not clearly differentiated from (b)
  in practice and adds complexity without obvious payoff.

Optional later extension: rerank retrieved passages by perplexity under the
CPT model. Out of scope for the first iteration; revisit after evaluation.

### 3.7 Hyperparameter baseline

These are starting values, not final values. The eval cell exists so we can
adjust them.

- Learning rate: **2e-4** (LoRA range, not the 1e-5/5e-5 full-FT range).
- Epochs: **2**, watching validation loss for overfitting.
- Effective batch size: **16–32** via micro batch 1–2 plus gradient
  accumulation 8–16.
- Warmup: ~3% of total steps, cosine decay.
- Optimiser: 8-bit AdamW (bitsandbytes).
- Gradient checkpointing: on.
- Precision: **fp16 on T4**, **bf16 on A100**. T4 (compute capability 7.5)
  does not have native bf16; do not force it.
- Checkpoint every ~200 steps to survive Colab disconnects.
- Logging: WandB free tier preferred; TensorBoard acceptable.

### 3.8 Evaluation plan

In order of priority:

1. **Held-out perplexity per country.** Cleanest quantitative signal. Compare
   base-model PPL to CPT-model PPL on the same held-out chunks. A successful
   run typically lowers PPL on in-domain text by 20–40%.
2. **Closed-book entity recall.** Build a small gold set per country: 15–25
   named entities (group names, leader names, operations, slang) known to be
   in the corpus. Prompt the model with the inference prefix from §3.6 and
   measure recall@20 of those entities in the generation. This is the
   evaluation that maps directly to the integration target — if CPT does not
   beat base by a meaningful margin here, the integration is not worth
   shipping.
3. **Qualitative completions.** 5–10 prompts per country. Read the
   continuations and judge whether they look like corpus content or generic
   web text. Sanity check, not a metric.

Skip whole-passage memorisation tests; small models will not pass them and
they are not relevant to the integration target.

---

## 4. Open questions for the next session

These need answers before writing `cell7_cpt_training.py`:

1. **Corpus token count under the Qwen tokeniser.** The existing `token_count`
   field uses tiktoken and is not directly usable. Need to retokenise once
   and sum, to know how big training really is and whether T4 is enough.
2. **Country distribution.** If the corpus is heavily skewed toward one or two
   countries (likely Colombia or Mexico), small-country knowledge will be
   under-learned. May need per-country oversampling. Quick `Counter` over
   `chunks_data` answers this.
3. **Are chunks pre-sorted** by `source_file` and `chunk_index`? Packing
   assumes yes; if not, sort first.
4. **Colab tier:** free T4 vs Pro A100. Drives precision (fp16 vs bf16) and
   feasibility ceiling on epochs/context length.
5. **WandB vs TensorBoard** preference for logging.
6. **Drive paths** to use for checkpoint and final adapter output. Should
   live alongside the existing `EMBEDDINGS_PATH` / `OUTPUTS_PATH` conventions.

---

## 5. Why CPT (and not the alternatives)

Quick justification for context, since this is a thesis project and the
decision should be defensible.

- **Why not just RAG with a better LLM?** Already in place via
  `cell5_scoring_v2.py`. The bottleneck is country-specific entity recall in
  the query expansion step: the API LLM produces generic terms because it
  does not know the small armed groups documented only in this corpus.
- **Why not fine-tune the API LLM?** Closed weights, expensive, and most
  providers do not support genuine CPT, only SFT on Q&A pairs. We explicitly
  rejected synthetic Q&A.
- **Why not just keyword extraction from the corpus?** Loses the
  country/period conditioning. A CPT'd small model gives us a queryable
  conditional distribution `P(entity | country, period)` for free.
- **Why a small model?** It only has to do term listing. The reasoning stays
  with the API LLM. Small + cheap + local is the right shape for this role.

---

## 6. What is in this directory

- `cell1_dependencies.py` through `cell6_interactive_qa.py`: the active
  pipeline cells, copied from the parent project. Treat these as the source
  of truth for how chunks are structured and how scoring works.
- `CPT_DESIGN.md`: this file.

The CPT cells (`cell7_cpt_training.py`, `cell8_cpt_eval.py`) do not exist
yet. They are the deliverable of the next session.

---

## 7. How to resume in a new session

1. Read this file end to end.
2. Skim `cell5_scoring_v2.py`, especially the `ExpandLocalTerms` signature
   and `_get_expanded_terms` method — that is the integration target.
3. Skim `cell3_retrieval.py` to confirm how `chunks_data` is loaded and what
   fields are available.
4. Answer the open questions in §4 (a quick exploratory cell over
   `chunks_data` covers questions 1–3).
5. Write `cell7_cpt_training.py` per §3, then `cell8_cpt_eval.py` per §3.8.
6. Run training, run eval, decide whether to swap the call inside
   `_get_expanded_terms` in `cell5_scoring_v2.py`.
