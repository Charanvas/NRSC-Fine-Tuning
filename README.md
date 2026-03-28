# NRSC QA Generator

A local LLM-powered pipeline that generates structured Question-Answer pairs from scraped NRSC (National Remote Sensing Centre) website data for AI chatbot fine-tuning. The pipeline runs entirely offline using [Ollama](https://ollama.com/) with Llama 3.1:8b.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Pipeline Stages](#pipeline-stages)
  - [Stage 1 — QA Generation](#stage-1--qa-generation-local_qa_generatorpy)
  - [Stage 2 — RAG Formatting](#stage-2--rag-formatting-qa_formatterpy)
  - [Stage 3 — Batch Splitting](#stage-3--batch-splitting-batch_makerpy)
- [Configuration](#configuration)
- [Output Files](#output-files)
- [Dataset Statistics](#dataset-statistics)
- [Fine-tuning Formats](#fine-tuning-formats)
- [Resume & Fault Tolerance](#resume--fault-tolerance)
- [Troubleshooting](#troubleshooting)

---

## Overview

The pipeline takes scraped NRSC web pages (JSON), filters out Hindi/Devanagari content, and uses a locally running Llama 3.1:8b model to generate comprehensive QA pairs covering all content types — paragraphs, tables, and lists. The output is exported in multiple fine-tuning formats ready for OpenAI, HuggingFace, and Llama training workflows.

```
scraped_data.json
      ↓
local_qa_generator.py   →  qa_pairs_incremental_<timestamp>.jsonl
      ↓
qa_formatter.py         →  nrsc_llama_rag_format.jsonl
      ↓
batch_maker.py          →  training_batches/batch_01.jsonl ... batch_13.jsonl
```

---

## Project Structure

```
QA generator/
├── local_qa_generator.py        # Stage 1: QA pair generation via Ollama
├── qa_formatter.py              # Stage 2: Convert QA pairs to Llama RAG format
├── batch_maker.py               # Stage 3: Split data into training batches
│
├── data/
│   └── scraped_data.json        # Input: scraped NRSC website pages
│
├── qa_output/                   # Stage 1 & 2 outputs
│   ├── qa_pairs_incremental_<timestamp>.jsonl   # Real-time QA output
│   ├── checkpoint_<timestamp>.json              # Resume checkpoint
│   ├── qa_pairs_final.json                      # Consolidated QA archive
│   ├── qa_pairs_openai.jsonl                    # OpenAI fine-tuning format
│   ├── qa_pairs_huggingface.jsonl               # HuggingFace format
│   ├── qa_pairs_llama.jsonl                     # Llama chat template format
│   ├── nrsc_llama_rag_format.jsonl              # RAG training format
│   ├── nrsc_llama_rag_format_readable.txt       # Human-readable preview
│   ├── nrsc_llama_rag_format_preview.json       # First 5 samples preview
│   ├── error_log.jsonl                          # Failed generation logs
│   └── skipped_pages.jsonl                      # Skipped page logs
│
├── training_batches/            # Stage 3 outputs
│   ├── batch_01.jsonl           # 250 samples each
│   ├── batch_02.jsonl
│   ├── ...
│   ├── batch_13.jsonl           # 197 samples (last batch)
│   └── batch_info.json          # Batch manifest
│
└── stats.txt                    # Final run statistics
```

---

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.com/) installed and running
- Llama 3.1:8b model pulled via Ollama
- ~8GB RAM (for Llama 3.1:8b)

---

## Installation

1. Install Python dependencies:

```bash
pip install ollama tqdm
```

2. Install and start Ollama:

```bash
# Install from https://ollama.com/
ollama serve
```

3. Pull the Llama model:

```bash
ollama pull llama3.1:8b
```

4. Verify Ollama is working:

```bash
ollama run llama3.1:8b "Hello"
```

---

## Pipeline Stages

### Stage 1 — QA Generation (`local_qa_generator.py`)

The core stage. Reads scraped NRSC pages, filters Hindi content, and generates QA pairs using Llama 3.1:8b.

**Run:**
```bash
python local_qa_generator.py
```

**What it does:**

1. Loads `scraped_data.json` containing a list of pages under the `pages` key
2. For each page, combines all content types into a single structured string:
   - `TITLE:` — page title
   - `SECTIONS:` — all headings joined by `|`
   - `CONTENT:` — English paragraphs (>30 chars)
   - `TABLES:` — markdown-formatted tables
   - `LISTS:` — bullet and numbered lists
3. Filters out Hindi/Devanagari text using Unicode range `\u0900–\u097F`. Text with >30% Hindi characters is excluded
4. Builds a dynamic prompt requesting 5–20 questions depending on content richness:
   - Base: `max(5, min(15, num_paragraphs))`
   - +3 if tables present
   - +2 if lists present
   - Capped at 20
5. Calls `ollama.chat()` with `temperature=0.7`, `top_p=0.9`, `num_predict=5000`
6. Parses the JSON array response, validates each QA pair (answer must be >50 chars)
7. Writes valid pairs immediately to `qa_pairs_incremental_<timestamp>.jsonl`
8. Saves a checkpoint after every page for resume capability
9. Retries up to 3 times on JSON parse errors or API failures (2s delay between retries)
10. Skips pages with combined content length <100 characters

**Input JSON structure expected:**
```json
{
  "pages": [
    {
      "url": "https://www.nrsc.gov.in/...",
      "title": "Page Title",
      "paragraphs": ["paragraph text..."],
      "headings": { "h1": ["heading"], "h2": ["subheading"] },
      "tables": [{ "headers": ["Col1", "Col2"], "rows": [["val1", "val2"]] }],
      "lists": {
        "unordered_lists": [{ "items": ["item1", "item2"] }],
        "ordered_lists":   [{ "items": ["step1", "step2"] }]
      }
    }
  ]
}
```

**QA pair output schema:**
```json
{
  "question": "What is the primary mandate of NRSC?",
  "answer": "NRSC is responsible for...",
  "question_type": "factual",
  "difficulty": "medium",
  "covers_sections": ["introduction"],
  "source_type": "paragraph",
  "source_url": "https://www.nrsc.gov.in/...",
  "source_title": "About NRSC",
  "model_used": "llama3.1:8b",
  "content_type": "full_page_context",
  "num_source_paragraphs": 5,
  "num_source_tables": 1,
  "num_source_list_items": 8,
  "has_table_data": true,
  "has_list_data": true,
  "generated_at": "2026-02-26T11:01:31"
}
```

---

### Stage 2 — RAG Formatting (`qa_formatter.py`)

Converts the generated QA pairs into Llama 3.1 RAG (Retrieval-Augmented Generation) training format with context injection.

**Run:**
```bash
python qa_formatter.py
```

**What it does:**

1. Loads QA pairs from the incremental JSONL file
2. For each pair, formats the answer as a "retrieved context" chunk (simulating what a vector DB would return)
3. Auto-structures answers with markdown headings and bullet points when the answer has 3+ sentences
4. Extracts the main topic from the question using regex patterns (`what is`, `describe`, `explain`, etc.) to generate a `### Heading`
5. Wraps everything in the Llama 3.1 chat template with a RAG context injection turn

**Output format per training example:**
```
<|begin_of_text|>
<|start_header_id|>system<|end_header_id|>
You are the official NRSC assistant. Answer only using provided context...
<|eot_id|>

<|start_header_id|>user<|end_header_id|>
{question}
<|eot_id|>

<|start_header_id|>assistant to=RAG_CONTEXT<|end_header_id|>
Retrieved Context:
{answer used as context}
<|eot_id|>

<|start_header_id|>assistant<|end_header_id|>
{structured answer}
<|eot_id|>
```

**Outputs produced:**
| File | Description |
|------|-------------|
| `nrsc_llama_rag_format.jsonl` | Full training dataset in RAG format |
| `nrsc_llama_rag_format_readable.txt` | First 10 examples in plain text for inspection |
| `nrsc_llama_rag_format_preview.json` | First 5 examples as formatted JSON |

---

### Stage 3 — Batch Splitting (`batch_maker.py`)

Splits the RAG-formatted JSONL into fixed-size batches for incremental or distributed training.

**Run:**
```bash
python batch_maker.py
```

**What it does:**

1. Loads `nrsc_llama_rag_format.jsonl`
2. Splits into batches of 250 samples each
3. Saves each batch as `batch_XX.jsonl` in `training_batches/`
4. Writes a `batch_info.json` manifest with sample counts per batch

**Current batch split (3,197 total samples):**
| Batches | Samples each |
|---------|-------------|
| batch_01 to batch_12 | 250 |
| batch_13 | 197 |

---

## Configuration

All configuration is set via constants at the top of each script's `main()` function:

**`local_qa_generator.py`**
```python
INPUT_JSON_FILE = 'data/scraped_data.json'   # Input scraped data
OUTPUT_DIR      = 'qa_output'                # Output directory
MODEL           = 'llama3.1:8b'              # Ollama model name
```

**`qa_formatter.py`**
```python
INPUT_FILE  = 'qa_output/qa_pairs_incremental_<timestamp>.jsonl'
OUTPUT_FILE = 'qa_output/nrsc_llama_rag_format.jsonl'
```

**`batch_maker.py`**
```python
INPUT_FILE  = 'qa_output/nrsc_llama_rag_format.jsonl'
BATCH_SIZE  = 250
OUTPUT_DIR  = 'training_batches'
```

---

## Output Files

| File | Format | Purpose |
|------|--------|---------|
| `qa_pairs_incremental_<ts>.jsonl` | JSONL | Real-time QA output, one pair per line |
| `checkpoint_<ts>.json` | JSON | Resume state (page index, counts, elapsed time) |
| `qa_pairs_final.json` | JSON | Consolidated archive with metadata |
| `qa_pairs_openai.jsonl` | JSONL | OpenAI fine-tuning API format (`messages` array) |
| `qa_pairs_huggingface.jsonl` | JSONL | HuggingFace `instruction/input/output` format |
| `qa_pairs_llama.jsonl` | JSONL | Llama chat template tokens format |
| `nrsc_llama_rag_format.jsonl` | JSONL | Llama 3.1 RAG training format |
| `error_log.jsonl` | JSONL | Pages that failed after 3 retries |
| `skipped_pages.jsonl` | JSONL | Pages skipped due to insufficient content |
| `training_batches/batch_XX.jsonl` | JSONL | 250-sample training batches |
| `training_batches/batch_info.json` | JSON | Batch manifest with sample counts |

---

## Dataset Statistics

From the completed run (`stats.txt`):

| Metric | Value |
|--------|-------|
| Model | llama3.1:8b |
| Pages processed | 1,697 |
| Pages skipped (Hindi/insufficient) | 1,208 |
| Total QA pairs generated | 3,197 |
| Successful page generations | 489 |
| Failed generations | 0 |
| Total runtime | 6h 25m 24s |
| Avg question length | 82.6 chars |
| Avg answer length | 226.4 chars |

**Question type distribution:**

| Type | Count | % |
|------|-------|---|
| factual | 1,347 | 42.1% |
| analytical | 700 | 21.9% |
| descriptive | 647 | 20.2% |
| causal | 181 | 5.7% |
| temporal | 133 | 4.2% |
| spatial | 124 | 3.9% |
| contextual | 44 | 1.4% |
| comparative | 16 | 0.5% |

**Difficulty distribution:**

| Level | Count | % |
|-------|-------|---|
| medium | 1,886 | 59.0% |
| easy | 796 | 24.9% |
| hard | 515 | 16.1% |

---

## Fine-tuning Formats

### OpenAI (`qa_pairs_openai.jsonl`)
```json
{
  "messages": [
    { "role": "system", "content": "You are a knowledgeable assistant about NRSC..." },
    { "role": "user", "content": "What is NRSC?" },
    { "role": "assistant", "content": "NRSC is..." }
  ]
}
```

### HuggingFace (`qa_pairs_huggingface.jsonl`)
```json
{
  "instruction": "What is NRSC?",
  "input": "",
  "output": "NRSC is...",
  "metadata": { "question_type": "factual", "difficulty": "medium", "source_url": "..." }
}
```

### Llama (`qa_pairs_llama.jsonl`)
```json
{
  "text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWhat is NRSC?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nNRSC is...<|eot_id|>"
}
```

### Llama RAG (`nrsc_llama_rag_format.jsonl`)
Full RAG format with context injection turn — see [Stage 2](#stage-2--rag-formatting-qa_formatterpy) for the complete template.

---

## Resume & Fault Tolerance

The generator is designed to survive interruptions:

- Every successfully generated page is written to the incremental JSONL file immediately
- A checkpoint JSON is saved after every page with current progress state
- On restart, the script scans `qa_output/` for the latest `checkpoint_*.json` and prompts:
  ```
  Resume from checkpoint? (y/n):
  ```
- Answering `y` skips already-processed pages and continues from where it left off
- Failed pages (after 3 retries) are logged to `error_log.jsonl` and do not block the pipeline

---

## Troubleshooting

**`Cannot connect to Ollama`**
```bash
# Start Ollama server
ollama serve

# In another terminal, verify
ollama list
```

**`Model not found`**
```bash
ollama pull llama3.1:8b
```

**`Input file not found`**
- Update `INPUT_JSON_FILE` in `local_qa_generator.py` to the correct absolute path of your scraped JSON file

**`JSON decode errors in output`**
- These are retried automatically up to 3 times
- Persistent failures are logged in `error_log.jsonl` with the raw LLM response for inspection
- Try lowering `temperature` to `0.3` for more deterministic JSON output

**Generation is slow**
- Llama 3.1:8b requires ~8GB RAM; ensure no other heavy processes are running
- The 0.5s delay between pages (`time.sleep(0.5)`) can be reduced if your hardware handles it
- Consider using `llama3.2:3b` for faster generation at the cost of quality
