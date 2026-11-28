# Multimodal RAG Application

A FastAPI, LangChain, ChromaDB, HuggingFace, Groq, and CrossEncoder retrieval application for interacting with uploaded PDF, CSV, text, audio, and video content.

## Measured Evaluation Result

Two independent experiments were completed against the paper **“Attention Is All You Need”**.

### Retrieval quality

The initial ChromaDB similarity search was evaluated on 16 manually labelled questions at **K = 3, 5, and 10**.

| K | Precision | Recall | F1 | Hit Rate | MRR | NDCG | Avg. distance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 41.67% | 56.35% | 45.01% | 87.50% | 78.13% | 61.43% | 0.4600 |
| 5 | 30.00% | 62.50% | 38.27% | 87.50% | 78.13% | 62.85% | 0.4954 |
| 10 | 18.13% | 73.33% | 27.94% | 93.75% | 78.75% | 67.45% | 0.5502 |

**Precision drops as K grows because the denominator expands**, while recall and NDCG improve. K = 5 is the production retrieval target before reranking.

### Answer clarity

A measured baseline-vs-RAG answer-quality run used the 16 reference answers, the existing Groq model, and the existing production retrieval/reranking/generation pipeline.

| Metric | Baseline | RAG | Change |
|---|---:|---:|---:|
| Average answer clarity | 85.94 / 100 | 86.88 / 100 | **+0.94 points** |
| Relative improvement | — | — | **+1.09%** |


The raw per-question baseline answers, RAG answers, judge reasons, and scores are available in `rag_evaluation/results/answer_quality_details_baseline_rag.csv`.

## Evaluation Methodology

- 16 questions cover the motivation, architecture, attention formulas, regularization, optimizer, benchmark scores, complexity, and parallelization in the research paper.
- Ground truth was assigned manually and stored independently from retrieved results.
- Retrieval uses only `similarity_search_with_score()`.
- Reranking and LLM generation are not used by the retrieval metrics.
- The answer-quality comparison uses the existing production `retrieve_chunks`, `rerank_chunks`, and `generate_answer` functions.
- Retrieval distance is reported as a diagnostic, not as a relevance score.

## Project Structure

```text
.
├── main.py                         # FastAPI application and routes
├── utility.py                      # Loading, chunking, indexing, retrieval, reranking, generation
├── manual_eval.py                  # Retrieval experiment runner
├── rag_evaluation/
│   ├── build_dataset.py            # Builds the separate evaluation database
│   ├── answer_quality_eval.py      # Baseline-vs-RAG clarity experiment
│   ├── retrieval_metrics.py        # Precision, Recall, F1, Hit Rate, RR/MRR, DCG/NDCG
│   ├── test_retrieval_metrics.py   # Metric unit tests
│   ├── questions.json              # Manually labelled evaluation dataset
│   ├── eval_db/                    # Separate local evaluation ChromaDB
│   └── results/
│       ├── chunk_catalog.csv
│       ├── retrieval_evaluation_k*_baseline.csv
│       ├── retrieval_summary_k*_baseline.csv
│       └── answer_quality_*_baseline_rag.csv
├── templates/
├── static/
├── uploads/
├── chroma_db/
└── src/
```

Source code is kept in the existing application entry points for backward compatibility with FastAPI and imports. `src/` contains a small compatibility package for GitHub-oriented source organization and should not replace the existing entry points.

## Setup

Create and activate a Python environment, then install the project dependencies:

```bash
pip install python-dotenv fastapi uvicorn
pip install langchain langchain-community langchain-chroma langchain-core langchain-text-splitters
pip install langchain-huggingface langchain-groq sentence-transformers
pip install chromadb pypdf pandas
```

Add credentials to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Do not commit `.env` or credential files.

## Run the application

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000`.

## Build the evaluation database

The evaluation database is isolated from `chroma_db` and is not rebuilt by `manual_eval.py`.

```bash
python rag_evaluation/build_dataset.py
```

This indexes the PDF with:

- embedding model: `BAAI/bge-small-en-v1.5`
- chunk size: `1000`
- chunk overlap: `200`
- evaluation collection: `attention_paper_eval`
- database: `rag_evaluation/eval_db`

## Add relevance labels

1. Open `rag_evaluation/results/chunk_catalog.csv`.
2. Review the `chunk_id`, `page`, `filename`, and complete `content`.
3. Add verified IDs to `relevant_chunk_ids` in `rag_evaluation/questions.json`.

Example:

```json
{
  "question_id": "q05",
  "relevant_chunk_ids": ["attention_all_you_need_chunk_0013"]
}
```

Labels must remain independent of retrieval output. Empty labels cause that question to be skipped.

## Run retrieval evaluation

```bash
python manual_eval.py --k 3 --experiment-id baseline
python manual_eval.py --k 5 --experiment-id baseline
python manual_eval.py --k 10 --experiment-id baseline
```

This creates:

- `retrieval_evaluation_k*_baseline.csv` — complete per-question data
- `retrieval_summary_k*_baseline.csv` — aggregate metrics

## Run answer-quality evaluation

Requires `GROQ_API_KEY`:

```bash
python rag_evaluation/answer_quality_eval.py --experiment-id baseline_rag
```

This creates:

- `answer_quality_details_baseline_rag.csv`
- `answer_quality_summary_baseline_rag.csv`

## Run tests and syntax validation

```bash
python -m unittest rag_evaluation/test_retrieval_metrics.py
python -m compileall -q main.py utility.py manual_eval.py rag_evaluation
```

## CSV Output Reference

- `chunk_catalog.csv`: `chunk_id`, page, filename, complete chunk text.
- `retrieval_evaluation_k*.csv`: question, reference answer, labels, retrieved IDs/text, similarity distances, and per-question metrics.
- `retrieval_summary_k*.csv`: evaluated/skipped counts and averages for all retrieval metrics.
- `answer_quality_details_*.csv`: baseline and RAG answers with judge scores and reasons.
- `answer_quality_summary_*.csv`: aggregate baseline, RAG, absolute, and relative clarity scores.

## Reproducibility notes

- Keep the embedding model and chunk configuration unchanged when comparing K values.
- Do not rebuild the production `chroma_db` when running evaluation scripts.
- Do not commit secrets or generated vector databases.
- The answer judge is an LLM-based 0–100 evaluator, so repeatability depends on the model and configuration; raw per-question output should be reported with aggregate results.
