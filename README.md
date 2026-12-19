# RAG Pipeline with Retrieval Evaluation

A retrieval-augmented generation (RAG) pipeline over research papers, with a small evaluation harness that measures how well the retriever finds the passages that answer a question.

The pipeline indexes two papers, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (Lewis et al.) and *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* (Asai et al.), and answers questions about them with Google Gemini.

## What this project does

1. **Loads and chunks PDFs** with LangChain's `RecursiveCharacterTextSplitter`.
2. **Embeds chunks** with `all-MiniLM-L6-v2` (Sentence-Transformers) and stores them in a **FAISS** index (`IndexFlatL2`).
3. **Retrieves** the top-k chunks for a query and passes them to **Gemini** (through LangChain) to generate an answer.
4. **Evaluates retrieval** on a hand-labeled question set, reporting Hit Rate@k and MRR, and compares chunk size and overlap settings.

## Project structure

```
.
├── app.py                  # entry point for the RAG pipeline
├── chunk_sweep.py          # chunk size / overlap experiment
├── eval_questions.json     # hand-labeled evaluation questions
├── src/
│   ├── search.py           # RAGSearch: retrieval + answer generation
│   └── eval_retrieval.py   # Hit Rate@k and MRR evaluation
├── notebook/
│   └── pdfloader.ipynb     # PDF loading experiments
└── README.md
```

## Setup

**Requirements:** Python 3.10+ and a Google Gemini API key.

```bash
git clone https://github.com/saurabh-940/RAG-pipeline-with-retrieval-evaluation.git
cd RAG-pipeline-with-retrieval-evaluation
uv sync
```

Create a `.env` file in the project root (it is git-ignored):

```
GOOGLE_API_KEY=your_key_here
```

Put the PDFs you want to index in the data folder used by `app.py`, then run:

```bash
python app.py
```

## Evaluation

The evaluation measures **retrieval only**: whether the passage that contains the answer is among the top-k retrieved chunks. The LLM is not involved, so retrieval problems and generation problems can be told apart.

### Question set

`eval_questions.json` holds 23 questions over the two papers (11 on Self-RAG, 12 on RAG). Each question has:

- `question`: the query sent to the retriever
- `evidence`: one or more short phrases copied from the paper that contain the answer
- `paper`: which paper it comes from
- `type`: `literal` (reuses the paper's wording) or `paraphrased` (asks the same thing in different words)

### How a hit is decided

A retrieved chunk counts as correct if it contains any of the question's evidence phrases (case- and whitespace-insensitive). Because labels are text rather than chunk IDs, the same question set works for every chunking configuration.

### Metrics

| Metric | Meaning |
|---|---|
| Hit Rate@k | Fraction of questions where a correct chunk appears in the top k |
| MRR | Mean of 1/rank of the first correct chunk (0 if none in the top k) |

### Run the evaluation

```bash
python -m src.eval_retrieval
```

### Chunk size and overlap experiment

`chunk_sweep.py` builds a fresh FAISS store for each `(chunk_size, chunk_overlap)` setting, evaluates it at k = 1, 3 and 5, and writes the table to `chunk_sweep_results.csv`.

```bash
python chunk_sweep.py
```

Settings are defined in the `CONFIGS` list at the top of the file. The table has two hit-rate columns per k:

- **HR@k**: over all questions
- **HR@k (answerable)**: only over questions whose evidence phrase still appears whole inside at least one chunk under that setting. Small chunks can split a phrase across two chunks, which would otherwise look like a retrieval failure when it is a labeling artifact.

### Limitations

- The question set is small (23 questions), so a difference of one or two questions between settings is within noise.
- Matching is exact text, not meaning. A chunk that explains the same idea in different words is counted as a miss.
- Evidence phrases come from the papers' published text and may need adjusting to match how a given PDF extracts to text.

## Tech stack

Python, LangChain, Sentence-Transformers (`all-MiniLM-L6-v2`), FAISS, Google Gemini, PyPDF-based loaders

## Acknowledgements

The base RAG pipeline follows Krish Naik's [RAG tutorial](https://youtu.be/o126p1QN_RI) and his [RAG-Tutorials repository](https://github.com/krishnaik06/RAG-Tutorials). The evaluation harness, question set, and chunking experiment are original additions in this repository.
