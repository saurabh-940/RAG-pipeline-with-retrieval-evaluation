"""
Chunk-size / overlap sweep for the FAISS RAG store.

Run from the main project folder:   py chunk_sweep.py

For each (chunk_size, chunk_overlap) it builds a fresh vector store, runs every
question in eval_questions.json, and reports Hit Rate@k and MRR@k.

"answerable" = questions whose evidence phrase still appears whole inside at
least one chunk under that setting. Small chunks can cut a phrase in half; a
miss on such a question is a labeling artifact, not a retrieval failure, so the
table shows hit rate over all questions AND over answerable questions.
"""
import contextlib
import csv
import io
from pathlib import Path

from src.eval_retrieval import load_eval_set, is_hit, _norm
from src.data_loader import load_all_documents

# TODO 1: change this import to the file where FaissVectorStore is defined
from src.vectorstore import FaissVectorStore


# TODO 2: load your raw documents the same way RAGSearch / app.py does
# (the list of LangChain Documents for your two papers, before chunking)
# def load_documents():
#     raise NotImplementedError("return the list of Documents for your 2 papers")


CONFIGS = [(300, 60), (500, 100), (700, 140), (1000, 200)]  # (chunk_size, chunk_overlap)
K_VALUES = (1, 3, 5)
HERE = Path(__file__).parent


def find_eval_file():
    for p in (HERE / "eval_questions.json", HERE / "src" / "eval_questions.json"):
        if p.exists():
            return p
    raise FileNotFoundError("eval_questions.json not found in main folder or src/")


def quiet(fn, *args, **kwargs):
    """Run fn while swallowing its [INFO] prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def evaluate_store(store, eval_set, k_values):
    norm_texts = [_norm(m["text"]) for m in store.metadata if m]
    answerable = sum(
        any(_norm(e) in t for t in norm_texts for e in item["evidence"])
        for item in eval_set
    )

    out = {}
    for k in k_values:
        hits, rr = 0, 0.0
        for item in eval_set:
            res = quiet(store.query, item["question"], k)
            rank = next(
                (
                    i
                    for i, r in enumerate(res, start=1)
                    if r["metadata"] and is_hit(r["metadata"]["text"], item["evidence"])
                ),
                None,
            )
            if rank is not None:
                hits += 1
                rr += 1.0 / rank
        n = len(eval_set)
        out[k] = {
            "hit_rate": hits / n,
            "hit_rate_answerable": hits / answerable if answerable else 0.0,
            "mrr": rr / n,
        }
    return len(norm_texts), answerable, out


def main():
    eval_set = load_eval_set(str(find_eval_file()))
    documents = load_all_documents("data")
    n = len(eval_set)
    rows = []

    for cs, ov in CONFIGS:
        store = quiet(
            FaissVectorStore,
            persist_dir=f"faiss_store_cs{cs}_ov{ov}",
            chunk_size=cs,
            chunk_overlap=ov,
        )
        quiet(store.build_from_documents, documents)
        n_chunks, answerable, res = evaluate_store(store, eval_set, K_VALUES)
        row = {
            "chunk_size": cs,
            "overlap": ov,
            "chunks": n_chunks,
            "answerable": f"{answerable}/{n}",
        }
        for k in K_VALUES:
            row[f"HR@{k}"] = f"{res[k]['hit_rate']:.0%}"
            row[f"HR@{k} (answerable)"] = f"{res[k]['hit_rate_answerable']:.0%}"
        row["MRR@3"] = f"{res[3]['mrr']:.3f}" if 3 in res else ""
        rows.append(row)
        print(f"done: chunk_size={cs}, overlap={ov}")

    print(f"\nembedding model max_seq_length: {store.model.max_seq_length} tokens")
    print()
    header = list(rows[0].keys())
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(str(r[h]) for h in header))

    with open("chunk_sweep_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    print("\nSaved chunk_sweep_results.csv")


if __name__ == "__main__":
    main()
