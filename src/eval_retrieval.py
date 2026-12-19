"""
Retrieval evaluation for a simple RAG pipeline.

Metrics
- Hit Rate@k : fraction of questions where a correct chunk appears in the top k results
- MRR@k      : mean reciprocal rank of the first correct chunk (1/rank, 0 if missed)

How labeling works
Each question lists one or more short "evidence" phrases copied from the source
document (5-10 words, distinctive). A retrieved chunk counts as correct if it
contains ANY of them (case/whitespace-insensitive). Because labels are text, not
chunk IDs, the same eval set works for every chunk size / overlap you try.

Eval set format (eval_questions.json):
[
  {"question": "What is the attention mechanism?",
   "evidence": ["attention mechanism allows the model to focus"]},
  ...
]

Usage in your notebook:
    from eval_retrieval import load_eval_set, evaluate_retriever, print_report
    eval_set = load_eval_set("eval_questions.json")
    res = evaluate_retriever(rag_retriever, eval_set, k=3)
    print_report(res)
"""
import json
import re
from src.search import RAGSearch
from pathlib import Path
# from eval_retrieval import _norm


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower().strip()


def is_hit(chunk_text: str, evidence: list) -> bool:
    chunk = _norm(chunk_text)
    return any(_norm(e) in chunk for e in evidence)


def load_eval_set(path: str = "./eval_questions.json") -> list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

rag_search = RAGSearch()

def evaluate_retriever( eval_set: list, k: int = 3) -> dict:
    texts = [m.get("text", "") for m in rag_search.vectorstore.metadata if m]
    norm_texts = [_norm(t) for t in texts]
    joined = _norm(" ".join(texts))

    print("chunks:", len(texts), "| longest chunk (chars):", max(len(t) for t in texts))

    for item in eval_set:
        ev = [_norm(e) for e in item["evidence"]]
        in_chunks = [i for i, t in enumerate(norm_texts) if any(e in t for e in ev)]
        if in_chunks:
            status = f"IN CHUNK {in_chunks[:3]}"
        elif any(e in joined for e in ev):
            status = "SPLIT ACROSS CHUNKS"
        else:
            status = "NOT IN CORPUS TEXT"
        print(f"{status:22} | {item['question'][:70]}")

    
    hits, reciprocal_ranks, rows = 0, 0.0, []
    for item in eval_set:
        results = rag_search.only_retrievel(query=item["question"],top_k=k)
        # print(results)
        rank = None
        for i, doc in enumerate(results, start=1):
            if is_hit(doc, item["evidence"]):
                rank = i
                break
        if rank is not None:
            hits += 1
            reciprocal_ranks += 1.0 / rank
        rows.append({"question": item["question"], "rank": rank})

    n = len(eval_set)
    return {
        "k": k,
        "n": n,
        "hit_rate": hits / n if n else 0.0,
        "mrr": reciprocal_ranks / n if n else 0.0,
        "rows": rows,
    }


def print_report(result: dict, show_misses: bool = True) -> None:
    k = result["k"]
    print(f"Questions: {result['n']}")
    print(f"Hit Rate@{k}: {result['hit_rate']:.1%}")
    print(f"MRR@{k}:      {result['mrr']:.3f}")
    if show_misses:
        misses = [r["question"] for r in result["rows"] if r["rank"] is None]
        if misses:
            print(f"\nMissed ({len(misses)}):")
            for q in misses:
                print(f"  - {q}")

if __name__ == "__main__":
    eval_set = load_eval_set(Path(__file__).parent / "eval_questions.json")
    # self.vectorstore = FaissVectorStore("faiss_store")
    res = evaluate_retriever(eval_set, k=3)   # rag_retriever comes from your notebook
    print_report(res)