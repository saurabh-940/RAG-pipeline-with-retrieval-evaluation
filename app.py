from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

if __name__ == "__main__":
    
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store_cs500_ov100",chunk_size=500,chunk_overlap=100)
    store.build_from_documents(docs)
    store.load()
    # print(store.query("What is RAG-Token Model", top_k=3))
    # rag_search = RAGSearch()
    # query = "Long-form generation tasks"
    # summary = rag_search.search_and_summarize(query, top_k=3)
    # print("Summary:", summary)

    