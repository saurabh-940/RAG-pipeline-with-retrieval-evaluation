import os
from typing import List, Any
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "gemini-3.5-flash-lite"):
        self.vectorstore = FaissVectorStore(persist_dir)
        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        google_api_key=""
        self.llm = ChatGoogleGenerativeAI(google_api_key=google_api_key, model=llm_model)
        print(f"[INFO] Gemini LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        response = self.llm.invoke([prompt])
        return response.text
    
    def only_retrievel(self,query:str,top_k:int=3)->List[Any]:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        # context = "\n\n".join(texts)
        return texts


# Example usage
# if __name__ == "__main__":
#     rag_search = RAGSearch()
#     query = "What problem with standard RAG does Self-RAG try to fix?"
#     summary = rag_search.only_retrievel(query, top_k=3)
#     print("Summary:", summary)
#     print(len(summary))