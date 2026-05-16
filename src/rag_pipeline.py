import os
from dotenv import load_dotenv
from src.llm_client import LocalLLMClient

load_dotenv()


class RAGPipeline:

    def __init__(self, retriever, llm_config=None):

        self.retriever = retriever

        if llm_config is None:
            llm_config = {
                "base_url": os.getenv("LLM_BASE_URL", "http://172.16.1.106:8080"),
                "model":    os.getenv("LLM_MODEL",    "llama3.1:8b-instruct-q4_K_M"),
                "api_key":  os.getenv("LLM_API_KEY",  "a52127809bbf661be650abf98f4160b7143810210d750394")
            }

        self.llm = LocalLLMClient(
            base_url=llm_config["base_url"],
            model=llm_config["model"],
            api_key=llm_config.get("api_key", ""),
            timeout=60
        )

        print("✓ RAG Pipeline Ready")

    # -------------------------
    # CONTEXT BUILDER
    # -------------------------
    def build_context(self, docs):

        if not docs:
            return "No context found."

        context = []

        for i, doc in enumerate(docs[:2]):
            text  = doc.get("content", "").strip()
            score = doc.get("score", 0)
            text  = text[:300]
            context.append(f"[Source {i+1} | Score: {score:.3f}]\n{text}")

        return "\n\n".join(context)[:800]

    # -------------------------
    # PROMPT BUILDER
    # -------------------------
    def build_prompt(self, query, context):
        return f"""You are Trace9 AI Assistant. Answer the question directly and confidently using the context below. Do NOT say "based on the context" or "according to the context". Just answer.

CONTEXT:
{context}

QUESTION: {query}

Answer in 2-4 sentences:"""

    # -------------------------
    # MAIN FUNCTION
    # -------------------------
    def generate_response(self, query, top_k=5):

        print(f"\n🔍 Query: {query}")

        docs = self.retriever.retrieve(query, top_k)

        if not docs:
            print("⚠️ No docs retrieved")
            return {
                "query":   query,
                "answer":  "No relevant information found.",
                "context": "",
                "docs":    [],
                "sources": []
            }

        context  = self.build_context(docs)
        prompt   = self.build_prompt(query, context)
        response = self.llm.generate(prompt, temperature=0.2, max_tokens=100)

        sources = []
        for i, doc in enumerate(docs[:2]):
            sources.append({
                "id":      i + 1,
                "score":   round(doc.get("score", 0), 3),
                "preview": doc.get("content", "")[:100]
            })
            print(f"  📄 Source {i+1} | Score: {sources[i]['score']} | {sources[i]['preview'][:50]}...")

        print("✓ Response generated")

        return {
            "query":   query,
            "answer":  response,
            "context": context,
            "docs":    docs,
            "sources": sources
        }