"""
TRACE9 RAG WEB APPLICATION
Flask backend — HTML served from templates/index.html
"""

import os
import glob
import time
import json
import threading
import secrets
import webbrowser

# ---------------------------------------------------
# OFFLINE MODE
# ---------------------------------------------------
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"]       = "1"

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from dotenv import load_dotenv

from src.data_loader  import DataLoader
from src.embeddings   import EmbeddingsGenerator
from src.vector_store import FAISSVectorStore
from src.retriever    import Retriever
from src.rag_pipeline import RAGPipeline


# ---------------------------------------------------
# FLASK APP
# ---------------------------------------------------

app = Flask("trace9_rag")
app.secret_key = secrets.token_hex(16)


# ---------------------------------------------------
# GLOBALS
# ---------------------------------------------------

rag_pipeline = None

initialization_status = {
    "initialized": False,
    "error":       None,
    "chunks":      0,
    "vectors":     0,
    "model":       ""
}


# ---------------------------------------------------
# RELEVANCE SCORE
# ---------------------------------------------------

def compute_relevance(doc):
    try:
        score = (
            doc.get("score")
            or doc.get("distance")
            or doc.get("similarity")
        )
        if score is None:
            return 0
        score = float(score)
        if 0 <= score <= 1:
            relevance = score * 100
        else:
            relevance = (1 / (1 + score)) * 100
        return round(max(0, min(100, relevance)), 2)
    except:
        return 0


# ---------------------------------------------------
# FIND DATA FILE
# ---------------------------------------------------
# NAYA (JSON wala) — yeh replace karo
def find_data_file():
    exact = "data/iota_solutions_rag_corpus.json"
    if os.path.exists(exact):
        return exact
    matches = glob.glob("**/iota_solutions_rag_corpus.json", recursive=True)
    if matches:
        return matches[0]
    matches = glob.glob("data/*.json")
    if matches:
        return matches[0]
    return None


# ---------------------------------------------------
# INITIALIZE RAG
# ---------------------------------------------------

def initialize_rag_system():

    global rag_pipeline, initialization_status

    try:
        print("\n🔄 Initializing RAG system in background...")

        load_dotenv()

        llm_config = {
            "base_url": os.getenv("LLM_BASE_URL", "http://172.16.1.106:8080"),
            "api_key":  os.getenv("LLM_API_KEY",  ""),
            "model":    os.getenv("LLM_MODEL",     "llama3.1:8b-instruct-q4_K_M")
        }

        if not llm_config["api_key"]:
            raise ValueError("LLM_API_KEY missing in .env")

        initialization_status["model"] = llm_config["model"]

        data_file = find_data_file()
        if not data_file:
            raise ValueError("Knowledge base file not found.")

        print(f"📄 Using file: {data_file}")

        loader    = DataLoader(data_file)
        documents = loader.process()

        if not documents:
            raise ValueError("No documents loaded")

        initialization_status["chunks"] = len(documents)
        print(f"📂 Loaded {len(documents)} chunks")

        emb_gen    = EmbeddingsGenerator()
        texts      = [d["content"] for d in documents]
        embeddings = emb_gen.generate_embeddings(texts)
        print(f"🔢 Generated {len(embeddings)} embeddings")

        vector_store = FAISSVectorStore(embedding_dim=embeddings.shape[1])
        vector_store.add_documents(documents, embeddings)
        initialization_status["vectors"] = vector_store.get_stats()["total_vectors"]
        print("✅ Vector store ready")

        retriever    = Retriever(vector_store, emb_gen)
        rag_pipeline = RAGPipeline(retriever, llm_config)

        initialization_status["initialized"] = True
        initialization_status["error"]       = None

        print("\n" + "=" * 55)
        print("  ✅ SYSTEM READY — open your browser now:")
        print("  👉  http://127.0.0.1:5000")
        print("=" * 55 + "\n")

        threading.Timer(
            1.0,
            lambda: webbrowser.open("http://127.0.0.1:5000")
        ).start()

    except Exception as e:
        import traceback
        traceback.print_exc()
        initialization_status["initialized"] = False
        initialization_status["error"]       = str(e)
        print(f"\n❌ Error: {e}")


# ---------------------------------------------------
# BACKGROUND THREAD
# ---------------------------------------------------

def start_background_init():
    threading.Thread(target=initialize_rag_system, daemon=True).start()


# ---------------------------------------------------
# ROUTES
# ---------------------------------------------------

@app.route("/")
def home():
    from flask import make_response
    resp = make_response(render_template(
        "index.html",
        initialized = initialization_status["initialized"],
        chunks      = initialization_status["chunks"],
        vectors     = initialization_status["vectors"],
        model       = initialization_status["model"],
        error       = initialization_status["error"] or ""
    ))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    resp.headers["Pragma"]        = "no-cache"
    return resp


# ---------------------------------------------------
# /ask — normal (timing only)
# ---------------------------------------------------

@app.route("/ask", methods=["POST"])
def ask_question():
    global rag_pipeline
    try:
        if not initialization_status["initialized"]:
            return jsonify({"success": False, "error": "System still initializing. Please wait..."}), 503

        data     = request.get_json()
        question = data.get("question", "").strip()

        if not question:
            return jsonify({"success": False, "error": "Question cannot be empty"})

        total_start = time.time()

        print(f"\n{'='*55}")
        print(f"🔍 Query: {question}")
        print(f"{'='*55}")

        t1      = time.time()
        docs    = rag_pipeline.retriever.retrieve(question, top_k=3)
        t1_time = time.time() - t1
        print(f"✅ [STEP 1] Embedding + Retrieval  : {t1_time:.3f}s  ({len(docs)} docs found)")

        t2      = time.time()
        context = rag_pipeline.build_context(docs)
        t2_time = time.time() - t2
        print(f"✅ [STEP 2] Context Build           : {t2_time:.3f}s  ({len(context)} chars)")

        t3      = time.time()
        prompt  = rag_pipeline.build_prompt(question, context)
        t3_time = time.time() - t3
        print(f"✅ [STEP 3] Prompt Build            : {t3_time:.3f}s  ({len(prompt)} chars)")

        t4      = time.time()
        answer  = rag_pipeline.llm.generate(prompt, temperature=0.1, max_tokens=100)
        t4_time = time.time() - t4
        print(f"✅ [STEP 4] LLM Generation         : {t4_time:.3f}s  ← main bottleneck")

        t5      = time.time()
        sources = []
        for i, doc in enumerate(docs[:2], start=1):
            sources.append({
                "id":        i,
                "content":   doc.get("content", "")[:150] + "...",
                "relevance": f"{round(doc.get('score', 0) * 100, 1)}%"
            })
        t5_time = time.time() - t5
        print(f"✅ [STEP 5] Sources Build           : {t5_time:.3f}s")

        total_time = time.time() - total_start
        print(f"{'='*55}")
        print(f"⚡ TOTAL TIME                      : {total_time:.3f}s")
        print(f"   • Embedding  : {t1_time:.3f}s  ({round(t1_time/total_time*100)}%)")
        print(f"   • Context    : {t2_time:.3f}s  ({round(t2_time/total_time*100)}%)")
        print(f"   • Prompt     : {t3_time:.3f}s  ({round(t3_time/total_time*100)}%)")
        print(f"   • LLM        : {t4_time:.3f}s  ({round(t4_time/total_time*100)}%)")
        print(f"   • Sources    : {t5_time:.3f}s  ({round(t5_time/total_time*100)}%)")
        print(f"{'='*55}\n")

        return jsonify({
            "success":  True,
            "question": question,
            "answer":   answer,
            "sources":  sources,
            "timing": {
                "embedding": round(t1_time, 3),
                "context":   round(t2_time, 3),
                "prompt":    round(t3_time, 3),
                "llm":       round(t4_time, 3),
                "sources":   round(t5_time, 3),
                "total":     round(total_time, 3)
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


# ---------------------------------------------------
# /ask/stream — word by word streaming ← naya
# ---------------------------------------------------

@app.route("/ask/stream", methods=["POST"])
def ask_stream():
    global rag_pipeline

    data     = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Empty question"}), 400

    if not initialization_status["initialized"]:
        return jsonify({"error": "Still initializing"}), 503

    def generate():
        total_start = time.time()

        def send(event, payload):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"

        # STEP 1: Embedding
        yield send("step", {"step": 1, "label": "Embedding + Retrieval", "status": "running"})
        t1      = time.time()
        
        docs    = rag_pipeline.retriever.retrieve(question, top_k=3)
        t1_time = round(time.time() - t1, 3)
        print(f"✅ [STEP 1] Embedding + Retrieval  : {t1_time}s")
        yield send("step", {"step": 1, "label": "Embedding + Retrieval", "status": "done", "time": t1_time, "detail": f"{len(docs)} docs"})

        # STEP 2: Context
        yield send("step", {"step": 2, "label": "Context Build", "status": "running"})
        t2      = time.time()
        context = rag_pipeline.build_context(docs)
        t2_time = round(time.time() - t2, 3)
        print(f"✅ [STEP 2] Context Build           : {t2_time}s")
        yield send("step", {"step": 2, "label": "Context Build", "status": "done", "time": t2_time, "detail": f"{len(context)} chars"})

        # STEP 3: Prompt
        yield send("step", {"step": 3, "label": "Prompt Build", "status": "running"})
        t3      = time.time()
        prompt  = rag_pipeline.build_prompt(question, context)
        t3_time = round(time.time() - t3, 3)
        print(f"✅ [STEP 3] Prompt Build            : {t3_time}s")
        yield send("step", {"step": 3, "label": "Prompt Build", "status": "done", "time": t3_time, "detail": f"{len(prompt)} chars"})

        # STEP 4: LLM streaming word by word
        yield send("step", {"step": 4, "label": "LLM Generating Answer", "status": "running"})
        t4          = time.time()
        full_answer = ""

        for token in rag_pipeline.llm.generate_stream(prompt, temperature=0.1, max_tokens=80):
            full_answer += token
            yield send("token", {"token": token})  # ✅ har token frontend ko bhejo

        t4_time = round(time.time() - t4, 3)
        print(f"✅ [STEP 4] LLM Generation         : {t4_time}s")
        yield send("step", {"step": 4, "label": "LLM Generating Answer", "status": "done", "time": t4_time, "detail": "streaming complete"})

        # STEP 5: Sources
        yield send("step", {"step": 5, "label": "Sources Build", "status": "running"})
        t5      = time.time()
        sources = []
        for i, doc in enumerate(docs[:2], start=1):
            sources.append({
                "id":        i,
                "content":   doc.get("content", "")[:150] + "...",
                "relevance": f"{round(doc.get('score', 0) * 100, 1)}%"
            })
        t5_time = round(time.time() - t5, 3)
        print(f"✅ [STEP 5] Sources Build           : {t5_time}s")
        yield send("step", {"step": 5, "label": "Sources Build", "status": "done", "time": t5_time, "detail": f"{len(sources)} sources"})

        # FINAL
        total_time = round(time.time() - total_start, 3)
        print(f"⚡ TOTAL: {total_time}s")
        yield send("result", {
            "answer":  full_answer,
            "sources": sources,
            "timing": {
                "embedding": t1_time,
                "context":   t2_time,
                "prompt":    t3_time,
                "llm":       t4_time,
                "sources":   t5_time,
                "total":     total_time
            }
        })

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# ---------------------------------------------------
# /health
# ---------------------------------------------------

@app.route("/health")
def health():
    from flask import make_response
    resp = make_response(jsonify({
        "status":      "ready" if initialization_status["initialized"] else "initializing",
        "initialized": initialization_status["initialized"],
        "chunks":      initialization_status["chunks"],
        "vectors":     initialization_status["vectors"],
        "model":       initialization_status["model"],
        "error":       initialization_status["error"]
    }))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


# ---------------------------------------------------
# MAIN
# ---------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("       TRACE9 RAG WEB APPLICATION")
    print("=" * 55)
    print("⏳ Initializing... browser opens when ready.")
    print("⏹️  CTRL+C to stop\n")

    start_background_init()

    app.run(
        debug=False,
        host="0.0.0.0",
        port=5000,
        use_reloader=False
    )