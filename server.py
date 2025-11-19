# server.py
# Flask backend for vector-search over MongoDB Atlas (Flex)
# - /search supports GET (query param q) and POST (json {"q": "..."})
# - Tries multiple Atlas $search pipeline shapes (knnBeta top-level, knn top-level, compound->must knn)
# - Use LOCAL_EMBED_API or OPENAI_API_KEY or deterministic fallback embedding
# - Serves index.html and static files from project root
#
# Requirements:
# pip install flask flask-cors pymongo python-dotenv requests openai
# (openai only needed if you want OpenAI embeddings)

import os
import time
import json
import hashlib
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from pymongo import MongoClient
import requests

# ---- Robust .env loader (safe in all contexts) ----
def load_dotenv_safe(dotenv_path=".env"):
    if not os.path.exists(dotenv_path):
        return
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            # don't overwrite existing env vars
            if key not in os.environ:
                os.environ[key] = val

load_dotenv_safe()

# ---------- Config (from env or defaults) ----------
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "history_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "events")
LOCAL_EMBED_API = os.getenv("LOCAL_EMBED_API")   # e.g. "http://localhost:5000/embeddings"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "text-embedding-3-small")
VECTOR_FIELD = os.getenv("VECTOR_FIELD", "ai_embedding")
K = int(os.getenv("K_NEIGHBORS", "10"))
FALLBACK_DIM = int(os.getenv("FALLBACK_DIM", "1536"))
# ---------------------------------------------------

if not MONGO_URI:
    raise SystemExit("MONGO_URI is not set in environment or .env — please set it before running server.py")

# Mongo client
client = MongoClient(MONGO_URI)
coll = client[DB_NAME][COLLECTION_NAME]

app = Flask(__name__, static_folder=".", static_url_path="/")
CORS(app)

# ---------------- Embedding helpers ----------------
def embed_with_local(text):
    if not LOCAL_EMBED_API:
        raise RuntimeError("LOCAL_EMBED_API not configured")
    payload = {"input": text}
    r = requests.post(LOCAL_EMBED_API, json=payload, timeout=30)
    r.raise_for_status()
    j = r.json()
    # common shapes
    if isinstance(j, dict):
        if "embedding" in j and isinstance(j["embedding"], list):
            return j["embedding"]
        if "data" in j and isinstance(j["data"], list) and isinstance(j["data"][0].get("embedding"), list):
            return j["data"][0]["embedding"]
        if "result" in j and isinstance(j["result"], list):
            return j["result"]
    raise ValueError("Unrecognized local embedder response shape: " + str(j))

def embed_with_openai(text):
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not configured")
    import openai
    openai.api_key = OPENAI_API_KEY
    resp = openai.Embedding.create(input=text, model=OPENAI_MODEL)
    return resp["data"][0]["embedding"]

def deterministic_fallback_embedding(text, dim=FALLBACK_DIM):
    # Deterministic pseudo-embedding for local testing (not semantic).
    h = hashlib.sha256(text.encode("utf-8")).digest()
    out = []
    i = 0
    while len(out) < dim:
        b = h[i % len(h)]
        out.append((b - 128) / 128.0)
        i += 1
    return out[:dim]

def embed_text(text):
    text = (text or "").strip()
    if text == "":
        return []
    if LOCAL_EMBED_API:
        try:
            return embed_with_local(text)
        except Exception as e:
            # bubble up with context
            raise RuntimeError(f"local_embed_failed: {e}")
    if OPENAI_API_KEY:
        try:
            return embed_with_openai(text)
        except Exception as e:
            raise RuntimeError(f"openai_embed_failed: {e}")
    # fallback
    return deterministic_fallback_embedding(text, dim=FALLBACK_DIM)

# ------------- Vector-search pipeline variants -------------
def vector_search_pipeline_variants(query_vector, k=10, vector_path=VECTOR_FIELD):
    """
    Return a list of candidate aggregation pipelines to try in order:
      1) Top-level knnBeta (newer Atlas)
      2) Top-level knn (older naming)
      3) compound.must -> knn (fallback)
    """
    p_knnBeta_top = [
        {"$search": {"knnBeta": {"path": vector_path, "vector": query_vector, "k": k}}},
        {"$project": {"title": 1, "year":1, "event_date":1, "raw_summary":1, "ai_abstract":1, "score": {"$meta": "searchScore"}}},
        {"$limit": k}
    ]

    p_knn_top = [
        {"$search": {"knn": {"path": vector_path, "vector": query_vector, "k": k}}},
        {"$project": {"title": 1, "year":1, "event_date":1, "raw_summary":1, "ai_abstract":1, "score": {"$meta": "searchScore"}}},
        {"$limit": k}
    ]

    p_knn_compound = [
        {"$search": {"compound": {"must": [{"knn": {"path": vector_path, "vector": query_vector, "k": k}}]}}},
        {"$project": {"title": 1, "year":1, "event_date":1, "raw_summary":1, "ai_abstract":1, "score": {"$meta": "searchScore"}}},
        {"$limit": k}
    ]

    return [p_knnBeta_top, p_knn_top, p_knn_compound]

# ---------------- Routes ----------------
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/debug-search", methods=["GET"])
def debug_search():
    q = request.args.get("q", "")
    return jsonify({"ok": True, "msg": "debug search working", "query": q})

@app.route("/search", methods=["GET", "POST", "OPTIONS"])
def search():
    """
    GET: /search?q=your+query
    POST: /search with JSON {"q": "..."}
    """
    try:
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            q = body.get("q", "")
        else:
            q = request.args.get("q", "")

        if not q:
            return jsonify({"error": "query missing (provide q param or JSON {\"q\":...})"}), 400

        # create embedding
        try:
            q_vec = embed_text(q)
        except Exception as e:
            return jsonify({"error": "embedding_failed", "details": str(e)}), 500

        if not q_vec:
            return jsonify({"error": "empty_embedding"}), 500

        # try pipelines in order
        candidate_pipelines = vector_search_pipeline_variants(q_vec, k=K, vector_path=VECTOR_FIELD)
        docs = None
        errors = []
        for p in candidate_pipelines:
            try:
                docs = list(coll.aggregate(p))
                break
            except Exception as e:
                errors.append(str(e))

        if docs is None:
            return jsonify({"error": "vector_search_failed", "details": errors}), 500

        # normalize docs
        for d in docs:
            if "_id" in d:
                d["_id"] = str(d["_id"])
            if "score" in d:
                try:
                    d["score"] = float(d["score"])
                except Exception:
                    pass

        return jsonify({"query": q, "results": docs}), 200

    except Exception:
        traceback_str = traceback.format_exc()
        return jsonify({"error": "internal_error", "trace": traceback_str}), 500

# Serve static files (so index.html and assets in project root will be served)
@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(".", path)

# Utility: print routes on startup
def _print_routes():
    print("Registered routes:")
    for rule in app.url_map.iter_rules():
        print(rule, "methods=", sorted(rule.methods))

if __name__ == "__main__":
    _print_routes()
    # bind explicitly to localhost
    app.run(host="127.0.0.1", port=5001, debug=True)
