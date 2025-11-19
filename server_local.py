# server_local.py
# Flask server that uses local nearest neighbors for vector search (works on Flex/M0).
# Save as server_local.py and run: python3 server_local.py

import os
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from pymongo import MongoClient
import numpy as np

# local search helper
import local_search

# ---- load .env safe ----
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
            if key not in os.environ:
                os.environ[key] = val

load_dotenv_safe()

# Config
MONGO_URI = os.environ.get("MONGO_URI")
DB_NAME = os.environ.get("DB_NAME", "history_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "events")
LOCAL_EMBED_API = os.environ.get("LOCAL_EMBED_API")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "text-embedding-3-small")
VECTOR_FIELD = os.environ.get("VECTOR_FIELD", "ai_embedding")
K = int(os.environ.get("K_NEIGHBORS", "10"))

if not MONGO_URI:
    raise SystemExit("Please set MONGO_URI in environment or .env")

# Mongo
client = MongoClient(MONGO_URI)
coll = client[DB_NAME][COLLECTION_NAME]

# Wire local_search to collection
local_search.set_collection(coll)
local_search.set_logger(print)

# Flask app
app = Flask(__name__, static_folder=".", static_url_path="/")
CORS(app)

# Embedding helpers (same logic as earlier)
def deterministic_fallback_embedding(text, dim=384):
    import hashlib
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
        import requests
        try:
            r = requests.post(LOCAL_EMBED_API, json={"input": text}, timeout=30)
            r.raise_for_status()
            j = r.json()
            if isinstance(j, dict) and "embedding" in j:
                return j["embedding"]
            if isinstance(j, dict) and "data" in j and isinstance(j["data"], list):
                return j["data"][0]["embedding"]
        except Exception as e:
            print("local embed failed:", e)
    if OPENAI_API_KEY:
        try:
            import openai
            openai.api_key = OPENAI_API_KEY
            resp = openai.Embedding.create(input=text, model=OPENAI_MODEL)
            return resp["data"][0]["embedding"]
        except Exception as e:
            print("openai embed failed:", e)
    # fallback
    return deterministic_fallback_embedding(text, dim=384)

# API endpoints

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/rebuild_index", methods=["POST"])
def rebuild_index():
    """
    Manually trigger rebuild of local NN index.
    Returns JSON with summary.
    """
    try:
        res = local_search.build_index(force=True)
        return jsonify({"ok": True, "summary": res})
    except Exception as e:
        tb = traceback.format_exc()
        return jsonify({"ok": False, "error": str(e), "trace": tb}), 500

@app.route("/index_status", methods=["GET"])
def index_status():
    return jsonify(local_search.info())

@app.route("/search", methods=["GET", "POST"])
def search():
    try:
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            q = body.get("q", "")
        else:
            q = request.args.get("q", "")

        if not q:
            return jsonify({"error": "query missing (provide q param or JSON {\"q\":...})"}), 400

        q_vec = embed_text(q)
        if not q_vec:
            return jsonify({"error": "empty embedding"}), 500

        # Try local NN index
        nn_res = local_search.query_nn(q_vec, k=K)
        if not nn_res.get("ok"):
            # If index not built, try to build it once then query
            b = local_search.build_index()
            if not b.get("ok"):
                return jsonify({"error": "index_build_failed", "build_summary": b}), 500
            nn_res = local_search.query_nn(q_vec, k=K)
            if not nn_res.get("ok"):
                return jsonify({"error": "local_nn_failed", "details": nn_res}), 500

        # Prepare results: return doc + distance
        out = []
        for item in nn_res["results"]:
            doc = item["doc"]
            doc["score_distance"] = item["distance"]
            out.append(doc)

        return jsonify({"query": q, "results": out}), 200

    except Exception:
        return jsonify({"error": "internal_error", "trace": traceback.format_exc()}), 500

# debug route
@app.route("/debug-rebuild", methods=["GET"])
def debug_rebuild():
    try:
        r = local_search.build_index()
        return jsonify({"ok": True, "summary": r})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# static serve
@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(".", path)

def _print_routes():
    print("Registered routes:")
    for rule in app.url_map.iter_rules():
        print(rule)

if __name__ == "__main__":
    _print_routes()
    print("Use /rebuild_index to build local index. Example: curl -X POST http://127.0.0.1:5001/rebuild_index")
    app.run(host="127.0.0.1", port=5001, debug=True)
