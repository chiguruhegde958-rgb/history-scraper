# server_debug.py
# Diagnostic server to confirm routes and basic connectivity.

import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return "Debug server running"

@app.route("/ping")
def ping():
    return jsonify({"ok": True, "msg": "pong"})

# A deterministic test search route that does not use Mongo or embeddings.
@app.route("/search")
def search_test():
    q = request.args.get("q", "")
    # Return a synthetic response so we can confirm connectivity.
    docs = [
        {"title": "Test doc A", "year": 1900, "raw_summary": "This is a test summary A."},
        {"title": "Test doc B", "year": 1901, "raw_summary": "This is a test summary B."}
    ]
    return jsonify({"query": q, "results": docs[:10]})

if __name__ == "__main__":
    # Print registered routes for debugging
    print("Registered routes:")
    for rule in app.url_map.iter_rules():
        print(rule)
    app.run(host="127.0.0.1", port=5001, debug=True)
