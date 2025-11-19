# load_and_embed.py
"""
Load CSV, generate embeddings for ai_abstract, upsert into MongoDB.
Uses OpenAI v1+ API (or local embedder or deterministic fallback).
"""
import os
import time
import hashlib
from dotenv import load_dotenv
import pandas as pd
from pymongo import MongoClient
from tqdm import tqdm
import requests
from local_embed import embed_text as local_embed_text  
from local_embed import embed_text as local_embed



load_dotenv(dotenv_path="./.env")

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "history_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "events")

# Embedding configs
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "text-embedding-3-small")
LOCAL_EMBED_API = os.getenv("LOCAL_EMBED_API")  # e.g., http://localhost:5000/embeddings

if not MONGO_URI:
    raise SystemExit("MONGO_URI is not set in .env")

client = MongoClient(MONGO_URI)
coll = client[DB_NAME][COLLECTION_NAME]

def embed_with_local(text):
    r = requests.post(LOCAL_EMBED_API, json={"input": text}, timeout=60)
    r.raise_for_status()
    j = r.json()
    # Accept common shapes
    if isinstance(j, dict):
        if "embedding" in j:
            return j["embedding"]
        if "data" in j and isinstance(j["data"], list) and "embedding" in j["data"][0]:
            return j["data"][0]["embedding"]
        if "result" in j:
            return j["result"]
    raise ValueError("Could not parse local embed response: " + str(j))

def embed_with_openai(text):
    """
    New OpenAI v1 usage. Returns a Python list of floats.
    """
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    # call embeddings endpoint
    resp = client.embeddings.create(model=os.getenv("OPENAI_MODEL", OPENAI_MODEL), input=text)
    # resp.data is a list; each item has .embedding
    return resp.data[0].embedding

def deterministic_embedding(text, dim=64):
    # deterministic pseudo-embedding for testing (not semantic)
    h = hashlib.sha256(text.encode("utf-8")).digest()
    vec = [((b - 128) / 128.0) for b in h[:dim]]
    return vec


def generate_embedding(text):
    text = (text or "").strip()
    if not text:
        return []

    # If OPENAI_API_KEY is set -> try OpenAI first
    if OPENAI_API_KEY:
        try:
            return embed_with_openai(text)
        except Exception as e:
            print("OpenAI failed:", e)

    # Otherwise use local embeddings (sentence-transformers)
    try:
        return local_embed(text)
    except Exception as e:
        print("Local embedding failed:", e)

    # Final fallback
    return deterministic_embedding(text, dim=64)


def main():
    csv_path = "history_events.csv"
    if not os.path.exists(csv_path):
        csv_path = "history_events_sample.csv"
        if not os.path.exists(csv_path):
            raise SystemExit("No CSV found (history_events.csv or history_events_sample.csv)")

    df = pd.read_csv(csv_path)
    # ensure ai_abstract exists
    if "ai_abstract" not in df.columns:
        df["ai_abstract"] = df.get("raw_summary", "").astype(str).apply(lambda s: s.split(". ")[0] if isinstance(s, str) else "")

    print("Rows to process:", len(df))
    # Optional: detect embedding dim by embedding first short sample if using OpenAI/local
    detected_dim = None
    if OPENAI_API_KEY or LOCAL_EMBED_API:
        sample_text = df.iloc[0]["ai_abstract"] if len(df) > 0 else "test"
        try:
            sample_emb = generate_embedding(str(sample_text))
            detected_dim = len(sample_emb)
            print("Detected embedding dimension:", detected_dim)
        except Exception as e:
            print("Warning: failed to detect embedding dimension:", e)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Embedding & upsert"):
        doc = {
            "title": row.get("title", ""),
            "year": int(row.get("year")) if pd.notna(row.get("year")) else None,
            "event_date": row.get("event_date", ""),
            "location": row.get("location", ""),
            "country": row.get("country", ""),
            "period_era": row.get("period_era", ""),
            "people_involved": row.get("people_involved", ""),
            "source_name": row.get("source_name", ""),
            "source_url": row.get("source_url", ""),
            "raw_summary": row.get("raw_summary", ""),
            "ai_abstract": row.get("ai_abstract", "")
        }

        # generate embedding (with retry)
        emb = []
        try:
            emb = generate_embedding(str(doc["ai_abstract"]))
            # convert to plain python list (in case library returns numpy)
            emb = [float(x) for x in emb]
        except Exception as e:
            print("Embedding error:", e)
            # fallback deterministic
            emb = deterministic_embedding(doc.get("ai_abstract",""), dim=detected_dim or 64)

        doc["ai_embedding"] = emb

        # upsert - use source_url + raw_summary as uniqueness proxy
        filter_q = {"source_url": doc["source_url"], "raw_summary": doc["raw_summary"]}
        coll.update_one(filter_q, {"$set": doc}, upsert=True)

        # polite tiny sleep to avoid bursting API
        time.sleep(0.02)

    print("Done. Documents in collection:", coll.count_documents({}))

if __name__ == "__main__":
    main()
