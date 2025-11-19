# local_embed.py
from sentence_transformers import SentenceTransformer
import numpy as np

# Load model once
_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def embed_text(text):
    if text is None:
        return []
    m = get_model()
    emb = m.encode([text], convert_to_numpy=True)[0]
    return emb.tolist()
