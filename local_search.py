# local_search.py
# Local nearest-neighbor search helper using scikit-learn.
# - Loads documents with 'ai_embedding' from Mongo
# - Builds a NearestNeighbors index in memory
# - Exposes functions: build_index(), query_nn(query_vec, k)

import threading
import time
import numpy as np
from sklearn.neighbors import NearestNeighbors

# These are set by server when importing
coll = None        # pymongo collection; set by server
logger = None      # optional logger function

# Internal state
_index_lock = threading.Lock()
_nn_model = None
_doc_list = []     # list of documents (dicts)
_emb_array = None  # numpy array of shape (n_docs, dim)
_last_build_time = None
_embedding_dim = None

def set_collection(mongo_collection):
    global coll
    coll = mongo_collection

def set_logger(logfn):
    global logger
    logger = logfn

def _log(*args, **kwargs):
    if logger:
        try:
            logger(*args, **kwargs)
        except Exception:
            pass

def build_index(force=False):
    """
    Load all docs with ai_embedding from Mongo and build a NearestNeighbors index.
    Returns summary dict.
    """
    global _nn_model, _doc_list, _emb_array, _last_build_time, _embedding_dim
    if coll is None:
        raise RuntimeError("Mongo collection not set (call set_collection)")

    with _index_lock:
        # load docs
        cursor = coll.find({"ai_embedding": {"$exists": True}}, {"ai_embedding": 1, "title": 1, "year": 1, "raw_summary": 1})
        docs = list(cursor)
        n = len(docs)
        if n == 0:
            _log("local_search.build_index: no docs with ai_embedding found")
            _nn_model = None
            _doc_list = []
            _emb_array = None
            _last_build_time = time.time()
            return {"ok": False, "msg": "no embeddings", "docs": 0}

        # build numpy array
        try:
            emb_list = [d["ai_embedding"] for d in docs]
            emb_array = np.array(emb_list, dtype=float)
        except Exception as e:
            raise RuntimeError("error building embedding array: " + str(e))

        if emb_array.ndim != 2:
            raise RuntimeError("embeddings array must be 2D, got shape: " + str(emb_array.shape))

        # record dimension
        _embedding_dim = emb_array.shape[1]

        # create NearestNeighbors model
        # use euclidean by default (match Atlas config); you can change metric to 'cosine' if you used cosine.
        model = NearestNeighbors(n_neighbors=min(10, n), metric="euclidean", algorithm="auto")
        model.fit(emb_array)

        # swap into module-level state
        _nn_model = model
        _doc_list = docs
        _emb_array = emb_array
        _last_build_time = time.time()
        _log(f"local_search.build_index: built index for {n} docs dim={_embedding_dim}")
        return {"ok": True, "docs": n, "dim": int(_embedding_dim), "time": _last_build_time}

def query_nn(query_vector, k=10):
    """
    Query the in-memory NN index.
    - query_vector: list or 1D numpy array of length == embedding dim
    - returns list of (doc, distance) tuples, length <= k
    """
    global _nn_model, _doc_list, _emb_array, _embedding_dim
    with _index_lock:
        if _nn_model is None or _doc_list is None:
            return {"ok": False, "msg": "index not built"}

        # convert
        import numpy as np
        qv = np.array(query_vector, dtype=float)
        if qv.ndim != 1:
            qv = qv.ravel()
        if qv.shape[0] != _embedding_dim:
            return {"ok": False, "msg": f"embedding dimension mismatch (expected {_embedding_dim}, got {qv.shape[0]})"}

        k_use = min(k, len(_doc_list))
        distances, indices = _nn_model.kneighbors(qv.reshape(1, -1), n_neighbors=k_use)
        distances = distances[0].tolist()
        indices = indices[0].tolist()

        results = []
        for idx, dist in zip(indices, distances):
            doc = _doc_list[idx].copy()
            # remove heavy embedding from returned doc
            if "ai_embedding" in doc:
                doc.pop("ai_embedding", None)
            # convert _id to str if present
            if "_id" in doc:
                try:
                    doc["_id"] = str(doc["_id"])
                except Exception:
                    pass
            results.append({"doc": doc, "distance": float(dist)})

        return {"ok": True, "results": results, "count": len(results)}

def info():
    with _index_lock:
        return {
            "last_build_time": _last_build_time,
            "docs": len(_doc_list) if _doc_list is not None else 0,
            "dim": int(_embedding_dim) if _embedding_dim is not None else None
        }
