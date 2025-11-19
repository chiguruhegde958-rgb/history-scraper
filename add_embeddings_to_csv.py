import argparse
import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd

def compute_embeddings(model_name, texts, batch_size=64):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        emb = model.encode(batch, show_progress_bar=True, convert_to_numpy=True)
        emb = emb.astype(float)
        embeddings.extend(emb.tolist())
    return embeddings

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--output", "-o", required=True)
    p.add_argument("--model", default="all-MiniLM-L6-v2")
    p.add_argument("--batch", "-b", type=int, default=64)
    args = p.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise SystemExit(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)

    if "ai_abstract" not in df.columns:
        raise SystemExit("CSV must contain column: ai_abstract")

    if "ai_embedding" not in df.columns:
        df["ai_embedding"] = None

    # rows that need embeddings
    to_embed_idx = []
    texts = []

    for idx, val in df["ai_abstract"].items():
        if pd.isna(val) or str(val).strip() == "":
            continue

        if df.at[idx, "ai_embedding"] is not None and str(df.at[idx, "ai_embedding"]).strip() != "":
            continue

        to_embed_idx.append(idx)
        texts.append(str(val))

    print(f"Total rows: {len(df)}, need embeddings: {len(texts)}")

    if len(texts) == 0:
        print("Nothing to embed, writing copy and exiting.")
        df.to_csv(output_path, index=False)
        return

    print("Loading embedding model:", args.model)
    embeddings = compute_embeddings(args.model, texts, args.batch)

    for idx, emb in zip(to_embed_idx, embeddings):
        df.at[idx, "ai_embedding"] = json.dumps(emb)

    df.to_csv(output_path, index=False)
    print("DONE! Saved:", output_path)


if __name__ == "__main__":
    main()
