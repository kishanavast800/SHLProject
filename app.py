import os
import faiss
import pandas as pd
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn

# ---------------- LOAD DATA ----------------
df = pd.read_csv("shl_catalogue_final.csv")

# Load FAISS index
index = faiss.read_index("faiss_index.bin")

# Load embedding model
model = SentenceTransformer("all-mpnet-base-v2")

# ---------------- FASTAPI ----------------
app = FastAPI()

class QueryInput(BaseModel):
    query: str


@app.get("/health")
def health():
    return {"status": "healthy"}


def retrieve_top_k(query, k=10):
    query_embedding = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, k)
    results = df.iloc[indices[0]].copy()

    return results


@app.post("/recommend")
def recommend(input: QueryInput):
    results = retrieve_top_k(input.query, k=10)

    output = []
    for _, row in results.iterrows():
        output.append({
    "name": str(row.get("title", "")),
    "url": str(row.get("url", "")),
    "description": str(row.get("description", "")),
    "test_type": str(row.get("test_type", "")),
    "duration": str(row.get("assessment_length", "")),
    "adaptive_support": "",
    "remote_support": ""
})

    return {"recommended_assessments": output}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)