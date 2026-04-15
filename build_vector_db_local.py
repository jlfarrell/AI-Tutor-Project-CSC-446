import glob
import json
import os
import time
from typing import Any, Dict, List

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY was not found. Create a .env file with OPENAI_API_KEY=your_key")

BASE_DIR = os.getenv("BASE_DIR", ".")
CHUNKS_DIR = os.getenv("CHUNKS_DIR", os.path.join(BASE_DIR, "processed", "chunks"))
VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", os.path.join(BASE_DIR, "vector_db_openai"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "ai_tutor_course_chunks_openai")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))
FORCE_REBUILD = os.getenv("FORCE_REBUILD", "true").lower() == "true"

os.makedirs(VECTOR_DB_DIR, exist_ok=True)

client = OpenAI(api_key=OPENAI_API_KEY)
chroma_client = chromadb.PersistentClient(path=VECTOR_DB_DIR)

if FORCE_REBUILD:
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"description": "Course chunks indexed with OpenAI embeddings"},
)


def load_all_chunks(chunks_dir: str) -> List[Dict[str, Any]]:
    records = []
    for path in sorted(glob.glob(os.path.join(chunks_dir, "*.jsonl"))):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def normalize_metadata(rec: Dict[str, Any]) -> Dict[str, Any]:
    md = {
        "source_file": str(rec.get("source_file", "")),
        "pdf_path": str(rec.get("pdf_path", "")),
        "source_course": str(rec.get("source_course", "")),
        "unit": str(rec.get("unit", "")),
        "doc_type": str(rec.get("doc_type", "")),
        "chunk_index": int(rec.get("chunk_index", 0)),
        "word_count": int(rec.get("word_count", 0)),
    }
    if "page_start" in rec:
        md["page_start"] = int(rec.get("page_start", 0))
    if "page_end" in rec:
        md["page_end"] = int(rec.get("page_end", 0))
    return md


def embed_texts(texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def main() -> None:
    all_chunks = load_all_chunks(CHUNKS_DIR)
    if not all_chunks:
        raise RuntimeError(f"No chunk files found in {CHUNKS_DIR}")

    print(f"Loaded {len(all_chunks)} chunks from {CHUNKS_DIR}")

    for start in tqdm(range(0, len(all_chunks), BATCH_SIZE), desc="Indexing"):
        batch = all_chunks[start:start + BATCH_SIZE]
        ids = [rec["chunk_id"] for rec in batch]
        docs = [rec["text"] for rec in batch]
        metas = [normalize_metadata(rec) for rec in batch]
        embeddings = embed_texts(docs)
        collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
        time.sleep(1)

    print("Done.")
    print("Collection count:", collection.count())
    print(f"Vector DB saved in: {VECTOR_DB_DIR}")


if __name__ == "__main__":
    main()
