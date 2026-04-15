import os
from typing import Any, Dict, List, Optional

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY was not found. Create a .env file with OPENAI_API_KEY=your_key")

VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "./vector_db_openai")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "ai_tutor_course_chunks_openai")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

_openai_client = OpenAI(api_key=OPENAI_API_KEY)
_chroma_client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
_collection = _chroma_client.get_collection(COLLECTION_NAME)


def retrieve(query: str, top_k: int = 4, where: Optional[dict] = None) -> Dict[str, Any]:
    query_embedding = _openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query
    ).data[0].embedding

    return _collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where
    )


def format_retrieved_context(results: Dict[str, Any], max_chars_per_chunk: int = 1800) -> str:
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    blocks: List[str] = []
    for idx, (chunk_id, doc, meta) in enumerate(zip(ids, docs, metas), start=1):
        source_file = meta.get("source_file", "unknown")
        unit = meta.get("unit", "unknown")
        doc_type = meta.get("doc_type", "unknown")
        page_start = meta.get("page_start")
        page_end = meta.get("page_end")

        page_text = ""
        if page_start is not None or page_end is not None:
            page_text = f" | pages: {page_start}-{page_end}"

        trimmed = doc[:max_chars_per_chunk].strip()
        blocks.append(
            f"[Retrieved Source {idx}]\n"
            f"Chunk ID: {chunk_id}\n"
            f"Source File: {source_file} | Unit: {unit} | Type: {doc_type}{page_text}\n"
            f"Content:\n{trimmed}"
        )

    return "\n\n".join(blocks).strip()


def extract_sources(results: Dict[str, Any]) -> List[str]:
    metas = results.get("metadatas", [[]])[0]
    seen = set()
    lines: List[str] = []

    for meta in metas:
        source_file = meta.get("source_file", "unknown")
        unit = meta.get("unit", "unknown")
        doc_type = meta.get("doc_type", "unknown")
        page_start = meta.get("page_start")
        page_end = meta.get("page_end")

        page_text = ""
        if page_start is not None or page_end is not None:
            page_text = f", pages {page_start}-{page_end}"

        line = f"{source_file} ({unit}, {doc_type}{page_text})"
        if line not in seen:
            seen.add(line)
            lines.append(line)

    return lines
