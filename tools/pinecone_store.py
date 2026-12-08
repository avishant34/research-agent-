"""
Production Pinecone vector store integration.

Features:
- Upsert documents with metadata
- Hybrid-aware dense retrieval
- Namespace support (private vs public)
- Graceful fallback when key/index missing
"""

from __future__ import annotations
import hashlib
import time
from typing import List, Dict, Any, Optional
from datetime import datetime

from config.settings import settings


class PineconeStore:
    def __init__(self):
        self.pc = None
        self.index = None
        self._ready = False
        self._init()

    def _init(self):
        if not settings.pinecone_api_key:
            return
        try:
            from pinecone import Pinecone, ServerlessSpec
            self.pc = Pinecone(api_key=settings.pinecone_api_key)
            index_name = settings.pinecone_index

            # Create index if it does not exist
            existing = [i.name for i in self.pc.list_indexes()]
            if index_name not in existing:
                print(f"[pinecone] Creating index '{index_name}' ...")
                self.pc.create_index(
                    name=index_name,
                    dimension=1536,  # text-embedding-3-small
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )
                # Wait until ready
                for _ in range(30):
                    desc = self.pc.describe_index(index_name)
                    if desc.status.get("ready"):
                        break
                    time.sleep(2)

            self.index = self.pc.Index(index_name)
            self._ready = True
            print(f"[pinecone] Connected to index '{index_name}'")
        except Exception as e:
            print(f"[pinecone] Init failed: {e}")
            self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready and self.index is not None

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Embed texts using OpenAI. Falls back to zero vectors if no key."""
        if not settings.openai_api_key:
            # Deterministic fake embedding for offline demo
            return [
                [((hashlib.md5((t + str(i)).encode()).digest()[0] / 255.0) - 0.5) for i in range(1536)]
                for t in texts
            ]
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.openai_api_key)
            resp = client.embeddings.create(
                model=settings.embedding_model,
                input=texts,
            )
            return [item.embedding for item in resp.data]
        except Exception as e:
            print(f"[pinecone] Embedding failed: {e}")
            return [[0.0] * 1536 for _ in texts]

    def upsert_documents(
        self,
        docs: List[Dict[str, Any]],
        namespace: str = "public",
    ) -> int:
        """
        Upsert a list of documents.
        Each doc needs: id, title, url, content, (optional) date, credibility, source_type, is_private
        """
        if not self.ready or not docs:
            return 0

        texts = [f"{d.get('title', '')}\n{d.get('content', '')}" for d in docs]
        vectors = self._embed(texts)

        records = []
        for doc, vec in zip(docs, vectors):
            meta = {
                "title": str(doc.get("title", ""))[:500],
                "url": str(doc.get("url", ""))[:500],
                "content": str(doc.get("content", ""))[:3000],
                "date": str(doc.get("date") or ""),
                "credibility": float(doc.get("credibility", 0.5)),
                "source_type": str(doc.get("source_type", "web")),
                "is_private": bool(doc.get("is_private", False)),
            }
            records.append({
                "id": str(doc["id"]),
                "values": vec,
                "metadata": meta,
            })

        # Batch upsert (Pinecone limit ~100)
        batch_size = 50
        total = 0
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            self.index.upsert(vectors=batch, namespace=namespace)
            total += len(batch)
        return total

    def query(
        self,
        query: str,
        top_k: int = 8,
        namespace: str = "public",
        filter: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """Dense similarity search. Returns normalized doc dicts."""
        if not self.ready:
            return []

        q_vec = self._embed([query])[0]
        try:
            resp = self.index.query(
                vector=q_vec,
                top_k=top_k,
                namespace=namespace,
                include_metadata=True,
                filter=filter,
            )
        except Exception as e:
            print(f"[pinecone] Query failed: {e}")
            return []

        results = []
        for match in resp.get("matches", []) or resp.matches:
            meta = match.get("metadata") or match.metadata or {}
            score = float(match.get("score") or match.score or 0.0)
            results.append({
                "id": match.get("id") or match.id,
                "title": meta.get("title", ""),
                "url": meta.get("url", ""),
                "date": meta.get("date") or None,
                "content": meta.get("content", ""),
                "source_type": meta.get("source_type", "web"),
                "credibility": float(meta.get("credibility", 0.5)),
                "is_private": bool(meta.get("is_private", False)),
                "retrieval_score": score,
                "retrieved_at": datetime.utcnow().isoformat(),
                "backend": "pinecone",
            })
        return results

    def query_private_and_public(self, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        """Search both private and public namespaces, private first."""
        private = self.query(query, top_k=top_k, namespace="private")
        public = self.query(query, top_k=top_k, namespace="public")
        # Prefer private
        seen = set()
        merged = []
        for d in private + public:
            if d["id"] not in seen:
                seen.add(d["id"])
                merged.append(d)
        return merged[: top_k * 2]


# Singleton
_store: Optional[PineconeStore] = None


def get_pinecone_store() -> PineconeStore:
    global _store
    if _store is None:
        _store = PineconeStore()
    return _store


def seed_pinecone_from_local():
    """
    One-time helper: push the built-in PRIVATE_KB + PUBLIC_SEED into Pinecone.
    Call from CLI or admin endpoint.
    """
    from tools.retrieval import PRIVATE_KB, PUBLIC_SEED

    store = get_pinecone_store()
    if not store.ready:
        print("[pinecone] Not ready — set PINECONE_API_KEY and ensure index exists")
        return {"private": 0, "public": 0}

    n_priv = store.upsert_documents(PRIVATE_KB, namespace="private")
    n_pub = store.upsert_documents(PUBLIC_SEED, namespace="public")
    print(f"[pinecone] Seeded private={n_priv}, public={n_pub}")
    return {"private": n_priv, "public": n_pub}
