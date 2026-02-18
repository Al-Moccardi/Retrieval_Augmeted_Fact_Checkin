from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_CHROMADB_AVAILABLE = importlib.util.find_spec("chromadb") is not None
if _CHROMADB_AVAILABLE:
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
else:
    chromadb = None
    SentenceTransformerEmbeddingFunction = None


class NormalizedSentenceTransformerEmbeddingFunction:
    """Wrapper che normalizza gli embedding (norma L2 = 1) per stabilità e migliori distanze cosine."""

    def __init__(self, model_name: str):
        if SentenceTransformerEmbeddingFunction is None:
            raise ModuleNotFoundError(
                "Missing optional dependency 'chromadb'. "
                "Install backend dependencies with: pip install -r backend/requirements.txt"
            )
        self.inner = SentenceTransformerEmbeddingFunction(model_name=model_name)

    def __call__(self, input: List[str]) -> List[List[float]]:
        vecs = self.inner(input)
        arr = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
        return arr.tolist()


class VectorStore:
    def __init__(self, persist_dir: str, embedding_model: str, collection_name: Optional[str] = None):
        """Vector store persistente (Chroma) con embedding multilingua.

        Migliorie rispetto al POC originale:
        - embedding normalizzati
        - spazio HNSW impostato a cosine (distanze più stabili e confrontabili)
        - collection versionata (default: case_docs_v2) per evitare collisioni con vecchi indici L2

        Nota: per cross-lingual IT/EN è consigliato un modello SentenceTransformers multilingua,
        es. sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2.
        """
        if chromadb is None:
            raise ModuleNotFoundError(
                "Missing optional dependency 'chromadb'. "
                "Install backend dependencies with: pip install -r backend/requirements.txt"
            )

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)

        self.embedder = NormalizedSentenceTransformerEmbeddingFunction(model_name=embedding_model)

        name = collection_name or os.getenv("CHROMA_COLLECTION", "case_docs_v2")

        # Impostiamo cosine: se la collection esiste già, Chroma ignora metadata e mantiene lo space.
        self.col = self.client.get_or_create_collection(
            name,
            embedding_function=self.embedder,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, ids: List[str], documents: List[str], metadatas: List[Dict[str, Any]]):
        # Chroma richiede liste NON vuote; se non c'e' nulla da inserire facciamo no-op.
        # Questo evita 500 in ingest quando un documento e' troppo corto o non estraibile.
        if not ids or not documents or not metadatas:
            return
        self.col.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def query(self, text: str, where: Dict[str, Any], k: int = 10) -> Dict[str, Any]:
        return self.col.query(
            query_texts=[text],
            where=where,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

    def query_many(self, texts: List[str], where: Dict[str, Any], k: int = 10) -> Dict[str, Any]:
        return self.col.query(
            query_texts=texts,
            where=where,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

    def get(self, ids: List[str]) -> Dict[str, Any]:
        """Recupera documenti/metadati per lista di IDs."""
        if not ids:
            return {"ids": [], "documents": [], "metadatas": []}
        return self.col.get(ids=ids, include=["documents", "metadatas"])

    def get_where(self, where: Dict[str, Any], include: List[str] | None = None) -> Dict[str, Any]:
        """Recupera documenti tramite filtro metadati."""
        return self.col.get(where=where, include=include or ["documents", "metadatas"])

    def delete_where(self, where: Dict[str, Any]) -> None:
        """Elimina documenti tramite filtro metadati (no-op se filtro vuoto)."""
        if not where:
            return
        self.col.delete(where=where)
