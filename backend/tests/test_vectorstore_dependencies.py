import unittest
from unittest import mock

import backend.core.retrieval.vectorstore as vectorstore


class VectorStoreDependencyTests(unittest.TestCase):
    def test_vectorstore_init_raises_clear_error_when_chromadb_missing(self):
        with mock.patch.object(vectorstore, "chromadb", None):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                vectorstore.VectorStore("/tmp/vec", "sentence-transformers/all-MiniLM-L6-v2")
        self.assertIn("chromadb", str(ctx.exception).lower())
        self.assertIn("backend/requirements.txt", str(ctx.exception))

    def test_embedder_raises_clear_error_when_embedding_function_missing(self):
        with mock.patch.object(vectorstore, "SentenceTransformerEmbeddingFunction", None):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                vectorstore.NormalizedSentenceTransformerEmbeddingFunction("sentence-transformers/all-MiniLM-L6-v2")
        self.assertIn("chromadb", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
