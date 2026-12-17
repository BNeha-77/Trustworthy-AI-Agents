
import json
from pathlib import Path

import faiss
import numpy as np

from core.embeddings import EmbeddingModel


class ResearchVectorDatabase:

    def __init__(self, storage_dir="vector_store"):

        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.storage_dir / "research.index"
        self.metadata_path = self.storage_dir / "metadata.json"

        self.embedding_model = EmbeddingModel()

        self.index = None
        self.metadata = []

    def build(self, chunks):

        if not chunks:
            raise ValueError("No research passages provided.")

        texts = [chunk["text"] for chunk in chunks]

        vectors = self.embedding_model.encode(texts)

        vectors = np.asarray(vectors, dtype="float32")

        dimension = vectors.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(vectors)

        self.metadata = chunks

        faiss.write_index(
            self.index,
            str(self.index_path)
        )

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.metadata,
                file,
                ensure_ascii=False,
                indent=2
            )

        print("Research database created successfully.")
        print("Total passages indexed:", len(chunks))

    def load(self):

        if not self.index_path.exists():
            raise FileNotFoundError(
                "Vector database not found. Build it first."
            )

        self.index = faiss.read_index(
            str(self.index_path)
        )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

    def search(self, question, top_k=5):

        if self.index is None:
            self.load()

        query_vector = self.embedding_model.encode(
            [question]
        )

        query_vector = np.asarray(
            query_vector,
            dtype="float32"
        )

        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_vector,
            top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            result = self.metadata[idx].copy()

            result["similarity"] = float(score)

            results.append(result)

        return results
