import hashlib
from typing import List, Dict, Any, Optional

from src.core.types import Chunk
from src.core.settings import Settings
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


class VectorUpserter:
    """
    Example:
        >>> upserter = VectorUpserter(settings)
        >>> chunks = [
        ...     Chunk(id="temp1", text="Hello world", metadata={"source_path": "doc.pdf", "chunk_index": 0}),
        ...     Chunk(id="temp2", text="Python rocks", metadata={"source_path": "doc.pdf", "chunk_index": 1})
        ... ]
        >>> vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        >>> upserter.upsert(chunks, vectors)
        >>> # Chunks written with stable IDs like: "a1b2c3d4_0000_e5f6g7h8"
    """
    
    def __init__(self, settings: Settings, collection_name: Optional[str] = None):
        self.settings = settings
        kwargs = {}
        if collection_name:
            kwargs['collection_name'] = collection_name
        self.vector_store = VectorStoreFactory.create(settings, **kwargs)
    
    def upsert(
        self,
        chunks: List[Chunk],
        vectors: List[List[float]],
        trace: Optional[Any] = None,
    ) -> List[str]:
        # Validate input lengths match
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match vector count ({len(vectors)})"
            )
        
        if not chunks:
            raise ValueError("Cannot upsert empty chunks list")
        
        # Generate stable chunk IDs and build records
        records = []
        chunk_ids = []
        
        for chunk, vector in zip(chunks, vectors):
            # Generate deterministic chunk ID
            chunk_id = self._generate_chunk_id(chunk)
            chunk_ids.append(chunk_id)
            
            # Build storage record
            record = {
                "id": chunk_id,
                "vector": vector,
                "metadata": {
                    **chunk.metadata,  # Preserve all original metadata
                    "text": chunk.text,  # Store text for retrieval
                    "chunk_id": chunk_id,  # Redundant but useful for queries
                },
            }
            records.append(record)
        
        # Perform idempotent upsert
        try:
            self.vector_store.upsert(records, trace=trace)
        except Exception as e:
            raise RuntimeError(
                f"Vector store upsert failed: {str(e)}"
            ) from e
        
        return chunk_ids
    
    def _generate_chunk_id(self, chunk: Chunk) -> str:
        # Validate required metadata
        if "source_path" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'source_path'")
        if "chunk_index" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'chunk_index'")
        
        source_path = chunk.metadata["source_path"]
        chunk_index = chunk.metadata["chunk_index"]
        
        # Compute stable hashes
        source_hash = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:8]
        content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:8]
        
        # Format: {source_hash}_{index:04d}_{content_hash}
        chunk_id = f"{source_hash}_{chunk_index:04d}_{content_hash}"
        
        return chunk_id
    
    def upsert_batch(
        self,
        batches: List[tuple[List[Chunk], List[List[float]]]],
        trace: Optional[Any] = None,
    ) -> List[str]:
        # Flatten all batches
        all_chunks = []
        all_vectors = []
        
        for chunks, vectors in batches:
            all_chunks.extend(chunks)
            all_vectors.extend(vectors)
        
        # Single upsert operation
        return self.upsert(all_chunks, all_vectors, trace=trace)
