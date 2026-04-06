from abc import ABC, abstractmethod
from typing import List, Optional

from src.core.types import Chunk
from src.core.trace.trace_context import TraceContext


class BaseTransform(ABC): 
    @abstractmethod
    def transform(
        self,
        chunks: List[Chunk],
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """Transform a list of chunks.
        
        Args:
            chunks: List of chunks to transform
            trace: Optional trace context for observability
            
        Returns:
            List of transformed chunks (same length as input)
            
        Raises:
            ValueError: If input validation fails
        """
        pass
