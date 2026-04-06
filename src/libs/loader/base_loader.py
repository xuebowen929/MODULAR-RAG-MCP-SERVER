from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from src.core.types import Document


class BaseLoader(ABC):
    
    @abstractmethod
    def load(self, file_path: str | Path) -> Document:
        pass
    
    @staticmethod
    def _validate_file(file_path: str | Path) -> Path:
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")
        return path
