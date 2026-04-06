from __future__ import annotations

import os
from typing import Any, List, Optional

from src.libs.embedding.base_embedding import BaseEmbedding


class AzureEmbeddingError(RuntimeError):
    """Raised when Azure OpenAI Embeddings API call fails."""


class AzureEmbedding(BaseEmbedding):
    
    DEFAULT_API_VERSION = "2024-02-01"
    
    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        api_version: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        # Azure uses 'deployment_name' instead of 'model'
        # Try settings.embedding.deployment_name first, fallback to model
        self.deployment_name = (
            getattr(settings.embedding, 'deployment_name', None) or 
            settings.embedding.model
        )
        
        # Extract optional dimensions setting
        self.dimensions = getattr(settings.embedding, 'dimensions', None)
        
        # API key: explicit parameter > settings.yaml > env var (fallback for backward compatibility)
        self.api_key = (
            api_key or 
            getattr(settings.embedding, 'api_key', None) or
            os.environ.get("AZURE_OPENAI_API_KEY") or
            os.environ.get("OPENAI_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Azure OpenAI API key not provided. Configure 'api_key' in settings.yaml, "
                "set AZURE_OPENAI_API_KEY environment variable, or pass api_key parameter."
            )
        
        # Azure endpoint: explicit parameter > settings.yaml > env var (fallback)
        self.azure_endpoint = (
            azure_endpoint or
            getattr(settings.embedding, 'azure_endpoint', None) or
            os.environ.get("AZURE_OPENAI_ENDPOINT")
        )
        if not self.azure_endpoint:
            raise ValueError(
                "Azure OpenAI endpoint not provided. Configure 'azure_endpoint' in settings.yaml, "
                "set AZURE_OPENAI_ENDPOINT environment variable, or pass azure_endpoint parameter."
            )
        
        # API version: explicit > settings > default
        self.api_version = (
            api_version or
            getattr(settings.embedding, 'api_version', None) or
            self.DEFAULT_API_VERSION
        )
        
        # Store any additional kwargs for future use
        self._extra_config = kwargs
    
    def embed(
        self,
        texts: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[List[float]]:
        # Validate input
        self.validate_texts(texts)
        
        # Import Azure OpenAI client (lazy import to avoid dependency at module level)
        try:
            from openai import AzureOpenAI
        except ImportError as e:
            raise RuntimeError(
                "OpenAI Python package not installed. "
                "Install with: pip install openai"
            ) from e
        
        # Initialize Azure OpenAI client
        client = AzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.azure_endpoint,
            api_version=self.api_version,
        )
        
        # Prepare API call parameters
        # Azure uses 'model' parameter but expects deployment name
        api_params = {
            "input": texts,
            "model": self.deployment_name,
        }
        
        # Add dimensions if specified (only for text-embedding-3-* models)
        # text-embedding-ada-002 does NOT support dimensions parameter
        dimensions = kwargs.get("dimensions", self.dimensions)
        if dimensions is not None and "text-embedding-3" in self.deployment_name.lower():
            api_params["dimensions"] = dimensions
        
        # Call Azure OpenAI API
        try:
            response = client.embeddings.create(**api_params)
        except Exception as e:
            raise AzureEmbeddingError(
                f"Azure OpenAI Embeddings API call failed: {e}"
            ) from e
        
        # Extract embeddings from response
        # Response format is identical to OpenAI
        try:
            embeddings = [item.embedding for item in response.data]
        except (AttributeError, KeyError) as e:
            raise AzureEmbeddingError(
                f"Failed to parse Azure OpenAI Embeddings API response: {e}"
            ) from e
        
        # Verify output matches input length
        if len(embeddings) != len(texts):
            raise AzureEmbeddingError(
                f"Output length mismatch: expected {len(texts)}, got {len(embeddings)}"
            )
        
        return embeddings
    
    def get_dimension(self) -> Optional[int]:
        # If dimensions explicitly configured, return it
        if self.dimensions is not None:
            return self.dimensions
        
        # Common Azure deployment defaults
        # Note: deployment names are user-defined, but often follow these patterns
        deployment_dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        
        # Try exact match first
        if self.deployment_name in deployment_dimensions:
            return deployment_dimensions[self.deployment_name]
        
        # Check for partial matches (e.g., "my-embedding-3-large-prod" contains "embedding-3-large")
        # Try longer patterns first to avoid false matches
        for model_key in sorted(deployment_dimensions.keys(), key=len, reverse=True):
            if model_key in self.deployment_name:
                return deployment_dimensions[model_key]
        
        # Cannot determine dimension
        return None
