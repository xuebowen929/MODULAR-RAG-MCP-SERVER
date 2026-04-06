from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.libs.splitter.base_splitter import BaseSplitter

if TYPE_CHECKING:
    from src.core.settings import Settings


def _register_builtin_providers() -> None:
    # Import here to avoid circular imports and handle missing dependencies gracefully
    try:
        from src.libs.splitter.recursive_splitter import RecursiveSplitter
        SplitterFactory.register_provider("recursive", RecursiveSplitter)
    except ImportError:
        pass  # RecursiveSplitter not available (missing langchain dependency)


class SplitterFactory:
    _PROVIDERS: dict[str, type[BaseSplitter]] = {}
    
    @classmethod
    def register_provider(cls, name: str, provider_class: type[BaseSplitter]) -> None:
        if not issubclass(provider_class, BaseSplitter):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseSplitter"
            )
        cls._PROVIDERS[name.lower()] = provider_class
    
    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseSplitter:
        try:
            ingestion_settings = settings.ingestion
            if ingestion_settings is None:
                raise AttributeError("settings.ingestion is None")
            provider_name = ingestion_settings.splitter.lower()
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.ingestion.splitter. "
                "Please ensure 'ingestion.splitter' is specified in settings.yaml"
            ) from e
        
        provider_class = cls._PROVIDERS.get(provider_name)
        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS.keys())) if cls._PROVIDERS else "none"
            raise ValueError(
                f"Unsupported Splitter provider: '{provider_name}'. "
                f"Available providers: {available}. "
                "Provider implementations will be added in task B7.5."
            )
        
        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate Splitter provider '{provider_name}': {e}"
            ) from e
    
    @classmethod
    def list_providers(cls) -> list[str]:
        return sorted(cls._PROVIDERS.keys())


# Auto-register built-in providers when module is imported
_register_builtin_providers()