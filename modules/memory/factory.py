from .base import BaseMemory
from .no_memory import NoMemory
from .chat_history import ChatHistoryMemory
from .structured import StructuredMemory


class MemoryFactory:
    """Factory for creating memory instances by type string."""

    @staticmethod
    def create(memory_type: str, config: dict = None) -> BaseMemory:
        if config is None:
            config = {}

        if memory_type == "no_memory":
            return NoMemory()
        elif memory_type == "chat_history":
            window = config.get("memory", {}).get("chat_history_window_size", 5)
            return ChatHistoryMemory(window_size=window)
        elif memory_type == "structured":
            return StructuredMemory()
        else:
            raise ValueError(f"Unknown memory type: {memory_type}")
