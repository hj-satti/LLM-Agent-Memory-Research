from abc import ABC, abstractmethod


class BaseMemory(ABC):
    """Abstract base class for all memory mechanisms in agentic systems."""

    @abstractmethod
    def retrieve(self, task: dict) -> str:
        """Return context string to inject into prompt."""
        pass

    @abstractmethod
    def update(self, task: dict, response: dict) -> None:
        """Store result of current task-response pair."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored state. Called between experimental runs."""
        pass
