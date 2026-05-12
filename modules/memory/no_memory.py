from modules.memory.base import BaseMemory


class NoMemory(BaseMemory):
    """Stateless baseline — no memory is retained between tasks."""

    def __init__(self):
        pass

    def retrieve(self, task: dict) -> str:
        return ""

    def update(self, task: dict, response: dict) -> None:
        pass

    def reset(self) -> None:
        pass
