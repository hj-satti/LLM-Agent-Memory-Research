from collections import deque

from modules.memory.base import BaseMemory


class ChatHistoryMemory(BaseMemory):
    """Sliding-window chat history memory using a bounded deque.

    Maintains the most recent *window_size* conversational turns (each turn
    produces one user + one assistant entry, so the deque capacity is
    ``window_size * 2``).
    """

    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.buffer: deque = deque(maxlen=window_size * 2)

    def retrieve(self, task: dict) -> str:
        if not self.buffer:
            return ""
        history_lines = []
        for entry in self.buffer:
            role = entry["role"].upper()
            history_lines.append(f"[{role}]: {entry['content']}")
        return "\n".join(history_lines)

    def update(self, task: dict, response: dict) -> None:
        self.buffer.append({"role": "user", "content": task["prompt"]})
        self.buffer.append({"role": "assistant", "content": response["text"]})

    def reset(self) -> None:
        self.buffer.clear()
