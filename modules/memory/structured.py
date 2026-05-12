import json

from modules.memory.base import BaseMemory


class StructuredMemory(BaseMemory):
    """Structured key-value memory store backed by a plain Python dict.

    Retrieval strategy (ordered by priority):
    1. Exact key match — if the current task ID has been seen before.
    2. Keyword overlap — any stored key that appears (case-insensitive)
       in the current prompt.
    3. Recency fallback — the three most recently stored entries.
    """

    def __init__(self):
        self.store: dict[str, dict] = {}
        self.run_index: int = 0

    def update(self, task: dict, response: dict) -> None:
        key = task["id"]
        self.store[key] = {
            "key": key,
            "value": response["text"],
            "task_level": task["level"],
            "timestamp": self.run_index,
            "task_id": task["id"],
        }
        self.run_index += 1

    def retrieve(self, task: dict) -> str:
        if not self.store:
            return ""

        matches = []

        # Priority 1: exact key match
        if task["id"] in self.store:
            matches.append(self.store[task["id"]])

        # Priority 2: keyword overlap
        prompt_lower = task["prompt"].lower()
        for key, entry in self.store.items():
            if key.lower() in prompt_lower and entry not in matches:
                matches.append(entry)

        # Priority 3: recency fallback
        if not matches:
            recent = sorted(
                self.store.values(), key=lambda x: x["timestamp"], reverse=True
            )[:3]
            matches = recent

        lines = []
        for entry in matches:
            lines.append(f"[MEMORY KEY: {entry['key']}]\n{entry['value']}")
        return "\n\n".join(lines)

    def reset(self) -> None:
        self.store.clear()
        self.run_index = 0
