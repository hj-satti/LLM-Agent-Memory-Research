MEMORY_TYPES = ["no_memory", "chat_history", "structured"]
TASK_LEVELS = ["simple", "medium", "complex"]
RUNS_PER_COND = 15

CONDITION_MATRIX = [(m, t) for m in MEMORY_TYPES for t in TASK_LEVELS]
