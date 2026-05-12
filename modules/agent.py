from modules.memory.base import BaseMemory


class Agent:
    """Task-solving agent that composes prompts from task + memory context."""

    def __init__(self, memory: BaseMemory):
        self.memory = memory

    def build_prompt(self, task: dict, context: str) -> str:
        system_msg = "You are a task-solving agent."
        if context:
            system_msg += " You have access to prior context."
        parts = [f"[SYSTEM]: {system_msg}"]
        if context:
            parts.append(f"[CONVERSATION HISTORY]:\n{context}")
        parts.append(f"[CURRENT TASK]:\n{task['prompt']}")
        return "\n\n".join(parts)

    def parse_response(self, raw_response: str) -> dict:
        return {"text": raw_response, "steps_taken": raw_response.count("\n") + 1}

    def run(self, task: dict, llm_call_fn=None) -> dict:
        """Execute one task cycle: retrieve context, build prompt, call LLM,
        update memory, and return parsed response.

        Parameters
        ----------
        task : dict
            The task dict (must contain 'prompt' and 'id').
        llm_call_fn : callable or None
            A function that accepts a prompt string and returns a raw response
            string.  When *None*, a simulated stub response is used.
        """
        context = self.memory.retrieve(task)
        prompt = self.build_prompt(task, context)

        if llm_call_fn is not None:
            raw_response = llm_call_fn(prompt)
        else:
            raw_response = f"Simulated LLM response for {task['id']}"

        response = self.parse_response(raw_response)
        self.memory.update(task, response)
        return response
