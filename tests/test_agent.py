import unittest
from modules.agent import Agent
from modules.memory.factory import MemoryFactory

class TestAgent(unittest.TestCase):
    def test_build_prompt(self):
        memory = MemoryFactory.create("no_memory")
        agent = Agent(memory)
        task = {"prompt": "Solve this."}
        context = "Context info."
        prompt = agent.build_prompt(task, context)
        self.assertIn("Solve this.", prompt)
        self.assertIn("Context info.", prompt)

if __name__ == "__main__":
    unittest.main()
