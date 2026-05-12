import unittest
from modules.memory.factory import MemoryFactory

class TestMemory(unittest.TestCase):
    def test_no_memory(self):
        memory = MemoryFactory.create("no_memory")
        task = {"id": "1", "level": "simple", "prompt": "Hello"}
        response = {"text": "World"}
        memory.update(task, response)
        self.assertEqual(memory.retrieve(task), "")
        
    def test_chat_history(self):
        memory = MemoryFactory.create("chat_history", {"memory": {"chat_history_window_size": 2}})
        task1 = {"id": "1", "level": "simple", "prompt": "Q1"}
        resp1 = {"text": "A1"}
        task2 = {"id": "2", "level": "simple", "prompt": "Q2"}
        resp2 = {"text": "A2"}
        task3 = {"id": "3", "level": "simple", "prompt": "Q3"}
        resp3 = {"text": "A3"}
        
        memory.update(task1, resp1)
        memory.update(task2, resp2)
        memory.update(task3, resp3)
        
        retrieved = memory.retrieve(task3)
        self.assertNotIn("Q1", retrieved)
        self.assertIn("Q2", retrieved)
        self.assertIn("A2", retrieved)
        self.assertIn("Q3", retrieved)
        
    def test_structured_memory(self):
        memory = MemoryFactory.create("structured")
        task1 = {"id": "1", "level": "simple", "prompt": "What is the capital of France?"}
        resp1 = {"text": "Paris"}
        memory.update(task1, resp1)
        
        task2 = {"id": "2", "level": "simple", "prompt": "Tell me about France."}
        retrieved = memory.retrieve(task2)
        self.assertIn("Paris", retrieved)

if __name__ == "__main__":
    unittest.main()
