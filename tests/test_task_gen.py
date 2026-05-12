import unittest
from modules.task_gen import TaskGenerator

class TestTaskGenerator(unittest.TestCase):
    def test_reproducibility(self):
        gen1 = TaskGenerator(seed=42)
        tasks1 = gen1.generate_all_tasks(5)
        
        gen2 = TaskGenerator(seed=42)
        tasks2 = gen2.generate_all_tasks(5)
        
        self.assertEqual(tasks1, tasks2)

if __name__ == "__main__":
    unittest.main()
