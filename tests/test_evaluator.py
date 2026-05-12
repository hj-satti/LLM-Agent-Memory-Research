import unittest
from modules.evaluator import score_success, count_steps, detect_errors

class TestEvaluator(unittest.TestCase):
    def test_score_success(self):
        self.assertEqual(score_success("The answer is Paris", "Paris"), 1)
        self.assertEqual(score_success("I don't know", "Paris"), 0)
        
    def test_count_steps(self):
        task = {"level": "medium"}
        response = "Step 1: Doing X.\nStep 2: Doing Y.\nStep 3: Result is Z."
        self.assertEqual(count_steps(response, task), 3)
        
    def test_detect_errors(self):
        task = {"level": "simple", "ground_truth": "100", "error_traps": ["99"]}
        response = "The answer is 99."
        errors = detect_errors(response, task)
        self.assertEqual(errors["hallucination"], 1)
        self.assertEqual(errors["any_error"], 1)

if __name__ == "__main__":
    unittest.main()
