import json
import os
from modules.task_gen import TaskGenerator

def generate_and_cache_task_bank(seed=42, runs=15, cache_path="experiments/task_bank.json"):
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)
            
    generator = TaskGenerator(seed=seed)
    task_bank = generator.generate_all_tasks(runs)
    
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(task_bank, f, indent=4)
        
    return task_bank

if __name__ == "__main__":
    generate_and_cache_task_bank()
    print("Task bank generated and cached.")
