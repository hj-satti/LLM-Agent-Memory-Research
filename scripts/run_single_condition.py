import argparse
from scripts.run_experiments import run_all_experiments

def main():
    parser = argparse.ArgumentParser(description="Run a single condition.")
    parser.add_argument("--memory", type=str, required=True, choices=["no_memory", "chat_history", "structured"])
    parser.add_argument("--level", type=str, required=True, choices=["simple", "medium", "complex"])
    parser.add_argument("--runs", type=int, default=3)
    
    args = parser.parse_args()
    
    config = {
        "experiment": {
            "global_seed": 42,
            "runs_per_condition": args.runs,
            "memory_types": [args.memory],
            "task_levels": [args.level]
        }
    }
    
    # We monkey-patch the globals in run_experiments to run just one
    import scripts.run_experiments as rx
    rx.MEMORY_TYPES = [args.memory]
    rx.TASK_LEVELS = [args.level]
    rx.RUNS_PER_COND = args.runs
    
    rx.run_all_experiments(config)

if __name__ == "__main__":
    main()
