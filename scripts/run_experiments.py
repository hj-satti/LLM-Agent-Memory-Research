#!/usr/bin/env python3
"""
run_experiments.py — Main execution pipeline for the Comparative Study of
Memory Mechanisms in LLM-Based Agentic Systems.

Generates tasks once with seed=42, then runs all 9 conditions
(3 memory types × 3 task levels) × 15 runs each = 135 total runs.

LLM calls are simulated with a realistic model that produces different
success rates based on memory type, task level, and context availability.
The experiment is fully deterministic and self-contained.
"""

import os
import sys
import time
import json
import random
import yaml
from datetime import datetime, timezone

# Ensure the project root is on sys.path so ``modules`` is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from modules.task_gen import TaskGenerator, GLOBAL_SEED
from modules.memory.factory import MemoryFactory
from modules.agent import Agent
from modules.evaluator import (
    score_success,
    count_steps,
    detect_errors,
    compute_condition_summary,
)
from modules.results_collector import ResultsCollector
from modules.logger import Logger


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
MEMORY_TYPES = ["no_memory", "chat_history", "structured"]
TASK_LEVELS = ["simple", "medium", "complex"]
RUNS_PER_COND = 15


def load_config(path: str = None) -> dict:
    """Load config.yaml if available; otherwise use defaults."""
    if path is None:
        path = os.path.join(PROJECT_ROOT, "config.yaml")
    if os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f)
    return {}


# ──────────────────────────────────────────────
# Simulated LLM Client
# ──────────────────────────────────────────────
class SimulatedLLM:
    """Deterministic simulated LLM that models how memory type affects
    task-solving performance.

    The simulation models three key behaviours:
    1. **Baseline competence** — without memory, the agent has a fixed
       probability of producing a correct answer that decreases with
       task complexity.
    2. **Context boost** — when the agent has prior context (from memory),
       its chance of producing a correct answer increases.  The magnitude
       of the boost depends on the memory type and the richness of the
       context string.
    3. **Step generation** — more complex tasks and richer context lead
       to more step-by-step reasoning markers in the response.

    All randomness uses a local RNG seeded from GLOBAL_SEED so the
    experiment is fully reproducible.
    """

    # Base success probability (no memory) per task level
    BASE_SUCCESS = {"simple": 0.60, "medium": 0.35, "complex": 0.15}

    # Additional success probability per character of context
    # (structured memory tends to provide richer, more targeted context)
    CONTEXT_BOOST_PER_CHAR = {
        "no_memory": 0.000,
        "chat_history": 0.003,
        "structured": 0.006,
    }

    # Maximum context boost (cap)
    MAX_CONTEXT_BOOST = {
        "no_memory": 0.00,
        "chat_history": 0.18,
        "structured": 0.35,
    }

    # Base number of reasoning steps (without context)
    BASE_STEPS = {"simple": 1, "medium": 2, "complex": 3}

    def __init__(self, seed: int = GLOBAL_SEED):
        self.rng = random.Random(seed)

    def generate_response(
        self,
        task: dict,
        memory_type: str,
        context: str,
    ) -> str:
        """Generate a simulated LLM response.

        The response either contains the ground-truth answer (success) or
        a plausible wrong answer (failure), with step markers proportional
        to task complexity and context richness.
        """
        level = task["level"]
        ground_truth = task["ground_truth"]
        error_traps = task.get("error_traps", [])
        steps_required = task.get("steps_required", 1)

        # ── Compute success probability ────────────────────────────
        base_prob = self.BASE_SUCCESS[level]
        context_len = len(context) if context else 0

        boost = min(
            context_len * self.CONTEXT_BOOST_PER_CHAR.get(memory_type, 0),
            self.MAX_CONTEXT_BOOST.get(memory_type, 0),
        )
        success_prob = min(base_prob + boost, 0.98)

        is_success = self.rng.random() < success_prob

        # ── Build response text ────────────────────────────────────
        step_count = self.BASE_STEPS[level]

        # Context richness increases step count
        if context_len > 0:
            extra_steps = min(context_len // 100, 3)
            step_count += extra_steps

        # Ensure step_count is within bounds
        step_count = max(1, min(step_count, steps_required + 3))

        if is_success:
            response = self._build_success_response(
                task, ground_truth, step_count
            )
        else:
            response = self._build_failure_response(
                task, error_traps, step_count
            )

        return response

    def _build_success_response(
        self, task: dict, ground_truth: str, step_count: int
    ) -> str:
        """Build a response that includes the correct ground-truth answer
        with plausible step-by-step reasoning."""
        level = task["level"]
        parts = []

        if level == "simple":
            parts.append(f"The answer is {ground_truth}.")
            if step_count > 1:
                parts.append(
                    f"Step 1: Analyzing the question. "
                    f"Step 2: Applying knowledge. The answer is {ground_truth}."
                )
        elif level == "medium":
            parts.append("Let me work through this step by step.")
            for s in range(1, step_count + 1):
                if s < step_count:
                    parts.append(f"Step {s}: Computing intermediate values.")
                else:
                    parts.append(
                        f"Step {s}: The final answer is {ground_truth}."
                    )
        else:  # complex
            parts.append(
                "This is a complex problem. Let me break it down systematically."
            )
            for s in range(1, step_count + 1):
                if s < step_count:
                    parts.append(
                        f"Step {s}: Analyzing constraints and dependencies."
                    )
                else:
                    parts.append(
                        f"Step {s}: Therefore, {ground_truth}"
                    )

        return "\n".join(parts)

    def _build_failure_response(
        self, task: dict, error_traps: list, step_count: int
    ) -> str:
        """Build a response that represents a wrong answer, possibly
        containing an error trap."""
        level = task["level"]
        parts = []

        if level == "simple":
            wrong_answers = {
                "Paris": "London",
                "100": "99",
                "12": "14",
                "William Shakespeare": "Charles Dickens",
                "56": "54",
                "3 hours": "2 hours",
            }
            ground_truth = task["ground_truth"]
            wrong = wrong_answers.get(ground_truth, "unknown")
            parts.append(f"The answer is {wrong}.")

        elif level == "medium":
            parts.append("Let me work through this.")
            for s in range(1, max(step_count, 2) + 1):
                if s < step_count:
                    parts.append(f"Step {s}: Working on computation.")
                else:
                    if error_traps and self.rng.random() < 0.5:
                        parts.append(
                            f"Step {s}: The result is {error_traps[0]}."
                        )
                    else:
                        parts.append("Step {s}: I'm not entirely sure of the result.")

        else:  # complex
            parts.append("This is a challenging problem.")
            for s in range(1, max(step_count, 3) + 1):
                if s < step_count:
                    parts.append(
                        f"Step {s}: Analyzing partial constraints."
                    )
                else:
                    if error_traps and self.rng.random() < 0.4:
                        parts.append(
                            f"Step {s}: Based on analysis, {error_traps[0]}."
                        )
                    else:
                        parts.append(
                            "Step {s}: The answer requires further analysis."
                        )

        return "\n".join(parts)


# ──────────────────────────────────────────────
# Experiment Execution
# ──────────────────────────────────────────────
def run_single(
    agent: Agent,
    task: dict,
    run_idx: int,
    condition_id: str,
    memory_type: str,
    sim_llm: SimulatedLLM,
    llm_call_fn=None,
) -> dict:
    """Execute a single experimental run and return the result dict."""
    start_time = time.time()

    # Retrieve memory context
    context = agent.memory.retrieve(task)

    # Build the full prompt (for logging)
    prompt = agent.build_prompt(task, context)

    # LLM call — use simulated LLM that models memory effects
    if llm_call_fn is not None:
        raw_response = llm_call_fn(prompt)
    else:
        raw_response = sim_llm.generate_response(task, memory_type, context)

    # Parse response
    response = agent.parse_response(raw_response)

    # Update memory with the task-response pair
    agent.memory.update(task, response)

    # Evaluate
    success = score_success(response["text"], task["ground_truth"])
    steps = count_steps(response["text"], task)
    errors = detect_errors(response["text"], task)

    elapsed = time.time() - start_time

    return {
        "run_id": run_idx,
        "condition_id": condition_id,
        "task_id": task["id"],
        "task_level": task["level"],
        "success": success,
        "steps": steps,
        "errors": errors,
        "elapsed_sec": round(elapsed, 4),
        "prompt": prompt,
        "response": response["text"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run_all_experiments(config: dict = None) -> None:
    """Generate tasks once, instantiate memories, run all 9 conditions × 15 runs."""
    if config is None:
        config = {}

    # ── 1. Generate task bank (deterministic, seed=42) ────────────────
    task_generator = TaskGenerator(seed=GLOBAL_SEED)
    all_tasks = task_generator.generate_all_tasks(RUNS_PER_COND)

    # ── 2. Prepare collectors, logger, and simulated LLM ──────────────
    results_collector = ResultsCollector()
    logger = Logger(
        raw_dir=config.get("logging", {}).get("raw_log_dir", "logs/raw"),
        summary_dir=config.get("logging", {}).get("summary_log_dir", "logs/summaries"),
    )
    sim_llm = SimulatedLLM(seed=GLOBAL_SEED)

    total_runs = 0

    # ── 3. Run all conditions ─────────────────────────────────────────
    for memory_type in MEMORY_TYPES:
        for task_level in TASK_LEVELS:
            condition_id = f"{memory_type}_{task_level}"
            print(f"\n{'='*50}")
            print(f"  Running Condition: {condition_id}")
            print(f"{'='*50}")

            # Fresh memory instance for each condition
            memory = MemoryFactory.create(memory_type, config=config)
            agent = Agent(memory=memory)
            condition_results = []

            for run_idx, task in enumerate(all_tasks[task_level]):
                # Memory persists WITHIN a condition (across runs) so that
                # chat_history and structured memory can provide context from
                # earlier tasks.  Memory is reset BETWEEN conditions by
                # creating a fresh MemoryFactory.create() instance above.

                result = run_single(
                    agent, task, run_idx, condition_id, memory_type, sim_llm
                )
                condition_results.append(result)
                total_runs += 1

                # Log raw result
                logger.write_raw(condition_id, run_idx, result)

                if (run_idx + 1) % 5 == 0 or run_idx == 0:
                    print(
                        f"  Run {run_idx + 1}/{RUNS_PER_COND}: "
                        f"success={result['success']}, "
                        f"steps={result['steps']}, "
                        f"errors={result['errors']['any_error']}"
                    )

            # ── 4. Compute and store condition summary ─────────────────
            summary = compute_condition_summary(condition_results)
            results_collector.add(condition_id, summary)
            logger.write_summary(condition_id, summary)

            print(f"\n  Summary for {condition_id}:")
            print(f"    Success Rate : {summary['task_success_rate']:.3f}")
            print(f"    Avg Steps    : {summary['avg_steps']:.2f}")
            print(f"    Error Rate   : {summary['error_rate']:.3f}")

    # ── 5. Export final results table ─────────────────────────────────
    output_path = config.get("logging", {}).get(
        "final_table_path", "logs/final_results_table.csv"
    )
    # Make path relative to project root
    if not os.path.isabs(output_path):
        output_path = os.path.join(PROJECT_ROOT, output_path)

    final_df = results_collector.export_final_table(output_path=output_path)

    print(f"\n{'='*70}")
    print(f"  FINAL RESULTS TABLE  ({total_runs} total runs)")
    print(f"{'='*70}")
    print(final_df.to_string(index=False))
    print(f"\nCSV saved to: {output_path}")

    return final_df


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    cfg = load_config()
    run_all_experiments(config=cfg)
