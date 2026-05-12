import re
import statistics


def score_success(response_text: str, ground_truth: str, threshold: float = 0.75) -> int:
    """Binary success indicator (1 or 0).

    Success if ground truth is a substring of the response (case-insensitive)
    or if the token overlap ratio meets the *threshold*.
    """
    resp = response_text.strip().lower()
    truth = ground_truth.strip().lower()

    # Exact substring match
    if truth in resp:
        return 1

    # Token-overlap fallback
    truth_tokens = set(truth.split())
    resp_tokens = set(resp.split())
    if len(truth_tokens) == 0:
        return 1
    overlap = len(truth_tokens & resp_tokens) / len(truth_tokens)
    return 1 if overlap >= threshold else 0


def count_steps(response_text: str, task: dict) -> int:
    """Heuristically count reasoning steps in the response."""
    patterns = [
        r"step \d+",
        r"\n\d+\.",
        r"first[,\s]",
        r"then[,\s]",
        r"finally[,\s]",
    ]
    count = 0
    resp_lower = response_text.lower()
    for pattern in patterns:
        count += len(re.findall(pattern, resp_lower))
    return max(1, min(count, task.get("steps_required", 5) + 2))


def detect_errors(response_text: str, task: dict) -> dict:
    """Detect hallucination, reasoning mistakes, and instruction failures."""
    errors = {
        "hallucination": 0,
        "reasoning_mistake": 0,
        "instruction_failure": 0,
        "any_error": 0,
    }
    resp_lower = response_text.strip().lower()

    # Hallucination: response contains a known error trap
    for trap in task.get("error_traps", []):
        if trap.lower() in resp_lower:
            errors["hallucination"] = 1
            break

    # Reasoning mistake: wrong answer with substantial response
    if (
        score_success(response_text, task.get("ground_truth", "")) == 0
        and len(resp_lower) > 10
    ):
        errors["reasoning_mistake"] = 1

    # Instruction failure: extremely short or refusal responses
    if len(resp_lower) < 5 or resp_lower in [
        "i don't know",
        "i cannot",
        "n/a",
    ]:
        errors["instruction_failure"] = 1

    errors["any_error"] = int(
        any(
            [
                errors["hallucination"],
                errors["reasoning_mistake"],
                errors["instruction_failure"],
            ]
        )
    )
    return errors


def compute_condition_summary(run_results: list) -> dict:
    """Aggregate per-run results into a condition-level summary."""
    n = len(run_results)
    if n == 0:
        return {
            "n": 0,
            "task_success_rate": 0.0,
            "avg_steps": 0.0,
            "error_rate": 0.0,
            "std_success": 0.0,
            "std_steps": 0.0,
            "std_errors": 0.0,
        }

    successes = [r["success"] for r in run_results]
    steps = [r.get("steps", 1) for r in run_results]
    error_vals = [1 if r.get("errors", {}).get("any_error", 0) else 0 for r in run_results]

    return {
        "n": n,
        "task_success_rate": sum(successes) / n,
        "avg_steps": sum(steps) / n,
        "error_rate": sum(error_vals) / n,
        "std_success": statistics.stdev(successes) if n > 1 else 0.0,
        "std_steps": statistics.stdev(steps) if n > 1 else 0.0,
        "std_errors": statistics.stdev(error_vals) if n > 1 else 0.0,
    }
