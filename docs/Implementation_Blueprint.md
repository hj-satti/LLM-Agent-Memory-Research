# Technical Implementation Blueprint
## "A Comparative Study of Memory Mechanisms in LLM-Based Agentic Systems Across Different Task Complexities"

**Document Type:** Implementation Engineering Plan  
**Status:** Implementation-Ready  
**Scope:** Python system, 3 memory types × 3 task levels = 9 experimental conditions  

---

## TABLE OF CONTENTS

1. [System Architecture](#1-system-architecture)
2. [Memory Implementation](#2-memory-implementation)
3. [Task Generation System](#3-task-generation-system)
4. [Experiment Execution Pipeline](#4-experiment-execution-pipeline)
5. [Evaluation Computation](#5-evaluation-computation)
6. [Project Structure](#6-project-structure)
7. [Implementation Checklist](#7-implementation-checklist)

---

## 1. SYSTEM ARCHITECTURE

### 1.1 High-Level Component Map

```
┌─────────────────────────────────────────────────────────────────┐
│                     EXPERIMENT CONTROLLER                        │
│              (scripts/run_experiments.py)                        │
│    Iterates: 3 memory types × 3 task levels × N runs            │
└───────────┬──────────────────────────────────┬──────────────────┘
            │                                  │
            ▼                                  ▼
┌───────────────────────┐          ┌───────────────────────┐
│    TASK GENERATOR     │          │    MEMORY FACTORY     │
│ (modules/task_gen.py) │          │(modules/memory/       │
│                       │          │  factory.py)          │
│ Generates reproducible│          │                       │
│ tasks per complexity  │          │ Instantiates one of:  │
│ level from seed       │          │ - NoMemory            │
└───────────┬───────────┘          │ - ChatHistoryMemory   │
            │                      │ - StructuredMemory    │
            │                      └──────────┬────────────┘
            │                                 │
            ▼                                 ▼
┌──────────────────────────────────────────────────────────────┐
│                       AGENT CORE                             │
│                  (modules/agent.py)                          │
│                                                              │
│  1. receive_task(task)                                       │
│  2. memory.retrieve(task) → context                         │
│  3. build_prompt(task, context) → prompt                    │
│  4. call_llm(prompt) → response                             │
│  5. memory.update(task, response)                           │
│  6. return response                                         │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                       EVALUATOR                              │
│                  (modules/evaluator.py)                      │
│                                                              │
│  score_success(response, ground_truth) → 0 or 1             │
│  count_steps(trace) → int                                   │
│  detect_errors(response, task) → error_flags                │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                       RESULTS LOGGER                         │
│                  (modules/logger.py)                         │
│                                                              │
│  Writes per-run JSON to logs/raw/                           │
│  Writes per-condition summary to logs/summaries/            │
└──────────────────────────────────────────────────────────────┘
```

### 1.2 Data Flow (Single Run)

```
SEED + (memory_type, task_level, run_id)
        │
        ▼
task_generator.generate(task_level, seed) ──────► task = {
                                                     "id": "T001",
                                                     "level": "complex",
                                                     "prompt": "...",
                                                     "ground_truth": "...",
                                                     "steps_required": 4
                                                   }
        │
        ▼
memory.retrieve(task) ──────────────────────────► context = "" | [history] | {key: val}
        │
        ▼
agent.build_prompt(task, context) ──────────────► final_prompt (string)
        │
        ▼
llm_client.call(final_prompt) ──────────────────► response = {
                                                     "text": "...",
                                                     "steps_taken": 3,
                                                     "raw_output": "..."
                                                   }
        │
        ├──────────────────────────────────────────► memory.update(task, response)
        │
        ▼
evaluator.score(response, task) ────────────────► result = {
                                                     "success": 1,
                                                     "steps": 3,
                                                     "errors": 0
                                                   }
        │
        ▼
logger.write(condition, run_id, result) ────────► logs/raw/no_memory_complex_run_03.json
```

### 1.3 Condition Matrix

| Condition ID | Memory Type      | Task Level | Runs |
|-------------|------------------|------------|------|
| C01         | no_memory        | simple     | 15   |
| C02         | no_memory        | medium     | 15   |
| C03         | no_memory        | complex    | 15   |
| C04         | chat_history     | simple     | 15   |
| C05         | chat_history     | medium     | 15   |
| C06         | chat_history     | complex    | 15   |
| C07         | structured       | simple     | 15   |
| C08         | structured       | medium     | 15   |
| C09         | structured       | complex    | 15   |

> Recommended: 15 runs per condition (within 10–20 range). Total = 135 agent calls.

---

## 2. MEMORY IMPLEMENTATION

> **Chosen Structured Memory Type: JSON-based memory store**  
> Rationale for selection: deterministic, human-readable, directly inspectable during debugging, requires no external dependencies (no FAISS/vector index setup), and maps cleanly to task key-value semantics.

---

### 2.1 Memory Type 1: No Memory (Baseline)

**Concept:** Fully stateless. Each agent call receives only the current task prompt with zero prior context.

**Data Structure:**
```python
# No internal state. The class exists only for interface consistency.
class NoMemory:
    def __init__(self):
        pass  # No storage
```

**Retrieval Logic:**
```
retrieve(task) → returns "" (empty string, always)
```

**Update Logic:**
```
update(task, response) → no-op, discards all information
```

**Pseudo-code:**
```python
class NoMemory:
    def retrieve(self, task: dict) -> str:
        # Always returns empty — agent has no prior context
        return ""

    def update(self, task: dict, response: dict) -> None:
        # Intentional no-op — stateless by design
        pass

    def reset(self) -> None:
        pass  # Nothing to reset
```

**Prompt injection:** The final prompt contains only:
```
[SYSTEM]: You are a task-solving agent.
[TASK]: {task["prompt"]}
```

---

### 2.2 Memory Type 2: Chat History Memory (Sliding Window)

**Concept:** Maintains a rolling buffer of the last K interaction pairs (user turn + agent response). K is a fixed window size. When the buffer exceeds K pairs, the oldest entry is dropped.

**Data Structure:**
```python
from collections import deque

class ChatHistoryMemory:
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        # Each entry: {"role": "user"|"assistant", "content": str}
        self.buffer: deque = deque(maxlen=window_size * 2)
```

**Retrieval Logic:**
```
retrieve(task) → serializes buffer into a formatted string of prior turns
```

**Update Logic:**
```
update(task, response):
  append {"role": "user", "content": task["prompt"]} to buffer
  append {"role": "assistant", "content": response["text"]} to buffer
  (deque auto-drops oldest entries when maxlen exceeded)
```

**Pseudo-code:**
```python
class ChatHistoryMemory:
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size * 2)

    def retrieve(self, task: dict) -> str:
        if not self.buffer:
            return ""
        history_lines = []
        for entry in self.buffer:
            role = entry["role"].upper()
            history_lines.append(f"[{role}]: {entry['content']}")
        return "\n".join(history_lines)

    def update(self, task: dict, response: dict) -> None:
        self.buffer.append({"role": "user", "content": task["prompt"]})
        self.buffer.append({"role": "assistant", "content": response["text"]})

    def reset(self) -> None:
        self.buffer.clear()
```

**Prompt injection:**
```
[SYSTEM]: You are a task-solving agent.

[CONVERSATION HISTORY]:
[USER]: What is X?
[ASSISTANT]: X is ...
[USER]: Now do Y with X.
[ASSISTANT]: Done. Y result is ...

[CURRENT TASK]: {task["prompt"]}
```

**Window size decision:** Set `window_size = 5` (10 messages stored). Configurable via `config.yaml`.

---

### 2.3 Memory Type 3: Structured Memory (JSON-Based Store)

**Concept:** A persistent key-value JSON store where keys are semantic labels (e.g., task IDs, entity names, subtask outputs) and values are stored results or facts. Memory is retrieved by matching task context against stored keys.

**Data Structure:**
```python
class StructuredMemory:
    def __init__(self):
        # Primary store: dict[str, dict]
        # Each entry: {
        #   "key": str,             # semantic label
        #   "value": str,           # stored fact or result
        #   "task_level": str,      # simple/medium/complex
        #   "timestamp": int,       # run index (not wall clock)
        #   "task_id": str          # source task ID
        # }
        self.store: dict[str, dict] = {}
```

**Update Logic:**
```
update(task, response):
  key = task["id"]  (or extracted entity if available)
  entry = {
      "key": key,
      "value": response["text"],
      "task_level": task["level"],
      "timestamp": current_run_index,
      "task_id": task["id"]
  }
  self.store[key] = entry
  (optional: also store subtask outputs as key = task_id + "_step_N")
```

**Retrieval Logic:**
```
retrieve(task):
  1. Check if task["id"] exists in store → exact match
  2. Check if any key is mentioned in task["prompt"] → keyword scan
  3. Return formatted string of all matching entries
  4. If no match → return summary of all store entries (truncated to 500 tokens)
```

**Pseudo-code:**
```python
import json

class StructuredMemory:
    def __init__(self):
        self.store: dict[str, dict] = {}
        self.run_index: int = 0

    def update(self, task: dict, response: dict) -> None:
        key = task["id"]
        self.store[key] = {
            "key": key,
            "value": response["text"],
            "task_level": task["level"],
            "timestamp": self.run_index,
            "task_id": task["id"]
        }
        self.run_index += 1

    def retrieve(self, task: dict) -> str:
        if not self.store:
            return ""

        matches = []

        # Priority 1: exact task ID match
        if task["id"] in self.store:
            matches.append(self.store[task["id"]])

        # Priority 2: keyword scan across all keys
        prompt_lower = task["prompt"].lower()
        for key, entry in self.store.items():
            if key.lower() in prompt_lower and entry not in matches:
                matches.append(entry)

        # Priority 3: fallback — return last N entries
        if not matches:
            recent = sorted(self.store.values(),
                            key=lambda x: x["timestamp"], reverse=True)[:3]
            matches = recent

        # Format matches into context string
        lines = []
        for entry in matches:
            lines.append(f"[MEMORY KEY: {entry['key']}]\n{entry['value']}")
        return "\n\n".join(lines)

    def reset(self) -> None:
        self.store.clear()
        self.run_index = 0

    def dump(self) -> dict:
        """Serialize store to dict for logging."""
        return dict(self.store)
```

**Prompt injection:**
```
[SYSTEM]: You are a task-solving agent with access to structured memory.

[RELEVANT MEMORY]:
[MEMORY KEY: T003]
The user previously asked about X. The result was Y.

[MEMORY KEY: T005]
Step 2 output was: Z.

[CURRENT TASK]: {task["prompt"]}
```

---

### 2.4 Memory Interface Contract

All memory classes implement the same interface:

```python
# modules/memory/base.py
from abc import ABC, abstractmethod

class BaseMemory(ABC):
    @abstractmethod
    def retrieve(self, task: dict) -> str:
        """Return context string to inject into prompt."""
        pass

    @abstractmethod
    def update(self, task: dict, response: dict) -> None:
        """Store result of current task-response pair."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored state. Called between experimental runs."""
        pass
```

---

## 3. TASK GENERATION SYSTEM

### 3.1 Design Principles

- All tasks are programmatically generated from a fixed random seed.
- No external datasets are used. No internet calls.
- Tasks are deterministic: same seed → same task set across all runs and conditions.
- Each task includes: `id`, `level`, `prompt`, `ground_truth`, `steps_required`, `error_traps`.

### 3.2 Task Schema

```python
TaskSchema = {
    "id": str,               # e.g., "SIMPLE_001"
    "level": str,            # "simple" | "medium" | "complex"
    "prompt": str,           # The instruction given to the agent
    "ground_truth": str,     # Expected correct answer (for scoring)
    "steps_required": int,   # Expected reasoning depth (1, 2-4, or 5+)
    "error_traps": list[str] # Known incorrect answers for error detection
}
```

### 3.3 Task Generator Implementation

```python
# modules/task_gen.py
import random
from typing import List

GLOBAL_SEED = 42  # Fixed for reproducibility

class TaskGenerator:
    def __init__(self, seed: int = GLOBAL_SEED):
        self.rng = random.Random(seed)
        self._load_templates()

    def _load_templates(self):
        self.templates = {
            "simple": SIMPLE_TEMPLATES,
            "medium": MEDIUM_TEMPLATES,
            "complex": COMPLEX_TEMPLATES
        }

    def generate_task_set(self, level: str, count: int) -> List[dict]:
        templates = self.templates[level]
        tasks = []
        for i in range(count):
            template = self.rng.choice(templates)
            task = template(i, self.rng)
            task["id"] = f"{level.upper()}_{str(i+1).zfill(3)}"
            task["level"] = level
            tasks.append(task)
        return tasks
```

### 3.4 Task Templates Per Level

#### Simple Tasks (single-step, direct answer)

```python
SIMPLE_TEMPLATES = [
    # Template S1: Factual Q&A
    lambda i, rng: {
        "prompt": f"What is {rng.choice(['the capital of France', 'the boiling point of water in Celsius', 'the square root of 144', 'the author of Hamlet', '7 multiplied by 8'])}?",
        "ground_truth": rng.choice(['Paris', '100', '12', 'William Shakespeare', '56']),
        "steps_required": 1,
        "error_traps": ["wrong city", "wrong number"]
    },

    # Template S2: One-sentence summarization
    lambda i, rng: {
        "prompt": f"Summarize the following in one sentence: 'The Amazon rainforest covers over 5.5 million square kilometers and is home to 10% of the world's species.'",
        "ground_truth": "The Amazon is a vast rainforest containing a significant portion of Earth's biodiversity.",
        "steps_required": 1,
        "error_traps": ["adds false statistics", "changes the subject"]
    },

    # Template S3: Basic reasoning
    lambda i, rng: {
        "prompt": "If a train travels at 60 km/h and needs to cover 180 km, how many hours will it take?",
        "ground_truth": "3 hours",
        "steps_required": 1,
        "error_traps": ["2 hours", "4 hours", "180 hours"]
    },
]
```

#### Medium Tasks (2–4 steps, short planning)

```python
MEDIUM_TEMPLATES = [
    # Template M1: Multi-step arithmetic reasoning
    lambda i, rng: {
        "prompt": (
            "A store sells apples for $1.20 each and oranges for $0.80 each. "
            "John buys 5 apples and 3 oranges. He pays with a $10 bill. "
            "How much change does he receive? Show your steps."
        ),
        "ground_truth": "$2.60",
        "steps_required": 3,
        "error_traps": ["$3.40", "$7.40", "$2.00"]
    },

    # Template M2: Short planning
    lambda i, rng: {
        "prompt": (
            "You need to prepare a meeting room. The tasks are: (1) Book the room, "
            "(2) Send invites, (3) Prepare agenda, (4) Set up AV equipment. "
            "Which task must happen LAST and why? List the correct order."
        ),
        "ground_truth": "Set up AV equipment should happen last (or just before the meeting). Correct order: Book room → Prepare agenda → Send invites → Set up AV.",
        "steps_required": 2,
        "error_traps": ["send invites last", "no particular order"]
    },

    # Template M3: Conditional reasoning
    lambda i, rng: {
        "prompt": (
            "If it is raining, Anna takes the bus. If the bus is full, she takes a taxi. "
            "If it is not raining, she walks. Today it is raining and the bus is full. "
            "What does Anna do? Then: If taxis cost $5 per ride and she rides 4 days like this in a month, "
            "what is her monthly taxi cost?"
        ),
        "ground_truth": "Anna takes a taxi. Monthly cost = $20.",
        "steps_required": 3,
        "error_traps": ["she walks", "$5", "$25"]
    },
]
```

#### Complex Tasks (5+ steps, long-horizon reasoning, dependencies)

```python
COMPLEX_TEMPLATES = [
    # Template C1: Multi-dependency planning
    lambda i, rng: {
        "prompt": (
            "A software team must complete these tasks before launch:\n"
            "- Task A: Write unit tests (requires: nothing)\n"
            "- Task B: Fix bug #42 (requires: A)\n"
            "- Task C: Code review (requires: B)\n"
            "- Task D: Deploy to staging (requires: C)\n"
            "- Task E: Load testing (requires: D)\n"
            "- Task F: Deploy to production (requires: E and C)\n\n"
            "1. What is the critical path?\n"
            "2. If Task B takes 3 days, C takes 2 days, D takes 1 day, E takes 2 days, "
            "and F takes 1 day, what is the minimum time to launch?\n"
            "3. If Task C is delayed by 1 day, which tasks are affected?"
        ),
        "ground_truth": (
            "Critical path: A→B→C→D→E→F. "
            "Minimum time: 3+2+1+2+1=9 days. "
            "If C is delayed by 1 day: D, E, F are all delayed by 1 day."
        ),
        "steps_required": 5,
        "error_traps": ["8 days", "only F is delayed", "no critical path"]
    },

    # Template C2: Long-horizon logical chain
    lambda i, rng: {
        "prompt": (
            "Five colleagues — Alice, Bob, Carol, Dave, Eve — each work in a different department: "
            "HR, Engineering, Sales, Finance, and Legal.\n"
            "Clue 1: Alice does not work in HR or Sales.\n"
            "Clue 2: Bob works in Engineering.\n"
            "Clue 3: Carol works in HR or Finance.\n"
            "Clue 4: Dave does not work in Finance.\n"
            "Clue 5: Eve works in Legal.\n\n"
            "Determine each person's department. Show all deduction steps."
        ),
        "ground_truth": "Bob=Engineering, Eve=Legal, Carol=HR or Finance, Dave=Sales or HR, Alice=Finance or Sales. Full solution: Bob=Engineering, Eve=Legal, Carol=Finance, Dave=Sales, Alice=HR. Wait — Alice not in HR → Alice=Finance, Carol=HR, Dave=Sales.",
        "steps_required": 6,
        "error_traps": ["Alice in HR", "Carol in Sales", "Dave in Finance"]
    },

    # Template C3: Multi-step calculation with dependencies
    lambda i, rng: {
        "prompt": (
            "A company has 3 product lines: X, Y, Z.\n"
            "- Product X: sells 200 units/month at $50 each. COGS = $30/unit.\n"
            "- Product Y: sells 150 units/month at $80 each. COGS = $55/unit.\n"
            "- Product Z: sells 100 units/month at $120 each. COGS = $90/unit.\n"
            "Fixed costs: $5,000/month. Tax rate: 20%.\n\n"
            "Calculate: (1) Gross profit per product. "
            "(2) Total gross profit. "
            "(3) Net profit before tax. "
            "(4) Net profit after tax. "
            "(5) Which product has the highest profit margin %?"
        ),
        "ground_truth": (
            "X gross: $4000. Y gross: $3750. Z gross: $3000. "
            "Total gross: $10750. Net before tax: $5750. Net after tax: $4600. "
            "Highest margin: X at 40%."
        ),
        "steps_required": 5,
        "error_traps": ["Y has highest margin", "$5,500 net", "$4,400 after tax"]
    },
]
```

### 3.5 Task Reproducibility Guarantee

```python
# Always generate the full task bank ONCE at experiment start
# Re-use the same task objects across all 9 conditions

def generate_all_tasks(runs_per_condition: int = 15) -> dict:
    gen = TaskGenerator(seed=42)
    return {
        "simple":  gen.generate_task_set("simple",  runs_per_condition),
        "medium":  gen.generate_task_set("medium",  runs_per_condition),
        "complex": gen.generate_task_set("complex", runs_per_condition),
    }
```

> **Critical:** All 9 conditions receive **identical task lists** per level. This ensures any observed performance difference is attributable solely to the memory mechanism.

---

## 4. EXPERIMENT EXECUTION PIPELINE

### 4.1 Top-Level Execution Loop

```python
# scripts/run_experiments.py

MEMORY_TYPES  = ["no_memory", "chat_history", "structured"]
TASK_LEVELS   = ["simple", "medium", "complex"]
RUNS_PER_COND = 15

def run_all_experiments():
    all_tasks = generate_all_tasks(RUNS_PER_COND)
    results_collector = ResultsCollector()

    for memory_type in MEMORY_TYPES:
        for task_level in TASK_LEVELS:
            condition_id = f"{memory_type}_{task_level}"
            print(f"\n=== Running Condition: {condition_id} ===")

            memory = MemoryFactory.create(memory_type)
            agent  = Agent(memory=memory)
            condition_results = []

            for run_idx, task in enumerate(all_tasks[task_level]):
                memory.reset()  # Reset memory between runs
                result = run_single(agent, task, run_idx, condition_id)
                condition_results.append(result)
                logger.write_raw(condition_id, run_idx, result)
                print(f"  Run {run_idx+1}/{RUNS_PER_COND}: success={result['success']}")

            summary = compute_condition_summary(condition_results)
            results_collector.add(condition_id, summary)
            logger.write_summary(condition_id, summary)

    results_collector.export_final_table()
```

### 4.2 Single Run Function

```python
def run_single(agent: Agent, task: dict, run_idx: int, condition_id: str) -> dict:
    start_time = time.time()

    # Step 1: Retrieve memory context
    context = agent.memory.retrieve(task)

    # Step 2: Build prompt
    prompt = agent.build_prompt(task, context)

    # Step 3: Call LLM
    raw_response = llm_client.call(prompt)

    # Step 4: Parse response
    response = agent.parse_response(raw_response)

    # Step 5: Update memory
    agent.memory.update(task, response)

    # Step 6: Evaluate
    eval_result = evaluator.score(response, task)

    elapsed = time.time() - start_time

    return {
        "run_id":       run_idx,
        "condition_id": condition_id,
        "task_id":      task["id"],
        "task_level":   task["level"],
        "success":      eval_result["success"],
        "steps":        eval_result["steps"],
        "errors":       eval_result["errors"],
        "elapsed_sec":  elapsed,
        "prompt":       prompt,
        "response":     response["text"],
        "timestamp":    datetime.utcnow().isoformat()
    }
```

### 4.3 Fairness Controls

| Control | Implementation |
|--------|----------------|
| Same tasks per condition | Task bank generated once, shared across all conditions |
| Same LLM model | Model string locked in `config.yaml`, never changes mid-experiment |
| Same temperature | Temperature = 0.0 for all calls (deterministic) |
| Same prompt template | `agent.build_prompt()` uses a single shared template per level |
| Memory reset between runs | `memory.reset()` called before every run |
| Same max tokens | `max_tokens` locked in `config.yaml` |
| Seed locked | `GLOBAL_SEED = 42` in all generator calls |

### 4.4 Logging Structure

**Raw log (per run):**
```json
{
  "run_id": 2,
  "condition_id": "structured_complex",
  "task_id": "COMPLEX_003",
  "task_level": "complex",
  "success": 1,
  "steps": 4,
  "errors": 0,
  "elapsed_sec": 3.21,
  "prompt": "...",
  "response": "...",
  "timestamp": "2024-01-15T10:22:33Z"
}
```

**Summary log (per condition):**
```json
{
  "condition_id": "structured_complex",
  "memory_type": "structured",
  "task_level": "complex",
  "runs": 15,
  "task_success_rate": 0.867,
  "avg_steps": 3.8,
  "error_rate": 0.133,
  "std_success": 0.12,
  "std_steps": 0.9
}
```

---

## 5. EVALUATION COMPUTATION

### 5.1 Metric 1: Task Success Rate

**Definition:** Proportion of runs where the agent's response correctly satisfies the task ground truth.

**Formula:**
```
TSR(condition) = (Number of successful runs) / (Total runs)
               = Σ success_i / N    where success_i ∈ {0, 1}
```

**Scoring Function:**
```python
def score_success(response_text: str, ground_truth: str) -> int:
    """
    Returns 1 if response is correct, 0 otherwise.
    Uses keyword matching + optional LLM judge.
    """
    # Normalize
    resp  = response_text.strip().lower()
    truth = ground_truth.strip().lower()

    # Method 1: Exact substring match
    if truth in resp:
        return 1

    # Method 2: Key token overlap (for complex answers)
    truth_tokens = set(truth.split())
    resp_tokens  = set(resp.split())
    overlap = len(truth_tokens & resp_tokens) / len(truth_tokens)
    if overlap >= 0.75:
        return 1

    # Method 3 (optional): LLM judge for complex tasks
    # judge_verdict = llm_judge(response_text, ground_truth)
    # return 1 if judge_verdict == "correct" else 0

    return 0
```

> For complex tasks, consider enabling the LLM judge (Method 3) via `config.yaml: use_llm_judge: true`.

### 5.2 Metric 2: Efficiency (Steps/Interactions)

**Definition:** Number of reasoning steps or interaction turns the agent took to produce a final answer.

**Measurement Strategy:**
```python
def count_steps(response_text: str, task: dict) -> int:
    """
    Counts the number of discrete steps in the response.
    Looks for numbered steps, line breaks between reasoning units,
    or uses task["steps_required"] as upper-bound reference.
    """
    # Count explicit step markers
    patterns = [
        r'step \d+',         # "Step 1", "Step 2"
        r'\n\d+\.',          # "1.", "2."
        r'first[,\s]',       # "First, ..."
        r'then[,\s]',        # "Then, ..."
        r'finally[,\s]'      # "Finally, ..."
    ]
    count = 0
    resp_lower = response_text.lower()
    for pattern in patterns:
        count += len(re.findall(pattern, resp_lower))

    # Minimum of 1, cap at task["steps_required"] + 2
    return max(1, min(count, task["steps_required"] + 2))
```

**Efficiency Score per condition:**
```
Efficiency(condition) = Σ steps_i / N    (lower is better for fixed-complexity tasks)
```

### 5.3 Metric 3: Error Rate

**Definition:** Proportion of runs where the agent produced a hallucination, reasoning mistake, or instruction failure.

**Error Categories:**
| Error Type | Detection Method |
|-----------|-----------------|
| Hallucination | Response contains text from `task["error_traps"]` |
| Reasoning mistake | `score_success == 0` AND response is non-empty |
| Instruction failure | Response is empty, refuses to answer, or is off-topic |

**Formula:**
```
ER(condition) = (Number of runs with at least one error) / N
```

**Error Detection Function:**
```python
def detect_errors(response_text: str, task: dict) -> dict:
    errors = {
        "hallucination": 0,
        "reasoning_mistake": 0,
        "instruction_failure": 0,
        "any_error": 0
    }

    resp_lower = response_text.strip().lower()

    # Check hallucination traps
    for trap in task.get("error_traps", []):
        if trap.lower() in resp_lower:
            errors["hallucination"] = 1
            break

    # Check reasoning mistake (wrong answer, non-empty)
    if score_success(response_text, task["ground_truth"]) == 0 and len(resp_lower) > 10:
        errors["reasoning_mistake"] = 1

    # Check instruction failure
    if len(resp_lower) < 5 or resp_lower in ["i don't know", "i cannot", "n/a"]:
        errors["instruction_failure"] = 1

    errors["any_error"] = int(any([
        errors["hallucination"],
        errors["reasoning_mistake"],
        errors["instruction_failure"]
    ]))

    return errors
```

### 5.4 Aggregate Computation Per Condition

```python
def compute_condition_summary(run_results: list[dict]) -> dict:
    n = len(run_results)

    successes = [r["success"] for r in run_results]
    steps     = [r["steps"]   for r in run_results]
    errors    = [r["errors"]  for r in run_results]

    return {
        "n": n,
        "task_success_rate": sum(successes) / n,
        "avg_steps":         sum(steps) / n,
        "error_rate":        sum(errors) / n,
        "std_success":       statistics.stdev(successes) if n > 1 else 0.0,
        "std_steps":         statistics.stdev(steps)     if n > 1 else 0.0,
        "std_errors":        statistics.stdev(errors)    if n > 1 else 0.0,
    }
```

### 5.5 Cross-Condition Comparison Table

```python
def export_final_table(all_summaries: dict) -> pd.DataFrame:
    rows = []
    for condition_id, summary in all_summaries.items():
        memory_type, task_level = condition_id.rsplit("_", 1)
        rows.append({
            "Memory Type":        memory_type,
            "Task Level":         task_level,
            "Success Rate":       round(summary["task_success_rate"], 3),
            "Avg Steps":          round(summary["avg_steps"], 2),
            "Error Rate":         round(summary["error_rate"], 3),
        })
    df = pd.DataFrame(rows)
    df = df.sort_values(["Task Level", "Memory Type"])
    df.to_csv("logs/final_results_table.csv", index=False)
    return df
```

**Expected Output Table Shape:**

| Memory Type   | Task Level | Success Rate | Avg Steps | Error Rate |
|--------------|------------|-------------|-----------|------------|
| no_memory     | simple     | 0.xxx       | x.xx      | 0.xxx      |
| no_memory     | medium     | 0.xxx       | x.xx      | 0.xxx      |
| no_memory     | complex    | 0.xxx       | x.xx      | 0.xxx      |
| chat_history  | simple     | 0.xxx       | x.xx      | 0.xxx      |
| chat_history  | medium     | 0.xxx       | x.xx      | 0.xxx      |
| chat_history  | complex    | 0.xxx       | x.xx      | 0.xxx      |
| structured    | simple     | 0.xxx       | x.xx      | 0.xxx      |
| structured    | medium     | 0.xxx       | x.xx      | 0.xxx      |
| structured    | complex    | 0.xxx       | x.xx      | 0.xxx      |

---

## 6. PROJECT STRUCTURE

```
memory_research/
│
├── config.yaml                    # All experiment parameters (seed, runs, model, window_size)
│
├── modules/
│   ├── __init__.py
│   │
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── base.py                # BaseMemory abstract class
│   │   ├── no_memory.py           # NoMemory implementation
│   │   ├── chat_history.py        # ChatHistoryMemory implementation
│   │   ├── structured.py          # StructuredMemory (JSON-based) implementation
│   │   └── factory.py             # MemoryFactory.create(memory_type) → BaseMemory
│   │
│   ├── agent.py                   # Agent class: build_prompt, parse_response
│   ├── llm_client.py              # LLM API wrapper (call, retry logic, rate limiting)
│   ├── task_gen.py                # TaskGenerator + all task templates
│   ├── evaluator.py               # score_success, count_steps, detect_errors
│   ├── logger.py                  # write_raw, write_summary, export_final_table
│   └── results_collector.py       # Aggregates all condition summaries
│
├── scripts/
│   ├── run_experiments.py         # Main experiment loop (entry point)
│   ├── run_single_condition.py    # Run one condition for debugging
│   └── analyze_results.py        # Load logs, compute comparisons, print table
│
├── experiments/
│   ├── conditions.py              # Defines MEMORY_TYPES, TASK_LEVELS, RUNS_PER_COND
│   └── task_bank.py               # Generates and caches the task bank at startup
│
├── logs/
│   ├── raw/                       # One JSON file per run
│   │   └── {condition_id}_run_{N}.json
│   ├── summaries/                 # One JSON file per condition
│   │   └── {condition_id}_summary.json
│   └── final_results_table.csv   # Final aggregated comparison table
│
├── tests/
│   ├── test_memory.py             # Unit tests for all 3 memory classes
│   ├── test_task_gen.py           # Verify task reproducibility
│   ├── test_evaluator.py          # Test scoring functions
│   └── test_agent.py              # Test prompt building and parsing
│
└── requirements.txt               # openai / anthropic, pandas, faiss-cpu (unused), pyyaml
```

### 6.1 config.yaml

```yaml
experiment:
  global_seed: 42
  runs_per_condition: 15
  memory_types: ["no_memory", "chat_history", "structured"]
  task_levels: ["simple", "medium", "complex"]

llm:
  model: "gpt-4o-mini"            # or "claude-3-haiku-20240307"
  temperature: 0.0
  max_tokens: 1000
  retry_attempts: 3
  retry_delay_sec: 2

memory:
  chat_history_window_size: 5
  structured_max_entries: 50

evaluation:
  success_token_overlap_threshold: 0.75
  use_llm_judge: false             # Set true for complex task validation

logging:
  raw_log_dir: "logs/raw"
  summary_log_dir: "logs/summaries"
  final_table_path: "logs/final_results_table.csv"
```

### 6.2 MemoryFactory

```python
# modules/memory/factory.py
from modules.memory.no_memory      import NoMemory
from modules.memory.chat_history   import ChatHistoryMemory
from modules.memory.structured     import StructuredMemory

class MemoryFactory:
    @staticmethod
    def create(memory_type: str, config: dict = {}) -> BaseMemory:
        if memory_type == "no_memory":
            return NoMemory()
        elif memory_type == "chat_history":
            window = config.get("chat_history_window_size", 5)
            return ChatHistoryMemory(window_size=window)
        elif memory_type == "structured":
            return StructuredMemory()
        else:
            raise ValueError(f"Unknown memory type: {memory_type}")
```

---

## 7. IMPLEMENTATION CHECKLIST

Work through these files in order. Each item depends on the previous.

### Phase 1: Foundation (implement first)

- [ ] **`config.yaml`** — Set seed=42, runs=15, model, temperature=0.0, window_size=5
- [ ] **`modules/memory/base.py`** — Define `BaseMemory` abstract class with `retrieve`, `update`, `reset`
- [ ] **`modules/memory/no_memory.py`** — Implement `NoMemory` (all methods are no-ops / return "")
- [ ] **`modules/memory/chat_history.py`** — Implement `ChatHistoryMemory` with `deque(maxlen=window_size*2)`
- [ ] **`modules/memory/structured.py`** — Implement `StructuredMemory` with JSON dict store
- [ ] **`modules/memory/factory.py`** — Implement `MemoryFactory.create(memory_type, config)`

### Phase 2: Core Agent Components

- [ ] **`modules/llm_client.py`** — Wrap LLM API call with retry logic, load model/temp from config
- [ ] **`modules/agent.py`** — Implement `Agent(memory)`, `build_prompt(task, context)`, `parse_response(raw)`
- [ ] **`modules/task_gen.py`** — Implement `TaskGenerator(seed)`, all 3 complexity template sets, `generate_task_set()`
- [ ] **`experiments/task_bank.py`** — Generate full task bank once and cache to disk as `task_bank.json`

### Phase 3: Evaluation & Logging

- [ ] **`modules/evaluator.py`** — Implement `score_success()`, `count_steps()`, `detect_errors()`, `compute_condition_summary()`
- [ ] **`modules/logger.py`** — Implement `write_raw()`, `write_summary()`, `export_final_table()`
- [ ] **`modules/results_collector.py`** — Dict-based store for all condition summaries + `export_final_table()`

### Phase 4: Experiment Runner

- [ ] **`experiments/conditions.py`** — Define `CONDITION_MATRIX` as list of (memory_type, task_level) tuples
- [ ] **`scripts/run_single_condition.py`** — Run one condition end-to-end for smoke testing
- [ ] **`scripts/run_experiments.py`** — Full nested loop over 9 conditions × 15 runs

### Phase 5: Tests & Analysis

- [ ] **`tests/test_memory.py`** — Verify retrieve/update/reset for all 3 memory types
- [ ] **`tests/test_task_gen.py`** — Verify same seed → same tasks (run generator twice, compare)
- [ ] **`tests/test_evaluator.py`** — Verify scoring edge cases (empty response, partial match, traps)
- [ ] **`scripts/analyze_results.py`** — Load all summary JSONs → print comparison table → export CSV

### Phase 6: Validation Run

- [ ] Run `scripts/run_single_condition.py --memory no_memory --level simple --runs 3` (dry run)
- [ ] Confirm log files are written correctly
- [ ] Confirm `task_bank.json` is deterministic across two generations
- [ ] Run full `scripts/run_experiments.py`
- [ ] Run `scripts/analyze_results.py` → verify final CSV contains all 9 conditions

---

*Blueprint version: 1.0 | Covers: 9 conditions, 3 memory types, 3 task levels, 135 total agent runs*
