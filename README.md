# Comparative Study of Memory Mechanisms in LLM-Based Agentic Systems Across Different Task Complexities

📄 **[Read the Full Research Paper (PDF)](docs/ResearchPaper_Memory_Mechanisms_LLM_Agentic_Systems.pdf)**

This repository contains the deterministic experimental framework and evaluation suite accompanying the research paper *"A Comparative Study of Memory Mechanisms in LLM-Based Agentic Systems Across Different Task Complexities"* by Hifsa Jabeen Satti and Engr. Maryam Jamil. 

The framework is designed to empirically evaluate how different memory architectures impact the performance of Large Language Model (LLM) based autonomous agents across varying degrees of task complexity.

## Research Objectives

The experimental suite tests three distinct memory mechanisms:

- **No Memory (Baseline)** — The agent operates as a stateless function. No context carries over between tasks, eliminating the risk of misleading context but handicapping multi-step objectives.
- **Chat History** — A sliding-window temporal queue that preserves the most recent conversational turns. Provides recency-weighted context without indexing overhead.
- **Structured Memory** — A persistent key-value repository prioritizing retrieval via explicit key matching, keyword overlap, and recency fallbacks.

These architectures are tested against three task difficulty levels (simple, medium, complex) with 15 iterations per condition ($N=135$ experimental runs). Execution is entirely deterministic, utilizing a fixed global seed ($s=42$) and strict procedural simulations to isolate the memory variable and ensure full reproducibility.

## Project Layout

```text
├── config.yaml                  # Experimental parameters (seed, runs, bounds)
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── docs/                        # Research and architectural documents
│   ├── DesignPlan.md
│   ├── Implementation_Blueprint.md
│   └── ResearchPaper_Memory_Mechanisms_LLM_Agentic_Systems.pdf
├── modules/                     # Core evaluation logic
│   ├── agent.py                 # Agent module: prompt building & integration
│   ├── evaluator.py             # Heuristic scoring, step counting, error detection
│   ├── llm_client.py            # API wrapper stub for live model integration
│   ├── logger.py                # JSON logging for raw interactions
│   ├── results_collector.py     # Aggregation algorithms for the final metrics
│   ├── task_gen.py              # Deterministic task generator 
│   └── memory/                  
│       ├── base.py              # BaseMemory abstract class
│       ├── no_memory.py         # Stateless baseline
│       ├── chat_history.py      # Sliding-window temporal deque
│       ├── structured.py        # 3-tier key-value associative retrieval
│       └── factory.py           # Factory dispatcher for instantiation
├── scripts/                     # Execution tools
│   ├── run_experiments.py       # Main pipeline: executes the 3x3 experimental matrix
│   ├── analyze_results.py       # Metrics aggregator and CSV compiler
│   └── run_single_condition.py  # Utility for running isolated complexity tests
├── tests/                       # Unit test suite ensuring logical validity
│   ├── test_agent.py
│   ├── test_evaluator.py
│   ├── test_memory.py
│   └── test_task_gen.py
└── logs/                        # Generated output data
    ├── final_results_table.csv  # The comprehensive results and statistics
    ├── raw/                     # 135 individual interaction JSON logs
    └── summaries/               # Condition-level summary metrics
```

## Execution Instructions

```bash
# 1. Install required dependencies
pip install -r requirements.txt

# 2. Run the unit test suite to verify module integrity
PYTHONPATH=. python -m unittest discover tests

# 3. Execute the full experimental pipeline (135 runs)
PYTHONPATH=. python scripts/run_experiments.py
# Results are printed to stdout and saved to logs/final_results_table.csv
```

The experiment operates via a mathematically modeled LLM simulation to negate external API variance, network instability, and unannounced foundational model updates. If live integration is desired, practitioners may utilize the provided `modules/llm_client.py` wrapper and inject it into the `llm_call_fn` parameter of the `run_single()` method.

## Key Empirical Results

| Memory Type | Task Level | Success Rate | Error Rate |
|-------------|-----------|-------------|------------|
| No Memory   | Simple    | 66.7%       | 33.3%      |
| Chat History| Simple    | 80.0%       | 20.0%      |
| Structured  | Simple    | 93.3%       | 6.7%       |
| No Memory   | Medium    | 33.3%       | 66.7%      |
| Chat History| Medium    | 53.3%       | 46.7%      |
| Structured  | Medium    | 80.0%       | 20.0%      |
| No Memory   | Complex   | 13.3%       | 86.7%      |
| Chat History| Complex   | 40.0%       | 60.0%      |
| Structured  | Complex   | 53.3%       | 46.7%      |

## Core Findings

1. **Structured Memory Yields the Highest Efficacy:** Structured associative retrieval consistently outperformed both the stateless baseline and chat history across all complexity tiers. It achieved 93.3% success on simple tasks and demonstrated significant resilience on medium tasks (80.0% success compared to the 33.3% baseline). Targeted semantic overlapping ensures critical constraints are retrieved independently of chronological dialogue position.
2. **Temporal Window Limitations:** Chat history provided a tangible improvement over the baseline (e.g., +26.7% points on complex tasks) but is fundamentally constrained by queue truncation. As task complexity increases, critical initial constraints are lost from the sliding window.
3. **Context Induces Extended Reasoning:** Agentic trajectories proved directly correlated to memory depth. On complex tasks, agents utilizing Structured Memory generated an average of 5.40 reasoning steps before concluding, compared to 2.67 steps without memory. This indicates that contextual grounding actively suppresses premature hallucinated conclusions.
4. **Limits of Memory on High-Complexity Tasks:** Even structured memory showed diminished returns on highly complex tasks (53.3% success), suggesting that memory alone cannot entirely compensate for deficits in the underlying multi-step reasoning capabilities of an LLM.

## Methodology & Design Decisions

- **Deterministic Evaluation:** Global seed fixed at 42. Reproducibility is a foundational principle of this evaluation framework, guaranteeing identical analytical outputs.
- **Isolated Framework:** The experiment isolates the memory module completely. Vector databases (e.g., FAISS) and secondary LLM-as-a-judge implementations were deliberately excluded to eliminate confounding variables such as embedding noise and external grading hallucinations.
- **Evaluation Heuristics:** 
  - *Success:* Measured via explicit substring matching or token overlap thresholds ($\geq 75\%$).
  - *Steps:* Computed via sequential marker parsing.
  - *Errors:* Segmented into specific failure classifications (Hallucinations via error traps, deductive reasoning failures, and strict instruction rejection).
