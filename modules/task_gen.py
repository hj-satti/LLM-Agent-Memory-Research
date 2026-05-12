import random

GLOBAL_SEED = 42


class TaskGenerator:
    """Deterministic task generator locked to GLOBAL_SEED=42.

    Generates a fixed task bank for simple / medium / complex levels.
    Each task includes a prompt, ground truth, steps_required, and error_traps.
    """

    def __init__(self, seed: int = GLOBAL_SEED):
        self.rng = random.Random(seed)
        self._load_templates()

    def _load_templates(self):
        """Define all task templates.  Prompts with {placeholder} tokens are
        formatted at generation time using the instance's own ``self.rng`` to
        ensure deterministic selection."""
        rng = self.rng  # shorthand for deterministic choices

        # Pre-compute deterministic choices for simple template 0
        # so the prompt and ground truth always pair correctly.
        q_a_pairs = [
            ("the capital of France", "Paris"),
            ("the boiling point of water in Celsius", "100"),
            ("the square root of 144", "12"),
            ("the author of Hamlet", "William Shakespeare"),
            ("7 multiplied by 8", "56"),
        ]
        idx = rng.randint(0, len(q_a_pairs) - 1)
        simple_q, simple_a = q_a_pairs[idx]

        self.templates = {
            "simple": [
                {
                    "prompt": f"What is {simple_q}?",
                    "ground_truth": simple_a,
                    "steps_required": 1,
                    "error_traps": ["wrong city", "wrong number"],
                },
                {
                    "prompt": (
                        "Summarize the following in one sentence: 'The Amazon "
                        "rainforest covers over 5.5 million square kilometers "
                        "and is home to 10% of the world's species.'"
                    ),
                    "ground_truth": (
                        "The Amazon is a vast rainforest containing a "
                        "significant portion of Earth's biodiversity."
                    ),
                    "steps_required": 1,
                    "error_traps": ["adds false statistics", "changes the subject"],
                },
                {
                    "prompt": (
                        "If a train travels at 60 km/h and needs to cover "
                        "180 km, how many hours will it take?"
                    ),
                    "ground_truth": "3 hours",
                    "steps_required": 1,
                    "error_traps": ["2 hours", "4 hours", "180 hours"],
                },
            ],
            "medium": [
                {
                    "prompt": (
                        "A store sells apples for $1.20 each and oranges for "
                        "$0.80 each. John buys 5 apples and 3 oranges. He "
                        "pays with a $10 bill. How much change does he "
                        "receive? Show your steps."
                    ),
                    "ground_truth": "$2.60",
                    "steps_required": 3,
                    "error_traps": ["$3.40", "$7.40", "$2.00"],
                },
                {
                    "prompt": (
                        "You need to prepare a meeting room. The tasks are: "
                        "(1) Book the room, (2) Send invites, (3) Prepare "
                        "agenda, (4) Set up AV equipment. Which task must "
                        "happen LAST and why? List the correct order."
                    ),
                    "ground_truth": (
                        "Set up AV equipment should happen last (or just "
                        "before meeting). Correct order: Book Room -> "
                        "Prepare Agenda -> Send Invites -> Set up AV."
                    ),
                    "steps_required": 2,
                    "error_traps": ["send invites last", "no particular order"],
                },
                {
                    "prompt": (
                        "If it is raining, Anna takes the bus. If the bus is "
                        "full, she takes a taxi. If it is not raining, she "
                        "walks. Today it is raining and the bus is full. What "
                        "does Anna do? Then: If taxis cost $5 per ride and "
                        "she rides 4 days like this in a month, what is her "
                        "monthly taxi cost?"
                    ),
                    "ground_truth": "Anna takes a taxi. Monthly cost = $20.",
                    "steps_required": 3,
                    "error_traps": ["she walks", "$5", "$25"],
                },
            ],
            "complex": [
                {
                    "prompt": (
                        "A software team must complete these tasks before launch:\n"
                        "- Task A: Write unit tests (requires: nothing)\n"
                        "- Task B: Fix bug #42 (requires: A)\n"
                        "- Task C: Code review (requires: B)\n"
                        "- Task D: Deploy to staging (requires: C)\n"
                        "- Task E: Load testing (requires: D)\n"
                        "- Task F: Deploy to production (requires: E and C)\n\n"
                        "1. What is the critical path?\n"
                        "2. If Task B takes 3 days, C takes 2 days, D takes "
                        "1 day, E takes 2 days, and F takes 1 day, what is "
                        "the minimum time to launch?\n"
                        "3. If Task C is delayed by 1 day, which tasks are affected?"
                    ),
                    "ground_truth": (
                        "Critical path: A->B->C->D->E->F. Minimum time: "
                        "3+2+1+2+1=9 days. If C is delayed by 1 day: D, E, "
                        "F are all delayed by 1 day."
                    ),
                    "steps_required": 5,
                    "error_traps": ["8 days", "only F is delayed", "no critical path"],
                },
                {
                    "prompt": (
                        "Five colleagues - Alice, Bob, Carol, Dave, Eve - each "
                        "work in a different department: HR, Engineering, Sales, "
                        "Finance, and Legal.\n"
                        "Clue 1: Alice does not work in HR or Sales.\n"
                        "Clue 2: Bob works in Engineering.\n"
                        "Clue 3: Carol works in HR or Finance.\n"
                        "Clue 4: Dave does not work in Finance.\n"
                        "Clue 5: Eve works in Legal.\n\n"
                        "Determine each person's department. Show all deduction steps."
                    ),
                    "ground_truth": (
                        "Bob=Engineering, Eve=Legal, Carol=Finance, "
                        "Dave=Sales, Alice=HR."
                    ),
                    "steps_required": 6,
                    "error_traps": [
                        "Alice in HR as trap",
                        "Carol in Sales",
                        "Dave in Finance",
                    ],
                },
                {
                    "prompt": (
                        "A company has 3 product lines: X, Y, Z.\n"
                        "- Product X: sells 200 units/month at $50 each, COGS = $30/unit.\n"
                        "- Product Y: sells 150 units/month at $80 each, COGS = $55/unit.\n"
                        "- Product Z: sells 100 units/month at $120 each, COGS = $90/unit.\n"
                        "Fixed Costs: $5,000/month. Tax Rate: 20%.\n\n"
                        "Calculate: (1) Gross profit per product. (2) Total gross profit. "
                        "(3) Net profit before tax. (4) Net profit after tax. "
                        "(5) Which product has the highest profit margin %?"
                    ),
                    "ground_truth": (
                        "X gross: $4000. Y gross: $3750. Z gross: $3000. "
                        "Total gross: $10750. Net before tax: $5750. "
                        "Net after tax: $4600. Highest margin: X at 40%."
                    ),
                    "steps_required": 5,
                    "error_traps": [
                        "Y has highest margin",
                        "$5,500 net",
                        "$4,400 after tax",
                    ],
                },
            ],
        }

    def generate_task_set(self, level: str, count: int) -> list:
        """Generate *count* tasks for the given difficulty level.

        Tasks are cyclically drawn from the template pool so that
        ``count`` can exceed the number of unique templates.
        """
        templates = self.templates[level]
        tasks = []
        for i in range(count):
            template = templates[i % len(templates)]
            task = template.copy()
            task["id"] = f"{level.upper()}_{str(i + 1).zfill(3)}"
            task["level"] = level
            tasks.append(task)
        return tasks

    def generate_all_tasks(self, runs_per_condition: int = 15) -> dict:
        """Return the complete task bank for all levels."""
        return {
            "simple": self.generate_task_set("simple", runs_per_condition),
            "medium": self.generate_task_set("medium", runs_per_condition),
            "complex": self.generate_task_set("complex", runs_per_condition),
        }
