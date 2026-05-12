import os

import pandas as pd


class ResultsCollector:
    """Collects condition-level summaries and exports the final results table."""

    def __init__(self):
        self.summaries: dict[str, dict] = {}

    def add(self, condition_id: str, summary: dict) -> None:
        self.summaries[condition_id] = summary

    def export_final_table(self, all_summaries: dict = None, output_path: str = None) -> pd.DataFrame:
        """Export all summaries as a sorted DataFrame and optionally write CSV.

        Parameters
        ----------
        all_summaries : dict, optional
            If provided, this dict is used instead of ``self.summaries``.
        output_path : str, optional
            Path for the CSV file.  Defaults to ``logs/final_results_table.csv``.
        """
        summaries = all_summaries if all_summaries is not None else self.summaries

        rows = []
        for condition_id, summary in summaries.items():
            memory_type, task_level = condition_id.rsplit("_", 1)
            rows.append(
                {
                    "Memory Type": memory_type,
                    "Task Level": task_level,
                    "Success Rate": round(summary["task_success_rate"], 3),
                    "Avg Steps": round(summary["avg_steps"], 2),
                    "Error Rate": round(summary["error_rate"], 3),
                    "Std Success": round(summary["std_success"], 3),
                    "Std Steps": round(summary["std_steps"], 3),
                    "Std Errors": round(summary["std_errors"], 3),
                }
            )

        df = pd.DataFrame(rows)
        df = df.sort_values(["Task Level", "Memory Type"])

        if output_path is None:
            output_path = "logs/final_results_table.csv"

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        return df
