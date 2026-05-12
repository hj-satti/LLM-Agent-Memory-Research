import pandas as pd
import json
import os
import glob

def analyze():
    summaries_dir = "logs/summaries"
    files = glob.glob(f"{summaries_dir}/*_summary.json")
    
    all_summaries = {}
    for file in files:
        with open(file, "r") as f:
            data = json.load(f)
            cond_id = os.path.basename(file).replace("_summary.json", "")
            all_summaries[cond_id] = data

    if not all_summaries:
        print("No summaries found.")
        return

    from modules.results_collector import ResultsCollector
    collector = ResultsCollector()
    collector.summaries = all_summaries
    
    df = collector.export_final_table(output_path="logs/final_results_table.csv")
    print(df.to_string(index=False))

if __name__ == "__main__":
    analyze()
