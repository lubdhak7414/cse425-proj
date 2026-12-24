import argparse
import csv
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
sys.path.append(str(repo_root))

from src.evaluation.metrics import evaluate_pair, human_listening_score


TASK_METRICS = {"Task1": "task1_metrics.json", "Task2": "task2_metrics.json", "Task3": "task3_metrics.json"}


def training_metrics(metrics_dir: Path, name: str) -> dict:
    """Final values saved by the training scripts; empty when a run saved none."""
    path = metrics_dir / TASK_METRICS.get(name, "")
    return json.loads(path.read_text()) if path.is_file() else {}


def collect_pairs(real_dir: Path, gen_dir: Path):
    pairs = []
    real_files = sorted(list(real_dir.rglob("*.mid")) + list(real_dir.rglob("*.midi")))
    if gen_dir.is_file():
        gen_files = [gen_dir]
    else:
        # not recursive: task2/interpolation holds interpolations, not samples
        gen_files = sorted(list(gen_dir.glob("*.mid")) + list(gen_dir.glob("*.midi")))
    for idx, gen_path in enumerate(gen_files):
        if not real_files:
            break
        real_path = real_files[idx % len(real_files)]
        pairs.append((real_path, gen_path))
    return pairs


def compute_metrics(real_dir: Path, gen_dir: Path):
    pairs = collect_pairs(real_dir, gen_dir)
    if not pairs:
        return None
    metrics = {"pitch_hist": [], "rhythm_diversity": [], "repetition_ratio": []}
    for real_path, gen_path in pairs:
        result = evaluate_pair(str(real_path), str(gen_path))
        for key, value in result.items():
            metrics[key].append(value)
    return {key: sum(values) / len(values) for key, values in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated MIDI against real MIDI references.")
    parser.add_argument("--real-dir", type=str, required=True)
    parser.add_argument("--out-csv", type=str, default=str(repo_root / "outputs" / "plots" / "metrics_table.csv"))
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Pairs of name=path_to_generated_midis",
    )
    parser.add_argument("--human-csv", type=str, action="append", default=[], metavar="NAME=PATH",
                        help="listening-survey CSV with a 'score' column for one model; repeatable")
    parser.add_argument("--metrics-dir", type=str, default=str(repo_root / "outputs" / "plots"),
                        help="where the training scripts saved their *_metrics.json")
    args = parser.parse_args()

    real_dir = Path(args.real_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    human_csvs = {}
    for spec in args.human_csv:
        if "=" not in spec:
            parser.error("--human-csv takes NAME=PATH")
        name, path = spec.split("=", 1)
        human_csvs[name] = path

    rows = []
    for model_spec in args.models:
        if "=" not in model_spec:
            raise ValueError("Model spec must be name=path")
        name, gen_path = model_spec.split("=", 1)
        metrics = compute_metrics(real_dir, Path(gen_path))
        if metrics is None:
            print(f"Skipping {name}: no MIDI files found.")
            continue
        saved = training_metrics(Path(args.metrics_dir), name)
        row = {
            "Model": name,
            "Loss": saved.get("loss", "N/A"),
            "Perplexity": saved.get("perplexity", "N/A"),
            "pitch_hist": metrics["pitch_hist"],
            "Rhythm Diversity": metrics["rhythm_diversity"],
            "repetition_ratio": metrics["repetition_ratio"],
            "Human Score": "N/A",
            "Genre Control": "Conditioned" if saved.get("genre_count", 1) > 1 else "None",
        }
        if name in human_csvs:
            row["Human Score"] = human_listening_score(human_csvs[name])

        rows.append(row)

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()) if rows else None
        if writer:
            writer.writeheader()
            writer.writerows(rows)

    print(f"Saved metrics table to {out_csv}")


if __name__ == "__main__":
    main()
