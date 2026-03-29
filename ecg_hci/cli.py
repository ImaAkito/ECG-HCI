from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from ecg_hci.metrics import save_json
from ecg_hci.preprocessing import WindowConfig
from ecg_hci.report import write_markdown_report
from ecg_hci.splits import make_subject_split
from ecg_hci.wesad import dataset_protocol_summary, list_subject_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ECG-HCI experiments on WESAD.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    describe = subparsers.add_parser("describe", help="Summarize the dataset.")
    describe.add_argument("--dataset-dir", type=Path, required=True)
    describe.add_argument("--output", type=Path, default=None)

    baseline = subparsers.add_parser("train-baseline", help="Train the HRV baseline.")
    add_shared_experiment_args(baseline)
    baseline.add_argument("--task-mode", type=str, default="binary_stress")

    cnn = subparsers.add_parser("train-cnn", help="Train the 1D CNN model.")
    add_shared_experiment_args(cnn)
    cnn.add_argument("--task-mode", type=str, default="binary_stress")
    cnn.add_argument("--epochs", type=int, default=12)
    cnn.add_argument("--batch-size", type=int, default=64)
    cnn.add_argument("--learning-rate", type=float, default=1e-3)
    cnn.add_argument("--target-fs", type=int, default=256)
    cnn.add_argument("--patience", type=int, default=4)
    cnn.add_argument("--device", type=str, default="auto")

    run_all = subparsers.add_parser("run-all", help="Run baseline and CNN sequentially.")
    add_shared_experiment_args(run_all)
    run_all.add_argument("--task-mode", type=str, default="binary_stress")
    run_all.add_argument("--epochs", type=int, default=12)
    run_all.add_argument("--batch-size", type=int, default=64)
    run_all.add_argument("--learning-rate", type=float, default=1e-3)
    run_all.add_argument("--target-fs", type=int, default=256)
    run_all.add_argument("--patience", type=int, default=4)
    run_all.add_argument("--device", type=str, default="auto")

    return parser


def add_shared_experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-seconds", type=float, default=30.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    parser.add_argument("--majority-fraction", type=float, default=0.95)


def resolve_window_config(args: argparse.Namespace) -> WindowConfig:
    return WindowConfig(
        window_seconds=args.window_seconds,
        overlap=args.overlap,
        min_valid_fraction=args.min_valid_fraction,
        majority_fraction=args.majority_fraction,
    )


def run_describe(args: argparse.Namespace) -> None:
    summary = dataset_protocol_summary(args.dataset_dir)
    if args.output is not None:
        save_json(summary, args.output)
    else:
        print(json.dumps(summary, indent=2, ensure_ascii=True))


def prepare_split_metadata(args: argparse.Namespace) -> dict[str, object]:
    subject_ids = list_subject_ids(args.dataset_dir)
    split = make_subject_split(subject_ids, val_size=args.val_size, test_size=args.test_size, seed=args.seed)
    return {
        "split": split.to_dict(),
        "window_config": asdict(resolve_window_config(args)),
        "task_mode": getattr(args, "task_mode", "binary_stress"),
    }


def run_baseline(args: argparse.Namespace) -> None:
    from ecg_hci.baseline import run_baseline_experiment

    metadata = prepare_split_metadata(args)
    save_json(metadata, Path(args.output_dir) / "split.json")
    result = run_baseline_experiment(
        dataset_dir=args.dataset_dir,
        split=metadata["split"],
        task_mode=args.task_mode,
        window_config=resolve_window_config(args),
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps({"best_model": result["best_model"], "output_dir": str(args.output_dir)}, indent=2))


def run_cnn(args: argparse.Namespace) -> None:
    from ecg_hci.neural import run_cnn_experiment

    metadata = prepare_split_metadata(args)
    save_json(metadata, Path(args.output_dir) / "split.json")
    result = run_cnn_experiment(
        dataset_dir=args.dataset_dir,
        split=metadata["split"],
        task_mode=args.task_mode,
        window_config=resolve_window_config(args),
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        target_fs=args.target_fs,
        patience=args.patience,
        device=args.device,
    )
    print(json.dumps({"checkpoint_path": result["checkpoint_path"], "output_dir": str(args.output_dir)}, indent=2))


def run_all(args: argparse.Namespace) -> None:
    from ecg_hci.baseline import run_baseline_experiment
    from ecg_hci.neural import run_cnn_experiment

    output_dir = Path(args.output_dir)
    metadata = prepare_split_metadata(args)
    save_json(metadata, output_dir / "split.json")

    baseline_result = run_baseline_experiment(
        dataset_dir=args.dataset_dir,
        split=metadata["split"],
        task_mode=args.task_mode,
        window_config=resolve_window_config(args),
        output_dir=output_dir / "baseline",
        seed=args.seed,
    )
    cnn_result = run_cnn_experiment(
        dataset_dir=args.dataset_dir,
        split=metadata["split"],
        task_mode=args.task_mode,
        window_config=resolve_window_config(args),
        output_dir=output_dir / "cnn",
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        target_fs=args.target_fs,
        patience=args.patience,
        device=args.device,
    )
    combined = {"baseline": baseline_result, "cnn": cnn_result, "split": metadata["split"]}
    save_json(combined, output_dir / "summary.json")
    report_path = write_markdown_report(
        output_path=output_dir / "report.md",
        baseline_summary=baseline_result,
        cnn_summary=cnn_result,
        split=metadata["split"],
    )
    print(json.dumps({"summary": str(output_dir / 'summary.json'), "report": str(report_path)}, indent=2))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "describe":
        run_describe(args)
        return
    if args.command == "train-baseline":
        run_baseline(args)
        return
    if args.command == "train-cnn":
        run_cnn(args)
        return
    if args.command == "run-all":
        run_all(args)
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
