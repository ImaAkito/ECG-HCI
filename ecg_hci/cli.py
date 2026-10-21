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

    prepare = subparsers.add_parser("prepare-data", help="Verify official WESAD ZIP and retain ECG/labels.")
    prepare.add_argument("--archive", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, default=Path("WESAD"))

    fixture = subparsers.add_parser("make-fixture", help="Create synthetic engineering data, not WESAD.")
    fixture.add_argument("--output-dir", type=Path, required=True)
    fixture.add_argument("--subjects", type=int, default=8)

    evaluation = subparsers.add_parser("evaluate", help="Subject-disjoint LOSO or repeated holdout with calibration.")
    evaluation.add_argument("--dataset-dir", type=Path, required=True)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.add_argument("--protocol", choices=["loso", "repeated_holdout"], default="loso")
    evaluation.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    evaluation.add_argument("--skip-cnn", action="store_true")
    evaluation.add_argument("--epochs", type=int, default=12)
    evaluation.add_argument("--batch-size", type=int, default=32)
    evaluation.add_argument("--device", default="auto")
    evaluation.add_argument("--target-fs", type=int, default=256)
    evaluation.add_argument("--window-seconds", type=float, default=30)
    evaluation.add_argument("--overlap", type=float, default=0.5)
    evaluation.add_argument("--max-folds", type=int, default=None)

    serve = subparsers.add_parser("serve", help="Serve the local streaming ECG API.")
    serve.add_argument("--bundle-dir", type=Path, required=True)
    serve.add_argument("--db-path", type=Path, default=Path("artifacts/hci_events.sqlite3"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    for command in ("benchmark", "replay"):
        runtime = subparsers.add_parser(command, help=f"Run a measured {command} through the streaming engine.")
        runtime.add_argument("--bundle-dir", type=Path, required=True)
        runtime.add_argument("--dataset-dir", type=Path, required=True)
        runtime.add_argument("--subject", required=True)
        runtime.add_argument("--output-dir", type=Path, required=True)
        runtime.add_argument("--seconds", type=int, default=120)
        if command == "benchmark":
            runtime.add_argument("--users", type=int, nargs="+", default=[1, 8, 32])

    robustness = subparsers.add_parser("robustness", help="Evaluate held-out ECG under controlled noise.")
    robustness.add_argument("--bundle-dir", type=Path, required=True)
    robustness.add_argument("--dataset-dir", type=Path, required=True)
    robustness.add_argument("--subjects", nargs="+", required=True)
    robustness.add_argument("--output-dir", type=Path, required=True)

    environment = subparsers.add_parser("environment", help="Save versions actually installed.")
    environment.add_argument("--output", type=Path, default=Path("artifacts/environment.json"))

    study = subparsers.add_parser("analyze-study", help="Analyze participant pairs without synthesizing responses.")
    study.add_argument("--database", type=Path, required=True)
    study.add_argument("--output-dir", type=Path, required=True)

    analysis = subparsers.add_parser("export-analysis", help="Export final publication figures from completed runs.")
    analysis.add_argument("--run-dir", type=Path, required=True)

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
    if args.command == "export-analysis":
        from ecg_hci.analysis import export_analysis
        export_analysis(args.run_dir)
        return
    if args.command == "analyze-study":
        from ecg_hci.study import analyze_study
        analyze_study(args.database, args.output_dir)
        return
    if args.command == "prepare-data":
        from ecg_hci.ingest import prepare_archive
        prepare_archive(args.archive, args.output_dir)
        return
    if args.command == "make-fixture":
        from ecg_hci.synthetic import make_fixture_dataset
        make_fixture_dataset(args.output_dir, subjects=args.subjects)
        return
    if args.command == "evaluate":
        from ecg_hci.evaluation import run_evaluation
        run_evaluation(dataset_dir=args.dataset_dir, output_dir=args.output_dir,
                       protocol=args.protocol, seeds=args.seeds, include_cnn=not args.skip_cnn,
                       epochs=args.epochs, batch_size=args.batch_size, target_fs=args.target_fs,
                       device=args.device, window_config=WindowConfig(args.window_seconds, args.overlap),
                       max_folds=args.max_folds)
        return
    if args.command == "serve":
        import uvicorn
        from ecg_hci.service import create_app
        uvicorn.run(create_app(bundle_dir=args.bundle_dir, db_path=args.db_path), host=args.host, port=args.port)
        return
    if args.command in {"benchmark", "replay"}:
        run_streaming_command(args)
        return
    if args.command == "robustness":
        from ecg_hci.robustness import run_robustness
        run_robustness(args.dataset_dir, args.bundle_dir, args.subjects, args.output_dir)
        return
    if args.command == "environment":
        from ecg_hci.environment import environment_manifest
        save_json(environment_manifest(), args.output)
        return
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


def run_streaming_command(args: argparse.Namespace) -> None:
    from ecg_hci.bundle import ModelBundle
    from ecg_hci.environment import environment_manifest
    from ecg_hci.streaming import StreamingEngine, benchmark_streaming
    from ecg_hci.wesad import load_subject_record

    bundle = ModelBundle.load(args.bundle_dir)
    record = load_subject_record(args.dataset_dir, args.subject)
    if args.seconds < bundle.window_config.window_seconds or len(record.ecg) < args.seconds * record.fs:
        raise ValueError("Replay must contain at least one complete model window and fit inside the recording")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "benchmark":
        rows = [benchmark_streaming(bundle, users=n, chunks_per_user=args.seconds, real_ecg=record.ecg)
                for n in args.users]
        save_json({"environment": environment_manifest(), "subject": args.subject, "runs": rows},
                  args.output_dir / "benchmark.json")
        return
    engine = StreamingEngine(bundle, db_path=args.output_dir / "events.sqlite3")
    try:
        session = engine.create_session(args.subject)["session_id"]
        events = []
        for offset in range(0, args.seconds * record.fs, record.fs):
            events.extend(engine.ingest(session, record.ecg[offset:offset + record.fs], record.fs, offset)["events"])
        save_json({"subject": args.subject, "session_id": session, "events": events,
                   "environment": environment_manifest()}, args.output_dir / "replay.json")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
