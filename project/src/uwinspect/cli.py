"""Command-line interface.

  uwinspect ingest  VIDEO --workspace DIR [--config cfg.toml] [--id NAME]
  uwinspect analyze INSPECTION_DIR [--config cfg.toml] [--export-raw-clips]
  uwinspect run     VIDEO --workspace DIR [...]        (ingest + analyze)
  uwinspect enhance INSPECTION_DIR [--branches a,b] [--clips clip_0001]   (Stage C)
  uwinspect verify  INSPECTION_DIR                     (evidence hash check)
  uwinspect inspect-checkpoint MODEL.pth [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PipelineConfig


def _progress(done: int, total: int) -> None:
    print(f"\r  analysed {done}/{total} frames", end="", file=sys.stderr, flush=True)


def _print_analysis(result: dict) -> None:
    print(file=sys.stderr)
    st = result["stats"]
    print(f"frames: {st['frames_decoded']}  speed: {st['frames_per_second']:.1f} fps")
    print(f"{'clip':10} {'frames':>7} {'start_s':>8} {'reason':13} {'condition':22} {'cast':16} hint")
    for c in result["clips"]:
        print(f"{c['clip_id']:10} {c['n_frames']:7d} {c['t_start_s']:8.2f} {c['start_reason']:13} "
              f"{c['condition']:22} {c['dominant_cast']:16} {c['initial_branch_hint']}")
    for ch in result["checks"]:
        print(f"  [{'PASS' if ch['passed'] else 'FAIL'}] {ch['name']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="uwinspect")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest")
    pi.add_argument("video")
    pi.add_argument("--workspace", required=True)
    pi.add_argument("--config")
    pi.add_argument("--id")

    pa = sub.add_parser("analyze")
    pa.add_argument("inspection")
    pa.add_argument("--config")
    pa.add_argument("--export-raw-clips", action="store_true")

    pr = sub.add_parser("run")
    pr.add_argument("video")
    pr.add_argument("--workspace", required=True)
    pr.add_argument("--config")
    pr.add_argument("--id")
    pr.add_argument("--export-raw-clips", action="store_true")

    pe = sub.add_parser("enhance")
    pe.add_argument("inspection")
    pe.add_argument("--config")
    pe.add_argument("--branches", help="comma list, e.g. original,conservative,conservative_fusion")
    pe.add_argument("--clips", help="comma list of clip ids (default: all)")

    pp = sub.add_parser("evaluate-paired", help="Stage E: benchmark branches on a paired dataset")
    pp.add_argument("dataset", choices=["lsui", "uieb"])
    pp.add_argument("--n", type=int, default=400)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--branches")
    pp.add_argument("--split", choices=["test", "val"], default="test")
    pp.add_argument("--config")

    pdet = sub.add_parser("detector", help="Phase 7: LIACi defect segmentation study")
    pdet.add_argument("action", choices=["prepare", "train", "summary", "report", "findings"])
    pdet.add_argument("--run", help="run folder name (findings)")
    pdet.add_argument("--conf", type=float, default=0.25)
    pdet.add_argument("--variant", default="conservative", help="enhancement branch for enhanced data")
    pdet.add_argument("--regime", choices=["R1_original", "R2_enhanced", "R3_mixed", "R4_control"])
    pdet.add_argument("--model", default="yolo11s-seg.pt")
    pdet.add_argument("--epochs", type=int, default=60)
    pdet.add_argument("--batch", type=int, default=8)
    pdet.add_argument("--seed", type=int, default=0)

    pex = sub.add_parser("experiment", help="Phase 0 detector experiments (runs/phase0)")
    pex.add_argument("action", choices=["train", "eval"])
    pex.add_argument("--name", required=True)
    pex.add_argument("--imgsz", type=int, default=640)
    pex.add_argument("--batch", type=int, default=8)
    pex.add_argument("--cls-pw", type=float, default=0.0)
    pex.add_argument("--rfs", type=float, default=None)
    pex.add_argument("--epochs", type=int, default=40)
    pex.add_argument("--seed", type=int, default=0)
    pex.add_argument("--split", choices=["val", "test"], default="val")

    pdash = sub.add_parser("dashboard", help="local dashboard: http://localhost:8501")
    pdash.add_argument("--port", type=int, default=8501)

    pv = sub.add_parser("verify")
    pv.add_argument("inspection")

    pc = sub.add_parser("inspect-checkpoint")
    pc.add_argument("checkpoint")
    pc.add_argument("--json")

    args = p.parse_args(argv)

    if args.cmd in ("ingest", "run"):
        from .stage_a_ingest import ingest
        cfg = PipelineConfig.load(args.config)
        root = ingest(args.video, args.workspace, cfg, args.id)
        print(f"ingested -> {root}")
        if args.cmd == "run":
            from .stage_b_quality import analyze
            _print_analysis(analyze(root, cfg, args.export_raw_clips, _progress))
    elif args.cmd == "analyze":
        from .stage_b_quality import analyze
        cfg = PipelineConfig.load(args.config)
        _print_analysis(analyze(args.inspection, cfg, args.export_raw_clips, _progress))
    elif args.cmd == "enhance":
        from .stage_c_enhance import enhance
        cfg = PipelineConfig.load(args.config)
        res = enhance(args.inspection, cfg,
                      args.branches.split(",") if args.branches else None,
                      args.clips.split(",") if args.clips else None,
                      progress=lambda m: print("  " + m, file=sys.stderr))
        print(f"{'clip':10} {'hint':22} {'selected':20} trace")
        for r in res["results"]:
            s = r["selection"]
            print(f"{r['clip']['clip_id']:10} {s['hint']:22} {s['selected_branch']:20} "
                  f"{' | '.join(s['trace'])}")
        print("ms per frame:", {k: round(v, 1) for k, v in res["ms_per_frame"].items()})
        for ch in res["checks"]:
            print(f"  [{'PASS' if ch['passed'] else 'FAIL'}] {ch['name']}")
        print(f"report: {res['report']}")
    elif args.cmd == "evaluate-paired":
        from .paths import use_data_drive_for_caches
        use_data_drive_for_caches()
        from .stage_e.paired_eval import evaluate_paired
        res = evaluate_paired(args.dataset, args.n, args.seed,
                              args.branches.split(",") if args.branches else None,
                              PipelineConfig.load(args.config),
                              progress=lambda m: print(m, file=sys.stderr, flush=True), split=args.split)
        text = (Path(res["out"]) / "summary.md").read_text(encoding="utf-8")
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))   # arrows/Greek letters on a cp1252 console
    elif args.cmd == "detector":
        from .paths import use_data_drive_for_caches
        use_data_drive_for_caches()
        if args.action == "prepare":
            from .detection import liaci
            for v in ("original", args.variant):
                print(f"{v}: {liaci.build(v)}")
        elif args.action == "train":
            from .detection.train import train_regime
            res = train_regime(args.regime, args.variant, args.model, args.epochs, batch=args.batch,
                               seed=args.seed)
            print(json.dumps(res["test"], indent=2))
        elif args.action == "findings":
            import os
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only: safe while the GPU trains
            from .detection.findings import compute
            compute(args.run, args.variant, conf=args.conf)
        elif args.action == "report":
            from .detection import report
            report.cross_evaluate()
            imgs = report.showcase_images(8)
            for run in report.runs():
                own = json.loads((run / "eval.json").read_text())["enhancement"] if (run / "eval.json").exists() else None
                trained_on = json.loads((run / "eval.json").read_text())["train_on"] if own else []
                for v in {"original", *(t for t in trained_on if t != "original")}:
                    report.visualise(run, v, imgs)
            print((report.RUNS / "detector" / "cross_eval.md").read_text(encoding="utf-8"))
        else:
            from .detection.train import summary_markdown
            print(summary_markdown())
    elif args.cmd == "experiment":
        from .paths import use_data_drive_for_caches
        use_data_drive_for_caches()
        from .detection import experiments as ex
        if args.action == "train":
            ex.train(args.name, args.imgsz, args.batch, args.cls_pw, args.rfs, args.epochs, args.seed)
        else:
            print(json.dumps(ex.evaluate(args.name, args.split), indent=2))
    elif args.cmd == "dashboard":
        import os
        import subprocess
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # read-only dashboard: never use the GPU
        app = Path(__file__).resolve().parent / "dashboard" / "app.py"
        print(f"dashboard: http://localhost:{args.port}")
        theme = ["--theme.base", "dark", "--theme.primaryColor", "#00B4D8", "--theme.backgroundColor", "#0A1F3C",
                 "--theme.secondaryBackgroundColor", "#0E2747", "--theme.textColor", "#E8EEF6"]
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port),
                                "--server.address", "127.0.0.1", "--server.headless", "true",
                                "--browser.gatherUsageStats", "false", *theme])
    elif args.cmd == "verify":
        from .stage_a_ingest import verify
        res = verify(args.inspection)
        print(json.dumps(res, indent=2))
        return 0 if res["unchanged"] else 2
    elif args.cmd == "inspect-checkpoint":
        from .checkpoint_inspect import inspect_checkpoint
        rep = inspect_checkpoint(args.checkpoint)
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(rep, fh, indent=2)
        print(f"globals referenced : {rep['globals_referenced']}")
        if "error" in rep:
            print(f"NOT LOADED         : {rep['error']}")
            return 3
        print(f"top-level keys     : {rep.get('top_level_keys')}")
        print(f"metadata           : {rep.get('metadata')}")
        print(f"tensors / params   : {rep.get('n_tensors')} / {rep.get('n_parameters'):,}")
        for name, shape in rep.get("tensors", {}).items():
            print(f"  {name:40} {shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
