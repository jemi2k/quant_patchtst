"""Local replay command. No exchange credentials or network access."""

import argparse
import json
from pathlib import Path

from quant_patchtst.inference import ModelCatalog
from . import BacktestConfig, Backtester, MarketData, ResearchMonth
from .example import make_example


def main():
    p = argparse.ArgumentParser(prog="quant-patchtst-sim")
    sub = p.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser(
        "example", help="create a synthetic capture and two explicit run configurations"
    )
    ex.add_argument("--prepared")
    ex.add_argument("--worker-python")
    ex.add_argument("--out", required=True)
    run = sub.add_parser("run", help="replay an offline dataset")
    for flag in ("bundle", "dib-config", "condition", "config", "out"):
        run.add_argument("--" + flag, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--expected-sha256")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("--events")
    src.add_argument("--prepared")
    src.add_argument("--research-root")
    run.add_argument("--month", help="UTC month for --research-root")
    run.add_argument(
        "--supplement", help="ordered auxiliary events for a Parquet source"
    )
    args = p.parse_args()
    if args.cmd == "example":
        print(
            make_example(
                args.out, prepared=args.prepared, worker_python=args.worker_python
            )
        )
        return
    if bool(args.research_root) != bool(args.month):
        p.error("--research-root and --month are used together")
    if args.events and args.supplement:
        p.error("--supplement requires --prepared or --research-root")
    catalog = ModelCatalog.open(args.bundle, expected_sha256=args.expected_sha256)
    model = catalog.load(
        dib_config=args.dib_config, condition=args.condition, device=args.device
    )
    if args.research_root:
        data = ResearchMonth(args.research_root, args.month, supplement=args.supplement)
    elif args.prepared:
        data = MarketData(
            args.prepared, prepared_config=args.dib_config, supplement=args.supplement
        )
    else:
        data = MarketData(args.events)
    cfg = BacktestConfig(**json.loads(Path(args.config).read_bytes()))
    with Backtester(model, cfg, data).run() as result:
        print(result.save(args.out))


if __name__ == "__main__":
    main()
