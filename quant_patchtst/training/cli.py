"""Local training CLI. Each command forwards to its Python equivalent."""

import argparse

from . import api


def main():
    parser = argparse.ArgumentParser(prog="quant-patchtst")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("example")
    s = sub.add_parser("prepare")
    s.add_argument("--spec", required=True)
    s.add_argument("--dib-config", dest="dib_configs", action="append", required=True)
    s.add_argument("--worker-python")
    s.add_argument("--max-bar-trades", type=int, default=5_000_000)
    for command in ("train", "cross-validate"):
        s = sub.add_parser(command)
        s.add_argument("--dataset", required=True)
        s.add_argument("--dib-config", required=True)
        if command == "train":
            s.add_argument(
                "--condition", dest="conditions", action="append", required=True
            )
            s.add_argument("--validation-start", required=True)
        else:
            s.add_argument("--condition", required=True)
            s.add_argument("--development-end", required=True)
        s.add_argument("--device", default="cpu")
        for k, v in (("epochs", 12), ("batch-size", 256), ("seed", 2026)):
            s.add_argument("--" + k, type=int, default=v)
    s = sub.add_parser("export")
    s.add_argument("--run", action="append", required=True)
    s.add_argument("--select", action="append", metavar="CONFIG/CONDITION")
    for s in sub.choices.values():
        s.add_argument("--out", dest="output", required=True)
    kw = vars(parser.parse_args())
    cmd = kw.pop("cmd")
    if cmd == "export":
        selection = kw.pop("select")
        if selection:
            kw["selectors"] = [k.split("/") for k in selection]
    print(getattr(api, cmd.replace("-", "_"))(**kw))
