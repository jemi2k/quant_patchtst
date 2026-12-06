"""Private long-lived child under the qualified CPython 3.8 runtime."""

import base64
import hashlib
import io
from pathlib import Path
import sys
import types

# -I prevents importing modules from a caller's working directory.
root = Path(__file__).resolve().parents[1]
package = types.ModuleType("quant_patchtst")
package.__path__ = [str(root)]
sys.modules["quant_patchtst"] = package
if not (root / "_research").is_dir():
    sys.path.insert(0, str(root.parent))

import numpy as np
from quant_patchtst.training.common import ref
from quant_patchtst.workstation.protocol import decode, frame, LIMIT

bars = ref("data_engine.bars")
defs = ref("data_engine.dib_configs")
KERNEL = hashlib.sha256(
    Path(bars.__file__).read_bytes() + Path(defs.__file__).read_bytes()
).hexdigest()


class Stream:
    def __init__(self, cfg, state=None):
        self.p = bars._resolve_params(defs.get_config(cfg))
        self.cfg = cfg
        win, k = self.p["expected_imbalance_window"], self.p["num_prev_bars"]
        self.args = (
            win,
            self.p["exp_ticks_init"],
            self.p["min_bar_size"],
            self.p["max_bar_size"],
            k,
        )
        self.s = [
            0.0,
            0,
            self.p["E_T_init"],
            np.nan,
            np.zeros(win),
            0,
            0,
            np.zeros(k),
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
        ]
        if state is not None:
            with np.load(
                io.BytesIO(base64.b64decode(state, validate=True)), allow_pickle=False
            ) as f:
                for i, initial in enumerate(self.s):
                    value = f[str(i)]
                    if value.shape != np.shape(initial) or value.dtype != (
                        np.dtype("int64")
                        if isinstance(initial, int)
                        else np.asarray(initial).dtype
                    ):
                        raise ValueError("incompatible DIB checkpoint")
                    self.s[i] = value if value.ndim else value.item()

    def snapshot(self):
        buf = io.BytesIO()
        np.savez(
            buf,
            **{
                str(i): np.int64(x) if isinstance(x, int) else x
                for i, x in enumerate(self.s)
            },
        )
        return base64.b64encode(buf.getvalue()).decode()

    def apply(self, inputs):
        before = self.s
        ordinal = before[6] - before[1]
        index = before[8]
        out = [
            np.empty(
                len(inputs[0]),
                dtype=np.int64
                if field.type.bit_width == 64 and str(field.type) == "int64"
                else np.float64,
            )
            for field in bars.BAR_SCHEMA
        ]
        v = bars._dib_batch(*inputs, *before, *out, *self.args)
        self.s = [*v[:4], before[4], *v[4:6], before[7], *v[6:14]]
        closed = []
        for row in zip(*(a[: v[14]].tolist() for a in out)):
            b = dict(zip(bars.BAR_SCHEMA.names, row))
            b.update(
                idx=index,
                first_ordinal=ordinal,
                last_ordinal=ordinal + b["num_trades"] - 1,
            )
            closed.append(b)
            index += 1
            ordinal += b["num_trades"]
        s = self.s
        return dict(
            bars=closed,
            trades=s[6],
            completed=s[8],
            count=s[1],
            theta=s[0],
            expected_ticks=s[2],
            threshold=None if np.isnan(s[3]) else s[2] * abs(s[3]),
            open=s[9] if s[1] else None,
            high=s[10] if s[1] else None,
            low=s[11] if s[1] else None,
            volume=s[12],
            quote_volume=s[13],
            open_time=s[14] if s[1] else None,
            close_time=s[15] if s[1] else None,
        )


def main():
    defs.check_environment()
    defs.validate_methodology()
    streams = {}

    def send(msg):
        sys.stdout.buffer.write(frame(msg))
        sys.stdout.buffer.flush()

    send(
        dict(
            type="ready",
            kernel=KERNEL,
            configs=list(defs.CONFIGS),
            warmup=defs.EXP_NUM_TICKS_INIT,
        )
    )
    while True:
        line = sys.stdin.buffer.readline(LIMIT + 1)
        if not line:
            break
        m = decode(line)
        sid, op = m["stream"], m["op"]
        if op == "restore":
            states = m["states"]
            if states and (set(states) != set(defs.CONFIGS) or m["kernel"] != KERNEL):
                raise ValueError("checkpoint kernel or roster mismatch")
            streams[sid] = {cfg: Stream(cfg, states.get(cfg)) for cfg in defs.CONFIGS}
            send(dict(id=m["id"], ok=True))
        elif op == "drop":
            streams.pop(sid, None)
            send(dict(id=m["id"], ok=True))
        elif op == "apply":
            rows = m["trades"]
            if not 0 < len(rows) <= 2048:
                raise ValueError("invalid microbatch")
            inputs = [
                np.asarray(c, dtype=d)
                for c, d in zip(
                    zip(*rows), (np.float64, np.float64, np.bool_, np.int64)
                )
            ]
            output = {cfg: stream.apply(inputs) for cfg, stream in streams[sid].items()}
            states = (
                {cfg: stream.snapshot() for cfg, stream in streams[sid].items()}
                if m["checkpoint"]
                else {}
            )
            send(dict(id=m["id"], output=output, states=states))
        else:
            raise ValueError("unknown worker operation")


if __name__ == "__main__":
    main()
