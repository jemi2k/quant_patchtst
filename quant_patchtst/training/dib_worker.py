"""Python 3.8 worker. Run under the qualified numerical environment only."""

import hashlib
import json
import sys
import platform
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import numba
import llvmlite


def build(tape, output, configs):
    from quant_patchtst.training.common import ref

    bars, replay, defs = (
        ref("data_engine." + name) for name in ("bars", "dib_replay", "dib_configs")
    )
    defs.check_environment()
    defs.validate_methodology()
    for cfg in configs:
        p = bars._resolve_params(defs.get_config(cfg))
        win, init, k = (
            p["expected_imbalance_window"],
            p["exp_ticks_init"],
            p["num_prev_bars"],
        )
        params = (win, init, p["min_bar_size"], p["max_bar_size"], k)

        def initial():
            return [
                0.0,
                0,
                p["E_T_init"],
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

        states = [initial(), initial()]
        flags = [-1, 0, 0, np.zeros(16, np.int64), 0, 0, -1]
        prefix = output / cfg
        prefix.mkdir()
        n = closed = 0
        with pq.ParquetWriter(
            prefix / "bars.parquet", bars.BAR_SCHEMA, compression="zstd"
        ) as writer:
            for batch in pq.ParquetFile(tape).iter_batches(batch_size=65536):
                a = [
                    batch.column(name).to_numpy(zero_copy_only=False)
                    for name in ("price", "quantity", "aggressor", "event_time_ms")
                ]
                a[2] = a[2] < 0
                arrays = []
                for j, kernel in enumerate((bars._dib_batch, replay._replay_batch)):
                    state = states[j]
                    out = [
                        np.empty(
                            len(batch), np.int64 if f.type == pa.int64() else np.float64
                        )
                        for f in bars.BAR_SCHEMA
                    ]
                    inp = (
                        a
                        if j == 0
                        else a + [np.arange(n, n + len(batch), dtype=np.int64)]
                    )
                    result = kernel(*inp, *state, *out, *params, *(flags if j else ()))
                    if j:
                        flags = [*result[15:18], flags[3], *result[18:]]
                    size = result[14]
                    states[j] = [
                        *result[:4],
                        state[4],
                        *result[4:6],
                        state[7],
                        *result[6:14],
                    ]
                    arrays.append([v[:size] for v in out])
                for a1, a2 in zip(*arrays):
                    if not np.isfinite(a1).all():
                        raise ValueError("nonfinite DIB field")
                    if a1.dtype.kind == "i":
                        np.testing.assert_array_equal(a1, a2)
                    else:
                        np.testing.assert_allclose(a1, a2, rtol=1e-9, atol=1e-12)
                writer.write_table(
                    pa.Table.from_arrays(arrays[0], schema=bars.BAR_SCHEMA)
                )
                closed += int(arrays[0][9].sum())
                n += len(batch)
        state = states[0]
        for i in range(len(state)):
            np.testing.assert_allclose(
                state[i], states[1][i], rtol=1e-9, atol=1e-12, equal_nan=True
            )
        if flags[1] or flags[2] or flags[5]:
            raise ValueError("independent replay found an execution ordering error")
        if not closed + state[1] == n:
            raise ValueError("tail accounting failed")
        np.savez(
            prefix / "state.npz",
            **dict(
                zip(
                    (
                        "theta",
                        "T",
                        "E_T",
                        "E_x",
                        "imb_buf",
                        "imb_write",
                        "imb_count",
                        "bar_len",
                        "num_bars",
                        "open",
                        "high",
                        "low",
                        "volume",
                        "quote_volume",
                        "open_time",
                        "close_time",
                    ),
                    state,
                )
            ),
        )
        tail = dict(
            num_trades=state[1],
            imbalance=state[0],
            volume=state[12],
            quote_volume=state[13],
            open_time=state[14] if state[1] else None,
            close_time=state[15] if state[1] else None,
        )
        (prefix / "dib.json").write_text(
            json.dumps(
                dict(
                    config=p,
                    rows=n,
                    closed_trades=closed,
                    bars=state[8],
                    tail=tail,
                    independent_replay="PASS",
                    kernel_sha256={
                        module.__name__.split(".")[-1]: hashlib.sha256(
                            Path(module.__file__).read_bytes()
                        ).hexdigest()
                        for module in (bars, replay)
                    },
                    runtime=dict(
                        python=platform.python_version(),
                        numpy=np.__version__,
                        numba=numba.__version__,
                        llvmlite=llvmlite.__version__,
                        pyarrow=pa.__version__,
                    ),
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    # Expose this package's code, never the modern interpreter's binary dependencies.
    import types

    pkg = types.ModuleType("quant_patchtst")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules["quant_patchtst"] = pkg
    if not (Path(pkg.__path__[0]) / "_research").exists():
        sys.path.append(str(Path(pkg.__path__[0]).parent))  # source checkout
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
