"""Dispatcher restart and qualification adoption tests use only temporary files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from training.matrix import Journal, adopted, bind_qualified, members


class MatrixTests(unittest.TestCase):
    def test_roster(self):
        roster=members()
        self.assertEqual(len(roster),420)
        self.assertEqual(len(set(roster)),420)
        self.assertEqual(sum(adopted(c,p) for c,p,t in roster),6)

    def test_adoption(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            source=base/"qualification"
            source.mkdir()
            (source/"completion.json").write_text("{}")
            ref=base/"primary"/"long"
            bind_qualified(ref,source)
            bind_qualified(ref,source)
            self.assertEqual(ref.resolve(),source.resolve())
            with self.assertRaises(ValueError):
                bind_qualified(source,source)

    def test_interrupted_journal(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            journal=Journal(base)
            entry=dict(dib_config="fixed5k",split="G1-G2",condition="long",attempt="1",
                       mode="verify",event="start",utc="2026-11-25T00:00:00Z")
            journal.record(entry)
            with journal.path.open("ab") as f:
                f.write(b'{"torn')
            recovered=Journal(base)
            history=[json.loads(s) for s in recovered.path.read_text().splitlines()]
            self.assertEqual([e["event"] for e in history],["start","interrupted"])
            with recovered.attempt("fixed5k",(1,2),"long","adopt"):
                pass
            self.assertEqual(len(Journal(base).passed),1)
