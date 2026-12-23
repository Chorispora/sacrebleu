"""Regression tests for combining bundled test sets in the CLI."""

import json
import subprocess
import sys

import pytest

from sacrebleu.metrics import BLEU


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_reference_counts(tmp_path, reverse):
    texts = [
        ("single", ["one sent by the train today"], ["one went by the train today"]),
        (
            "double",
            ["another segment has exactly six words", "we also covered a third line"],
            ["a mismatch deliberately changes each word", "a different sequence of words here"],
            ["another segment has exactly six words", "we also covered a third line"],
        ),
    ]
    if reverse:
        texts.reverse()

    primary, secondary, hypotheses, paths = [], [], [], {}
    for name, hyps, first, *extra in texts:
        hypotheses.extend(hyps)
        primary.extend(first)
        secondary.extend(extra[0] if extra else [None] * len(hyps))
        paths[name] = []
        for i, stream in enumerate([first, *extra]):
            path = tmp_path / f"{name}.{i}.txt"
            path.write_text("\n".join(stream) + "\n", encoding="utf-8")
            paths[name].append(str(path))

    input_path = tmp_path / "hypotheses.txt"
    input_path.write_text("\n".join(hypotheses) + "\n", encoding="utf-8")
    fixture = """
import importlib
import json
import sys

cli = importlib.import_module('sacrebleu.sacrebleu')
paths = json.loads(sys.argv.pop(1))
from types import SimpleNamespace
cli.DATASETS.update(dict.fromkeys(paths, SimpleNamespace(langpairs={'en-de': None})))
cli.get_reference_files = lambda name, pair: paths[name]
cli.main()
"""
    result = subprocess.run(
        [sys.executable, "-c", fixture, json.dumps(paths), "-t", ",".join(paths),
         "-l", "en-de", "-i", str(input_path), "-b", "-w", "5", "--no-color"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    expected = BLEU().corpus_score(hypotheses, [primary, secondary]).score
    assert float(result.stdout.strip()) == pytest.approx(expected, abs=0.000005)
