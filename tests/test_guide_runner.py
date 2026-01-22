"""Check the order and safe command vocabulary of the walkthrough runner."""

import runpy
from pathlib import Path

import pytest

guides = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "check_guides.py")
)


def test_repeated_blocks_are_all_run_in_order(tmp_path):
    steps = [
        ("sh", "mkdir bench-run\ncd bench-run"),
        ("python", 'open("count", "w").write("1")'),
        ("jsonl", '{"example":1}'),
        ("sh", "python - <<'PY'\nopen('count', 'a').write('2')\nPY"),
        ("python", 'assert open("count").read() == "12"'),
    ]
    assert guides["run_workflow"](steps, tmp_path) == tmp_path / "bench-run"
    assert (tmp_path / "bench-run" / "count").read_text() == "12"


def test_decoder_guides_reject_report_collisions_across_pages():
    pages = {name: [] for name in guides["DECODER_GUIDES"]}
    pages["stock-models.md"] = [
        ("sh", "slatequant pack-stock dense fit packed > fit.json")
    ]
    pages["stock-inspection.md"] = [
        ("sh", "slatequant inspect-stock dense > inventory.json")
    ]
    pages["benchmarks.md"] = [
        ("sh", "cd bench-run\nslatequant benchmark layer > fit.json")
    ]
    guides["check_decoder_reports"](pages)
    pages["checkpoint-inspection.md"] = [
        (
            "sh",
            "slatequant inspect-checkpoint packed \\\n  --details > 'inventory.json'",
        )
    ]
    with pytest.raises(ValueError, match="stock-inspection.md output inventory.json"):
        guides["check_decoder_reports"](pages)


@pytest.mark.parametrize(
    ("language", "command", "message"),
    [
        ("sh", "cd ..", "Unexpected command"),
        ("sh", "python ../examples/not_a_guide.py", "Unexpected command"),
        ("sh", "slatequant score-stock > ../outside", "report filename"),
        ("sh", "python - <<'PY'\nprint(1)", "Unclosed"),
        ("bash", "echo skip", "language"),
    ],
)
def test_report_unsafe_or_unhandled_guide_blocks(tmp_path, language, command, message):
    with pytest.raises(ValueError, match=message):
        guides["run_workflow"]([(language, command)], tmp_path)
