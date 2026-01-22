"""Check guide links and execute self-contained CPU walkthroughs."""

import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^```(\w+)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
DECODER_GUIDES = (
    "stock-inspection.md",
    "checkpoint-inspection.md",
    "text-data.md",
    "token-splits.md",
    "input-profiles.md",
    "stock-smoothing.md",
    "distribution-comparison.md",
)


def snippets(path):
    text = path.read_text(encoding="utf-8")
    found = FENCE.findall(text)
    prose = FENCE.sub("", text)
    if "```" in prose:
        raise ValueError(f"{path.name} has a malformed or unclosed code block")
    for link in re.findall(r"\]\(([^)]+)\)", prose):
        if link.startswith(("http://", "https://")):
            continue
        filename, _, fragment = link.partition("#")
        target = (path.parent / filename).resolve() if filename else path
        if not target.is_relative_to(ROOT) or not target.is_file():
            raise ValueError(f"Broken local link in {path.name}: {link}")
        if fragment:
            body = FENCE.sub("", target.read_text(encoding="utf-8"))
            headings = re.findall(r"^#{1,6} (.+)$", body, flags=re.MULTILINE)
            anchors = {
                re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                for title in headings
            }
            if fragment not in anchors:
                raise ValueError(f"Missing heading in {path.name}: {link}")
    for language, code in found:
        if language == "python":
            ast.parse(code, filename=path.name)
        elif language == "jsonl":
            for line in code.splitlines():
                json.loads(line)
    return found


def check_decoder_reports(guides):
    """Catch collisions in byte-run before training the example model."""
    reports = {}
    for page in ("stock-models.md", *DECODER_GUIDES, "benchmarks.md"):
        for language, code in guides[page]:
            if language != "sh" or "cd bench-run" in code:
                continue
            for line in code.replace("\\\n", " ").splitlines():
                if not line.strip().startswith("slatequant "):
                    continue
                args = shlex.split(line)
                if args[-2] != ">":
                    continue
                name = args[-1]
                if name in reports:
                    raise ValueError(
                        f"{page} would replace {reports[name]} output {name}"
                    )
                reports[name] = page


def run_example(script, folder):
    subprocess.run([sys.executable, "-c", script], cwd=folder, check=True, timeout=90)


def run_steps(script, folder):
    # Use only the documented training and inference commands. The build
    # environment already installed the package and controls its dependencies.
    commands = iter(script.replace("\\\n", " ").splitlines())
    for line in commands:
        args = shlex.split(line)
        if (
            not args
            or args[0] == "export"
            or args[:4] == ["python", "-m", "pip", "install"]
        ):
            continue
        if args == ["mkdir", "bench-run"]:
            (folder / "bench-run").mkdir()
            continue
        if args in (["cd", "byte-run"], ["cd", "bench-run"], ["cd", "allocation-run"]):
            folder /= args[1]
            continue
        if args == ["python", "-", "<<PY"]:
            source = []
            for row in commands:
                if row == "PY":
                    break
                source.append(row)
            else:
                raise ValueError("Unclosed Python input")
            run_example("\n".join(source), folder)
            continue
        if args[:2] == ["python", "examples/train_byte_model.py"]:
            args[:2] = [sys.executable, str(ROOT / args[1])]
            subprocess.run(args, cwd=folder, check=True, timeout=90)
            continue
        if (
            len(args) >= 2
            and args[0] == "python"
            and args[1]
            in {
                "../examples/budget_grid.py",
                "../examples/check_budget_report.py",
                "../examples/precision_frontier.py",
            }
        ):
            command = [sys.executable, str(ROOT / "examples" / Path(args[1]).name)]
            options = args[2:]
        elif len(args) >= 2 and args[0] == "slatequant":
            command = [sys.executable, "-m", "slatequant"]
            options = args[1:]
        else:
            raise ValueError(f"Unexpected command in CPU workflow: {line}")
        out = nullcontext()
        if args[-2] == ">":
            if Path(args[-1]).name != args[-1]:
                raise ValueError("Expected a report filename")
            out = (folder / args[-1]).open("xb")
            options = options[:-2]
        with out as output:
            subprocess.run(
                [*command, *options],
                cwd=folder,
                stdout=output,
                check=True,
                timeout=90,
            )
    return folder


def run_workflow(blocks, folder):
    """Run each shell and Python block in page order, preserving directory changes."""
    for language, script in blocks:
        if language == "sh":
            folder = run_steps(script, folder)
        elif language == "python":
            run_example(script, folder)
        elif language != "jsonl":
            raise ValueError(f"Unexpected CPU workflow language: {language}")
    return folder


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    guides = {
        page.name: snippets(page)
        for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    }
    print(
        f"Checked {len(guides)} guides and {sum(map(len, guides.values()))} code blocks",
        flush=True,
    )
    check_decoder_reports(guides)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        (folder / "examples").mkdir()
        corpus = Path("examples/byte-corpus.txt")
        shutil.copyfile(ROOT / corpus, folder / corpus)
        for name in ("README.md", "cpu.md"):
            for language, code in guides[name]:
                if language == "python":
                    run_example(code, folder)
        (budget_example,) = (
            code
            for language, code in guides["calibration.md"]
            if language == "python" and "estimate_precision_budget(" in code
        )
        run_example(budget_example, folder)
        run_workflow(guides["precision-search.md"], folder)
        decoder = run_workflow(guides["stock-models.md"], folder)
        for name in DECODER_GUIDES:
            run_workflow(guides[name], decoder)
        records = (
            (decoder / "generation.jsonl").read_text(encoding="utf-8").splitlines()
        )
        assert [json.loads(line)["position"] for line in records] == list(range(16, 20))
        layer, checks, chunked = guides["benchmarks.md"]
        run_example(checks[1], run_steps(layer[1], folder))
        run_steps(chunked[1], decoder)
        reports = [
            json.loads((decoder / filename).read_text(encoding="utf-8"))
            for filename in ("timing.json", "chunked.json")
        ]
        assert reports[0]["token_sha256"] == reports[1]["token_sha256"]
        assert reports[0]["prefill_chunk_size"] != reports[1]["prefill_chunk_size"]


if __name__ == "__main__":
    main()
