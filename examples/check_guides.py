"""Check guide links and execute the two self-contained CPU walkthroughs."""

import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^```(\w+)\n(.*?)^```$", re.MULTILINE | re.DOTALL)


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


def run_example(script, folder):
    subprocess.run([sys.executable, "-c", script], cwd=folder, check=True, timeout=90)


def stock_run(script, folder):
    # Use only the documented training and inference commands. The build
    # environment already installed the package and controls its dependencies.
    commands = (line.strip() for line in script.replace("\\\n", " ").splitlines())
    for line in commands:
        args = shlex.split(line)
        if (
            not args
            or args[0] == "export"
            or args[:4] == ["python", "-m", "pip", "install"]
        ):
            continue
        if args == ["cd", "byte-run"]:
            folder /= "byte-run"
            continue
        if args[:2] == ["python", "examples/train_byte_model.py"]:
            args[:2] = [sys.executable, str(ROOT / args[1])]
            subprocess.run(args, cwd=folder, check=True, timeout=90)
            continue
        if args[0] != "quik" or args[-2] != ">" or Path(args[-1]).name != args[-1]:
            raise ValueError(f"Unexpected command in CPU workflow: {line}")
        with (folder / args[-1]).open("xb") as output:
            subprocess.run(
                [sys.executable, "-m", "quik", *args[1:-2]],
                cwd=folder,
                stdout=output,
                check=True,
                timeout=90,
            )
    records = (folder / "generation.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["position"] for line in records] == list(range(16, 20))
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
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        shutil.copyfile(ROOT / "README.md", folder / "README.md")
        for language, code in guides["README.md"]:
            if language == "python":
                run_example(code, folder)
        cpu = dict(guides["stock-models.md"])
        run_example(cpu["python"], stock_run(cpu["sh"], folder))


if __name__ == "__main__":
    main()
