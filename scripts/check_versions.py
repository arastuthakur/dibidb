"""Verify package versions without installing DiBiDB."""

import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", help="Release tag in the form vMAJOR.MINOR.PATCH")
    args = parser.parse_args()
    module = ast.parse((ROOT / "dibidb/__init__.py").read_text(encoding="utf-8"))
    python_version = next(
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
    )
    npm_version = json.loads((ROOT / "npm/package.json").read_text(encoding="utf-8"))["version"]
    if python_version != npm_version:
        parser.error(f"PyPI version {python_version} and npm version {npm_version} differ")
    if args.tag is not None:
        if not re.fullmatch(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", args.tag):
            parser.error("Release tag must be vMAJOR.MINOR.PATCH")
        if args.tag != f"v{python_version}":
            parser.error(f"Release tag {args.tag} does not match package version {python_version}")
    print(f"DiBiDB {python_version}")


if __name__ == "__main__":
    main()
