"""Fail if any committed Jupyter notebook still contains outputs.

Outputs make a one-line change look like thousands of lines in a pull request, and they can leak data.
See "Notebooks" in CONTRIBUTING.md for how to clear them.
"""

import json
import subprocess
import sys


def main() -> int:
    listed = subprocess.run(["git", "ls-files", "-z", "--", "*.ipynb"], capture_output=True, text=True, check=True)
    paths = [path for path in listed.stdout.split("\0") if path]
    problems = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                notebook = json.load(f)
        except (OSError, ValueError) as error:
            problems.append(f"{path}: can't be read as a notebook ({error})")
            continue
        cells = [
            str(number)
            for number, cell in enumerate(notebook.get("cells", []), start=1)
            if cell.get("cell_type") == "code" and cell.get("outputs")
        ]
        if cells:
            problems.append(f"{path}: cell(s) {', '.join(cells)} still have outputs")

    for problem in problems:
        print(problem)
    if problems:
        print("\nClear the outputs, commit, and push again. See \"Notebooks\" in CONTRIBUTING.md.")
        return 1
    print(f"Checked {len(paths)} notebook(s), none have outputs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
