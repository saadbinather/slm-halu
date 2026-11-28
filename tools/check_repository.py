"""Check source syntax and local documentation without research dependencies."""

import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    sources = sorted((ROOT / "scripts").glob("*.py"))
    sources += sorted((ROOT / "tools").glob("*.py"))
    for path in sources:
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (SyntaxError, UnicodeError) as error:
            errors.append(f"{path.relative_to(ROOT)}: {error}")

    documents = [ROOT / "README.md", ROOT / "scripts/README.md"]
    documents += sorted((ROOT / "docs").rglob("*.md"))
    for path in documents:
        if not path.is_file():
            errors.append(f"Missing documentation: {path.relative_to(ROOT)}")
            continue
        content = path.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", content):
            if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue
            destination = target.split("#", 1)[0]
            if not (path.parent / destination).exists():
                errors.append(f"{path.relative_to(ROOT)}: broken link {target}")
        for filename in set(re.findall(r"scripts/([\w]+\.py)", content)):
            if not (ROOT / "scripts" / filename).is_file():
                errors.append(f"{path.relative_to(ROOT)}: missing script {filename}")

    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(sources)} Python files and {len(documents)} documentation files.")


if __name__ == "__main__":
    main()
