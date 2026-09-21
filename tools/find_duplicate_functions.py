"""Find identical function bodies, ignoring docstrings, comments and locations.

Run: python tools/find_duplicate_functions.py
Matches are candidates for review, not proof of interchangeable physics.
"""
import ast
from collections import defaultdict
from pathlib import Path


def find_duplicates(root):
    groups = defaultdict(list)
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = list(node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            if sum(1 for statement in body for _ in ast.walk(statement)) < 60:
                continue
            signature = ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)
            groups[signature].append(f"{path.relative_to(root)}:{node.lineno} {node.name}")
    return [locations for locations in groups.values() if len(locations) > 1]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "shellpy"
    groups = find_duplicates(root)
    for locations in groups:
        print("\n".join(locations), end="\n\n")
    print(f"{len(groups)} candidate groups")
