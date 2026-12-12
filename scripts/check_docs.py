"""Check local links and compile documentation examples without executing them."""

import ast
import json
import re
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(None)
def source_arguments(module, name):
    """Read signatures through explicit re-exports without optional dependencies."""
    path = ROOT.joinpath("src", *module.split("."))
    package = module
    if path.is_dir():
        path = path / "__init__.py"
    else:
        path = path.with_suffix(".py")
        package = module.rpartition(".")[0]
    if not path.is_file():
        return None
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node.args
        if isinstance(node, ast.ClassDef) and node.name == name:
            return next(
                (
                    m.args
                    for m in node.body
                    if isinstance(m, ast.FunctionDef) and m.name == "__init__"
                ),
                None,
            )
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                if (item.asname or item.name) == name:
                    origin = resolve_name(
                        "." * node.level + (node.module or ""), package
                    )
                    if origin.startswith("brainmodelkit"):
                        return source_arguments(origin, item.name)
    return None


def check_example(code, location, imports):
    """Compile a snippet and check statically identifiable package calls."""
    compile(code, location, "exec")
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[0] == "brainmodelkit":
                    alias = item.asname or "brainmodelkit"
                    imports[alias] = (item.name if item.asname else alias, "")
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "brainmodelkit"
        ):
            for item in node.names:
                imports[item.asname or item.name] = (node.module, item.name)
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        parts = ast.unparse(call.func).split(".")
        if parts[0] not in imports or not all(part.isidentifier() for part in parts):
            continue
        module, name = imports[parts[0]]
        if len(parts) > 1:
            module = ".".join(filter(None, (module, name, *parts[1:-1])))
            name = parts[-1]
        args = source_arguments(module, name)
        if args is None:
            continue
        positional = [arg.arg for arg in args.args]
        allowed = set(positional) | {arg.arg for arg in args.kwonlyargs}
        required = set(positional[: len(positional) - len(args.defaults)])
        required.update(
            arg.arg
            for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)
            if default is None
        )
        required.discard("self")
        given = {kw.arg for kw in call.keywords}
        error = ""
        if call.args:
            error = "use explicit keywords"
        elif not args.kwarg and given - allowed - {None}:
            error = f"unknown keywords {given - allowed - {None}}"
        elif None not in given and required - given:
            error = f"missing keywords {required - given}"
        if error:
            raise ValueError(f"{location}, line {call.lineno}: {name}: {error}")
        defaults = dict(
            zip(
                positional[len(positional) - len(args.defaults) :],
                args.defaults,
                strict=True,
            )
        )
        defaults.update(
            (arg.arg, value)
            for arg, value in zip(args.kwonlyargs, args.kw_defaults, strict=True)
        )
        lines = code.splitlines()
        for keyword in call.keywords:
            default = defaults.get(keyword.arg)
            if default is None:
                continue
            comment = lines[keyword.end_lineno - 1][keyword.end_col_offset :]
            match = re.search(r"\bdefault\s*=\s*(.+?)\.\s*$", comment, re.I)
            if not match:
                continue
            try:
                expected = ast.literal_eval(default)
                documented = ast.literal_eval(match[1])
            except (SyntaxError, ValueError):
                continue  # A named constant or prose needs a manual check.
            if documented != expected or type(documented) is not type(expected):
                raise ValueError(
                    f"{location}, line {keyword.lineno}: {name}.{keyword.arg} "
                    f"documents {documented!r}, signature uses {expected!r}"
                )


def headings(text):
    """GitHub-style IDs, including duplicate suffixes and explicit HTML anchors."""
    plain = re.sub(r"```.*?```", "", text, flags=re.S)
    result = set(re.findall(r"<a\s+(?:id|name)=[\"\']([^\"\']+)", plain))
    counts = {}
    for title in re.findall(r"^#{1,6} (.+)$", plain, re.M):
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        result.add(slug + (f"-{count}" if count else ""))
    return result


def markdown_files():
    return sorted(
        {
            *ROOT.glob("*.md"),
            *ROOT.joinpath("docs").rglob("*.md"),
            *ROOT.joinpath("examples").rglob("*.md"),
        }
    )


def main():
    failures, checked = [], 0
    files = markdown_files()
    anchors = {
        path.resolve(): headings(path.read_text(encoding="utf-8")) for path in files
    }
    for path in files:
        text = path.read_text(encoding="utf-8")
        imports = {}
        for block in re.finditer(r"^```python\s*\n(.*?)^```", text, re.M | re.S):
            line = text.count("\n", 0, block.start(1)) + 1
            check_example(block[1], f"{path.relative_to(ROOT)} (line {line})", imports)
        for link in re.findall(r"\]\(([^\s)]+)\)", text):
            url = urlsplit(link.strip("<>"))
            if url.scheme or url.netloc:
                prefix = "/Celso-RQ-Valle/BrainModelKit"
                if url.netloc != "github.com" or not url.path.startswith(prefix):
                    continue
                tail = url.path[len(prefix) :]
                if tail.startswith("/blob/main/") or tail.startswith("/tree/main/"):
                    target = ROOT / unquote(tail.split("/", 3)[3])
                elif tail in ("", "/"):
                    target = ROOT / "README.md"
                else:
                    continue  # Issue/release URLs are not repository files.
            else:
                target = path.parent / unquote(url.path) if url.path else path
            checked += 1
            target = target.resolve()
            if not target.exists():
                failures.append(f"{path.relative_to(ROOT)}: missing {link}")
            elif url.fragment and target.suffix == ".md":
                target_anchors = anchors.get(target)
                if target_anchors is None:
                    target_anchors = headings(target.read_text(encoding="utf-8"))
                if unquote(url.fragment) not in target_anchors:
                    failures.append(f"{path.relative_to(ROOT)}: missing anchor {link}")
    if failures:
        raise SystemExit("\n".join(failures))
    for path in ROOT.joinpath("examples").rglob("*.py"):
        check_example(path.read_text(encoding="utf-8"), str(path), {})
    for path in ROOT.joinpath("notebooks").rglob("*.ipynb"):
        notebook = json.loads(path.read_bytes())
        imports = {}
        for number, cell in enumerate(notebook["cells"], start=1):
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                # IPython's kernel-local package installer is a line magic.
                code = re.sub(r"^%pip install .+$", "pass", code, flags=re.M)
                check_example(code, f"{path.name} (cell {number})", imports)
    print(f"Checked {checked} repository links in {len(files)} Markdown files.")


if __name__ == "__main__":
    main()
