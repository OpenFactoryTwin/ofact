#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_docs.py
Erzeugt eine Markdown-Dokumentation (API-Referenz + Diagramme) aus Docstrings.

Features
- Durchsucht rekursiv alle .py-Dateien (ausgenommen venv/.git/__pycache__/build/dist/site-packages)
- Extrahiert: Modul-, Klassen-, Methoden- und Funktions-Docstrings
- Erstellt Mermaid-Klassendiagramm (Vererbung + einfache Komposition)
- Erstellt Mermaid-Call-Graph (Top-N Knoten nach Grad)
- Schreibt Markdown in: docs/README.md + docs/modules/<paket.modul>.md

Nur Standardbibliothek, keine externen Dependencies.
"""

import re
import ast
import textwrap
import argparse
import datetime as dt

from pathlib import Path
from dataclasses import dataclass, field
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

# ------------------------------
# Konfiguration / Filter
# ------------------------------

SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "site-packages",
    "dist",
    "build",
    "venv",
    ".venv",
    "tests",
    "docs",
    ".mypy_cache",
    ".pytest_cache",
}
VALID_EXT = {".py"}


# ------------------------------
# Datenstrukturen
# ------------------------------


@dataclass
class FuncInfo:
    name: str
    qualname: str
    doc: str
    module: str
    is_method: bool = False
    calls: Set[str] = field(default_factory=set)


@dataclass
class ClassInfo:
    name: str
    module: str
    bases: List[str]
    doc: str
    methods: Dict[str, FuncInfo] = field(default_factory=dict)


@dataclass
class ModuleInfo:
    modname: str
    path: Path
    doc: str
    classes: Dict[str, ClassInfo] = field(default_factory=dict)
    functions: Dict[str, FuncInfo] = field(default_factory=dict)


# ------------------------------
# Hilfsfunktionen AST
# ------------------------------


def dotted_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    return ".".join(rel.parts)


def get_name(n: ast.AST) -> Optional[str]:
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        base = get_name(n.value)
        return f"{base}.{n.attr}" if base else n.attr
    if isinstance(n, ast.Call):
        return get_name(n.func)
    if isinstance(n, ast.Subscript):
        return get_name(n.value)
    if isinstance(n, ast.Str):  # Py<3.8
        return n.s
    return None


def extract_attr_targets(target: ast.AST) -> List[str]:
    names: List[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, ast.Attribute):
        names.append(target.attr)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(extract_attr_targets(elt))
    return names


# ------------------------------
# Parser / Analyzer
# ------------------------------


@dataclass
class ProjectModel:
    modules: Dict[str, ModuleInfo] = field(default_factory=dict)
    class_index: Dict[str, ClassInfo] = field(default_factory=dict)
    func_index: Dict[str, FuncInfo] = field(default_factory=dict)
    all_classes_fqn: Set[str] = field(default_factory=set)
    inheritance_edges: Set[Tuple[str, str]] = field(
        default_factory=set
    )  # (child_fqn, base_fqn)
    composition_edges: Set[Tuple[str, str]] = field(
        default_factory=set
    )  # (owner_fqn, part_fqn)
    call_edges: Set[Tuple[str, str]] = field(
        default_factory=set
    )  # (caller_fqn, callee_fqn)


def list_py_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_dir():
            if p.name in SKIP_DIR_NAMES:
                # skip subtree
                dirs = list(p.iterdir())
                continue
            else:
                continue
        if p.suffix in VALID_EXT:
            # skip if in a skipped ancestor
            if any(part in SKIP_DIR_NAMES for part in p.parts):
                continue
            files.append(p)
    return files


def parse_project(project_root: Path, include_private: bool) -> ProjectModel:
    model = ProjectModel()

    def add_module(path: Path) -> Optional[ModuleInfo]:
        try:
            src = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                src = path.read_text(encoding="latin-1")
            except Exception:
                return None
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return None

        modname = dotted_name(path, project_root)
        mi = ModuleInfo(modname=modname, path=path, doc=ast.get_docstring(tree) or "")
        model.modules[modname] = mi

        current_class: Optional[ClassInfo] = None
        current_func: Optional[FuncInfo] = None

        class Analyzer(ast.NodeVisitor):
            def visit_ClassDef(self, node: ast.ClassDef):
                bases = []
                for b in node.bases:
                    nm = get_name(b)
                    if nm:
                        bases.append(nm.split(".")[-1])
                ci = ClassInfo(
                    name=node.name,
                    module=modname,
                    bases=bases,
                    doc=ast.get_docstring(node) or "",
                )
                mi.classes[node.name] = ci
                fqcn = f"{modname}.{node.name}"
                model.class_index[fqcn] = ci
                model.all_classes_fqn.add(fqcn)
                for base in bases:
                    model.inheritance_edges.add((fqcn, base))  # resolve später
                nonlocal current_class
                prev = current_class
                current_class = ci
                self.generic_visit(node)
                current_class = prev

            def _accept_name(self, name: str) -> bool:
                if include_private:
                    return True
                return not name.startswith("_")

            def visit_FunctionDef(self, node: ast.FunctionDef):
                nonlocal current_func, current_class
                # Skip private if not desired
                if not self._accept_name(node.name):
                    return
                qualname = f"{modname}.{node.name}"
                is_method = False
                if current_class is not None:
                    qualname = f"{modname}.{current_class.name}.{node.name}"
                    is_method = True
                fi = FuncInfo(
                    name=node.name,
                    qualname=qualname,
                    doc=ast.get_docstring(node) or "",
                    module=modname,
                    is_method=is_method,
                )
                if is_method:
                    current_class.methods[node.name] = fi  # type: ignore[arg-type]
                else:
                    mi.functions[node.name] = fi
                model.func_index[qualname] = fi

                prev = current_func
                current_func = fi
                self.generic_visit(node)
                current_func = prev

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
                # behandeln wie normale Funktion
                self.visit_FunctionDef(node)  # type: ignore[arg-type]

            def visit_Assign(self, node: ast.Assign):
                # einfache Kompositionserkennung: in Klasse wird attr = ClassName(...) zugewiesen
                nonlocal current_class
                if current_class is not None:
                    call_name = None
                    if isinstance(node.value, ast.Call):
                        call_name = get_name(node.value.func)
                    elif isinstance(node.value, ast.Name):
                        call_name = node.value.id
                    if call_name:
                        targets: List[str] = []
                        for t in node.targets:
                            targets.extend(extract_attr_targets(t))
                        tgt_simple = call_name.split(".")[-1]
                        model.composition_edges.add(
                            (f"{modname}.{current_class.name}", tgt_simple)
                        )
                self.generic_visit(node)

            def visit_Call(self, node: ast.Call):
                nonlocal current_func
                if current_func is not None:
                    callee = get_name(node.func)
                    if callee:
                        current_func.calls.add(callee)
                self.generic_visit(node)

        Analyzer().visit(tree)
        return mi

    for py in list_py_files(project_root):
        add_module(py)

    # Auflösen von Basis-/Kompositionsnamen (simple -> FQCN, wenn auffindbar)
    simple_to_fqn: Dict[str, List[str]] = defaultdict(list)
    for fqn in model.all_classes_fqn:
        simple = fqn.split(".")[-1]
        simple_to_fqn[simple].append(fqn)

    resolved_inherit: Set[Tuple[str, str]] = set()
    for child_fqn, base_simple in model.inheritance_edges:
        cands = simple_to_fqn.get(base_simple, [])
        if cands:
            # bevorzugt gleiches Packagepräfix
            pref = [t for t in cands if t.split(".")[0] == child_fqn.split(".")[0]]
            base_fqn = pref[0] if pref else cands[0]
            resolved_inherit.add((child_fqn, base_fqn))
    model.inheritance_edges = resolved_inherit

    resolved_comp: Set[Tuple[str, str]] = set()
    for owner_fqn, part_simple in model.composition_edges:
        cands = simple_to_fqn.get(part_simple, [])
        if cands:
            resolved_comp.add((owner_fqn, cands[0]))
    model.composition_edges = resolved_comp

    # Call-Graph auflösen (simple Funktionsnamen -> FQNs, wenn eindeutig)
    name_to_fqns: Dict[str, Set[str]] = defaultdict(set)
    for fq, fi in model.func_index.items():
        name_to_fqns[fq.split(".")[-1]].add(fq)

    def resolve_call(simple_or_attr: str) -> Optional[str]:
        simple = simple_or_attr.split(".")[-1]
        cands = name_to_fqns.get(simple)
        if cands and len(cands) == 1:
            return next(iter(cands))
        return None

    for fq, fi in model.func_index.items():
        for cal in fi.calls:
            tgt = resolve_call(cal)
            if tgt:
                model.call_edges.add((fq, tgt))

    return model


# ------------------------------
# Markdown Renderer
# ------------------------------


def md_escape(s: str) -> str:
    return s.replace("<", "&lt;").replace(">", "&gt;")


def shorten(s: str, n: int = 1200) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + " …"


def render_module_page(mi: ModuleInfo, out_dir: Path) -> str:
    """Schreibt eine Seite pro Modul."""
    lines: List[str] = []
    lines.append(f"# Modul `{mi.modname}`\n")
    if mi.doc:
        lines.append(textwrap.dedent(mi.doc).strip() + "\n")

    if mi.classes:
        lines.append("## Klassen\n")
        for cname, ci in sorted(mi.classes.items()):
            lines.append(f"### `{cname}`\n")
            bases = ", ".join(ci.bases) if ci.bases else "object"
            lines.append(f"**Basisklassen:** {md_escape(bases)}\n")
            if ci.doc:
                lines.append(shorten(textwrap.dedent(ci.doc)) + "\n")
            if ci.methods:
                lines.append("#### Methoden\n")
                lines.append("| Methode | Beschreibung |")
                lines.append("|---|---|")
                for mname, mfi in sorted(ci.methods.items()):
                    doc = shorten(textwrap.dedent(mfi.doc))
                    lines.append(f"| `{mname}()` | {md_escape(doc)} |")
                lines.append("")
    if mi.functions:
        lines.append("## Modul-Funktionen\n")
        lines.append("| Funktion | Beschreibung |")
        lines.append("|---|---|")
        for fname, ffi in sorted(mi.functions.items()):
            doc = shorten(textwrap.dedent(ffi.doc))
            lines.append(f"| `{fname}()` | {md_escape(doc)} |")
        lines.append("")

    # Schreiben
    out_path = out_dir / f"{mi.modname.replace('.', '_')}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path.name


def render_class_mermaid(model: ProjectModel, max_nodes: int = 200) -> str:
    """
    Mermaid classDiagram: zeigt Klassen (bis max_nodes) + Beziehungen.
    Vererbung: Child <|-- Base
    Komposition: A *-- B
    """
    # Knotenmenge bestimmen (reduziere ggf. auf solche mit Kanten)
    nodes: Set[str] = set()
    for a, b in model.inheritance_edges | model.composition_edges:
        nodes.add(a)
        nodes.add(b)
    if not nodes:
        nodes = set(model.all_classes_fqn)

    if len(nodes) > max_nodes:
        # Reduziere auf die ersten max_nodes alphabetisch (einfach und deterministisch)
        nodes = set(sorted(nodes)[:max_nodes])

    lines = ["```mermaid", "classDiagram"]

    # Klassen deklarieren
    for fqn in sorted(nodes):
        simple = fqn.split(".")[-1]
        lines.append(f"    class {simple}")

    # Vererbung
    for child, base in sorted(model.inheritance_edges):
        c = child.split(".")[-1]
        b = base.split(".")[-1]
        if child in nodes and base in nodes:
            lines.append(f"    {c} <|-- {b}")

    # Komposition
    for owner, part in sorted(model.composition_edges):
        o = owner.split(".")[-1]
        p = part.split(".")[-1]
        if owner in nodes and part in nodes:
            lines.append(f"    {o} *-- {p}")

    lines.append("```")
    return "\n".join(lines)


def render_callgraph_mermaid(model: ProjectModel, top_n: int = 25) -> str:
    """
    Mermaid flowchart: Top-N Knoten nach Knotengrad (ein- + ausgehend).
    """
    deg = Counter()
    for a, b in model.call_edges:
        deg[a] += 1
        deg[b] += 1

    top = [fq for fq, _ in deg.most_common(top_n)]
    if not top:
        return "> (Kein Call‑Graph ermittelt.)"

    idx = {fq: i for i, fq in enumerate(top)}
    lines = ["```mermaid", "flowchart LR"]
    # Knoten definieren
    for fq in top:
        label = fq.split(".")[-1]
        safe = re.sub(r"[^A-Za-z0-9_]", "_", label)
        lines.append(f"    n{idx[fq]}[{safe}]")

    # Kanten (nur wenn beide in Top)
    for a, b in model.call_edges:
        if a in idx and b in idx:
            lines.append(f"    n{idx[a]} --> n{idx[b]}")

    lines.append("```")
    return "\n".join(lines)


def write_index_md(model: ProjectModel, out_root: Path, project_root: Path, top_n: int):
    modules_dir = out_root / "modules"
    modules_dir.mkdir(parents=True, exist_ok=True)

    # Modul-Seiten
    toc_entries: List[Tuple[str, str]] = []  # (modname, relpath)
    for modname in sorted(model.modules.keys()):
        page = render_module_page(model.modules[modname], modules_dir)
        toc_entries.append((modname, f"modules/{page}"))

    # README / Index
    title = f"# Projekt‑Dokumentation\n"
    meta = f"*Erzeugt am {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} aus* `{project_root}`\n\n"
    summary = "Diese Dokumentation wurde automatisch aus Docstrings generiert und enthält eine API‑Referenz aller Python‑Module sowie Diagramme.\n\n"

    # Diagramme
    class_diag = render_class_mermaid(model)
    callgraph = render_callgraph_mermaid(model, top_n=top_n)

    lines: List[str] = [title, meta, summary, "## Übersicht", ""]
    for mod, rel in toc_entries:
        lines.append(f"- [{mod}]({rel})")
    lines.append("\n---\n")
    lines.append("## Klassendiagramm (Mermaid)\n")
    lines.append(class_diag)
    lines.append("\n")
    lines.append("## Call‑Graph (Mermaid, Top‑Knoten)\n")
    lines.append(callgraph)
    lines.append("\n")

    (out_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------
# CLI
# ------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generiere Markdown‑Dokumentation aus Docstrings."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default="../",
        help="Projektwurzel (wo die .py Dateien liegen)",
    )
    parser.add_argument("--out", type=str, default=".", help="Ausgabeordner (Markdown)")
    parser.add_argument(
        "--include-private",
        action="store_true",
        help="Auch _private Klassen/Methoden/Funktionen aufnehmen",
    )
    parser.add_argument(
        "--top-n", type=int, default=50, help="Top-N Knoten im Call‑Graph"
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    model = parse_project(project_root, include_private=args.include_private)
    write_index_md(model, out_root, project_root, top_n=args.top_n)

    print(f"[OK] Markdown-Doku erzeugt in: {out_root}")
    print("      - README.md (mit Mermaid-Diagrammen)")
    print("      - modules/*.md (API pro Modul)")


if __name__ == "__main__":
    main()
