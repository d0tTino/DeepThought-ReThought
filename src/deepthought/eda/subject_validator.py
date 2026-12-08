"""Utilities for enforcing canonical EDA subjects in service wiring."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from deepthought.eda.contracts import CanonicalSubjects, SubjectCanonicals, to_canonical_subject
from deepthought.eda.contracts.subject_registry import get_subject_metadata


@dataclass(frozen=True)
class SubjectViolation:
    location: str
    subject: str
    canonical_subject: str
    reason: str


CANONICAL_SUBJECTS: frozenset[str] = frozenset(
    value
    for name, value in vars(SubjectCanonicals).items()
    if name.isupper() and isinstance(value, str)
)


def is_canonical_subject(subject: str) -> bool:
    return subject in CANONICAL_SUBJECTS


def _resolve_event_subject(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    if value.startswith("EventSubjects."):
        name = value.split(".", 1)[1]
        resolved = getattr(CanonicalSubjects, name, None)
        return resolved if isinstance(resolved, str) else None
    return value


def _binding_violations(entry: Any, location: str) -> list[SubjectViolation]:
    if not isinstance(entry, dict):
        return [SubjectViolation(location, "", "", "binding must be a mapping")]
    violations: list[SubjectViolation] = []
    resolved: dict[str, str] = {}
    for field in ("canonical_subject", "event_subject"):
        if field not in entry:
            continue
        value = entry[field]
        subject = _resolve_event_subject(value) if field == "event_subject" else value
        field_location = f"{location}.{field}"
        if not isinstance(subject, str) or not subject:
            violations.append(
                SubjectViolation(field_location, "", "", "invalid subject reference")
            )
            continue
        metadata = get_subject_metadata(subject)
        canonical = metadata.canonical if metadata else subject
        if not is_canonical_subject(subject):
            violations.append(
                SubjectViolation(
                    field_location, subject, canonical, "non-canonical binding subject"
                )
            )
            continue
        resolved[field] = subject
    if not any(field in entry for field in ("canonical_subject", "event_subject")):
        violations.append(SubjectViolation(location, "", "", "missing subject"))
    explicit = resolved.get("canonical_subject")
    symbolic = resolved.get("event_subject")
    if explicit and symbolic and explicit != symbolic:
        violations.append(
            SubjectViolation(location, symbolic, explicit, "binding subjects disagree")
        )
    expected = explicit or symbolic or ""
    aliases = entry.get("legacy_aliases", [])
    if not isinstance(aliases, list):
        violations.append(
            SubjectViolation(f"{location}.legacy_aliases", "", expected, "aliases must be a list")
        )
        return violations
    seen: set[str] = set()
    for index, alias in enumerate(aliases):
        alias_location = f"{location}.legacy_aliases[{index}]"
        metadata = get_subject_metadata(alias) if isinstance(alias, str) else None
        if not metadata or metadata.canonical == alias or metadata.canonical != expected:
            violations.append(
                SubjectViolation(
                    alias_location, alias if isinstance(alias, str) else "",
                    expected, "alias does not map to binding subject",
                )
            )
        elif alias in seen:
            violations.append(
                SubjectViolation(alias_location, alias, expected, "duplicate legacy alias")
            )
        if isinstance(alias, str):
            seen.add(alias)
    return violations


def validate_service_bindings(config: str | Path | dict[str, Any]) -> list[SubjectViolation]:
    if isinstance(config, (str, Path)):
        data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    else:
        data = config
    if not isinstance(data, dict):
        return [SubjectViolation("service_bindings", "", "", "configuration must be a mapping")]
    bindings = data.get("service_bindings", {})
    if not isinstance(bindings, dict):
        return [SubjectViolation("service_bindings", "", "", "service bindings must be a mapping")]
    violations: list[SubjectViolation] = []
    for service, binding in bindings.items():
        if not isinstance(binding, dict):
            violations.append(
                SubjectViolation(str(service), "", "", "service binding must be a mapping")
            )
            continue
        for direction in ("subscribe", "publish"):
            entries = binding.get(direction, [])
            if not isinstance(entries, list):
                violations.append(
                    SubjectViolation(f"{service}.{direction}", "", "", "bindings must be a list")
                )
                continue
            for idx, entry in enumerate(entries):
                violations.extend(_binding_violations(entry, f"{service}.{direction}[{idx}]"))
    return violations


class _ServiceSubjectVisitor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.violations: list[SubjectViolation] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name) and node.value.id == "EventSubjects":
            subject = getattr(CanonicalSubjects, node.attr, None)
            if isinstance(subject, str):
                canonical = to_canonical_subject(subject)
                if subject != canonical or not is_canonical_subject(subject):
                    self.violations.append(SubjectViolation(f"{self.path}:{node.lineno}", subject, canonical, "non-canonical service subject"))
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and (node.value.startswith("dtr.") or node.value == "chat.raw"):
            canonical = to_canonical_subject(node.value)
            if node.value != canonical and canonical in CANONICAL_SUBJECTS:
                self.violations.append(SubjectViolation(f"{self.path}:{node.lineno}", node.value, canonical, "legacy literal service subject"))
        self.generic_visit(node)


def validate_service_modules(paths: Iterable[str | Path]) -> list[SubjectViolation]:
    violations: list[SubjectViolation] = []
    for raw_path in paths:
        path = Path(raw_path)
        files = [path] if path.is_file() else sorted(path.rglob("*.py"))
        for file_path in files:
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            visitor = _ServiceSubjectVisitor(file_path)
            visitor.visit(tree)
            violations.extend(visitor.violations)
    return violations
