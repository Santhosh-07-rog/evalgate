"""Dataset loader for markdown/text corpora and JSONL golden cases."""

from __future__ import annotations

import json
import re
from pathlib import Path

from evalgate.schemas import Document, EvalCase

_SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}
_H1_PATTERN = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)


def _extract_title(doc_id: str, text: str) -> str:
    match = _H1_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return doc_id.replace("_", " ").replace("-", " ").title()


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load all markdown/text documents from a corpus directory deterministically."""
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs: list[Document] = []
    for path in sorted(corpus_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        doc_id = path.stem
        docs.append(
            Document(
                doc_id=doc_id,
                title=_extract_title(doc_id, text),
                text=text,
                source_path=path.as_posix(),
                metadata={"bytes": len(text.encode("utf-8"))},
            )
        )

    if not docs:
        raise ValueError(f"No supported corpus documents ({_SUPPORTED_SUFFIXES}) in {corpus_dir}")
    return docs


def load_cases(cases_path: Path) -> list[EvalCase]:
    """Load golden evaluation cases from a JSONL file."""
    if not cases_path.is_file():
        raise FileNotFoundError(f"Cases file not found: {cases_path}")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    raw_lines = cases_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            payload = json.loads(stripped)
            case = EvalCase.model_validate(payload)
        except Exception as exc:
            raise ValueError(f"Invalid case on line {line_no} of {cases_path}: {exc}") from exc
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id '{case.case_id}' in {cases_path}")
        seen_ids.add(case.case_id)
        cases.append(case)

    if not cases:
        raise ValueError(f"No evaluation cases found in {cases_path}")
    return cases


def load_dataset(dataset_path: str | Path) -> tuple[str, list[Document], list[EvalCase]]:
    """Load a dataset directory containing `corpus/` and `cases.jsonl`."""
    root = Path(dataset_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    documents = load_corpus(root / "corpus")
    cases = load_cases(root / "cases.jsonl")

    valid_doc_ids = {doc.doc_id for doc in documents}
    for case in cases:
        missing = [doc_id for doc_id in case.expected_doc_ids if doc_id not in valid_doc_ids]
        if missing:
            raise ValueError(
                f"Case '{case.case_id}' references unknown doc_id(s): {missing}. "
                f"Available: {sorted(valid_doc_ids)}"
            )

    return root.name, documents, cases
