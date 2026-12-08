#!/usr/bin/env python3
"""Prepare local DeepInfer eval JSONL from pinned Hugging Face datasets or a local export."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import random
import re
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
# repo, subset/config, split, revision, row count, default output, gated
SOURCES = {
    "aime": ("MathArena/aime_2026", None, "train", "d61f486", 30, "aime_2026.jsonl", False),
    "gpqa": (
        "Idavidrein/gpqa", "gpqa_diamond", "train", "83022cefff930aea54f654c0b282e74b9eeda5c6", 198, "gpqa_diamond.jsonl", True,
    ),
    "hle": ("cais/hle", None, "test", "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29", 2500, "hle_test.jsonl", True),
}
LETTERS = "ABCD"
IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"RIFF", b"BM")


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc.msg}") from None
            if not isinstance(row, dict):
                raise ValueError(f"expected an object at {path}:{line_number}")
            yield row


def load_hf(bench: str, revision: str | None) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi, get_token
        from huggingface_hub.errors import GatedRepoError
    except ImportError:
        raise ValueError("Install the download dependency with python -m pip install 'datasets==4.4.1'.") from None

    repo, config, split, default_revision, _, _, gated = SOURCES[bench]
    token = get_token() if gated else False
    if gated and not token:
        raise ValueError(f"Accept the terms at https://huggingface.co/datasets/{repo}, then use hf auth login or set HF_TOKEN.")
    revision = revision or default_revision
    try:
        api = HfApi()
        if re.fullmatch(r"[a-f0-9]{7,39}", revision):
            history = api.list_repo_commits(repo, repo_type="dataset", token=token)
            matches = [commit.commit_id for commit in history if commit.commit_id.startswith(revision)]
            sha = matches[0] if len(matches) == 1 else None
        else:
            sha = api.dataset_info(repo, revision=revision, token=token).sha
        if not sha:
            raise ValueError(f"Could not resolve {repo}@{revision} to a unique immutable commit. Use the full SHA.")
        dataset = load_dataset(repo, name=config, split=split, revision=sha, token=token)
    except GatedRepoError:
        raise ValueError(f"This account does not have access to {repo}. Accept its terms on Hugging Face and check HF_TOKEN.") from None
    print(f"Dataset source: {repo}@{sha}, config={config or 'default'}, split={split}", flush=True)
    return dataset


def require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or empty {name}")
    return value.strip()


def task_id(bench: str, row: dict[str, Any], index: int) -> str:
    value = row.get("task_id") or row.get("id") or row.get("Record ID") or row.get("problem_idx") or index
    value = str(value) if row.get("task_id") else f"{bench}_{value}"
    # The upstream HLE loader also uses this ID as a cached image filename stem.
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("task ID contains characters unsafe for image cache filenames")
    return value


def normalize_gpqa(row: dict[str, Any], identifier: str) -> tuple[str, str]:
    if "Correct Answer" in row:
        question = require_text(row.get("Question"), "Question")
        choices = [require_text(row.get("Correct Answer"), "Correct Answer")]
        choices.extend(require_text(row.get(f"Incorrect Answer {i}"), f"Incorrect Answer {i}") for i in range(1, 4))
        order = list(range(len(choices)))
        # Stable per question, including if a local export changes the question order.
        random.Random(f"deepinfer-gpqa-v1:{identifier}").shuffle(order)
        options = "\n".join(f"({letter}) {choices[i]}" for letter, i in zip(LETTERS, order, strict=True))
        return f"{question}\n\n{options}", LETTERS[order.index(0)]

    question = require_text(row.get("question") or row.get("problem"), "question")
    raw_answer = require_text(row.get("answer") or row.get("solution"), "answer")
    match = re.fullmatch(r"(?:\\boxed\{\s*\(?([A-D])\)?\s*\}|(?:answer\s*[:：]\s*)?\(?([A-D])\)?)", raw_answer, re.I)
    if not match or not re.search(r"\(A\).*\(B\).*\(C\).*\(D\)", question, re.S):
        raise ValueError("preformatted GPQA must contain ordered (A)-(D) choices and a single correct answer letter")
    return question, (match.group(1) or match.group(2)).upper()


def hle_image(row: dict[str, Any], source_dir: Path | None) -> str | None:
    image = row.get("image")
    if paths := (row.get("multi_modal_data") or {}).get("image_urls"):
        if len(paths) != 1:
            raise ValueError("HLE requires at most one image per question")
        image = paths[0]
    if not image:
        if row.get("modality") == "image":
            raise ValueError("image question is missing its image")
        return None

    if isinstance(image, bytes):
        data = image
    else:
        value = require_text(image, "image")
        if value.startswith("data:"):
            header, _, value = value.partition(",")
            if not header.startswith("data:image/") or not header.endswith(";base64"):
                raise ValueError("expected a base64 image data URI")
        elif source_dir is not None:
            path = source_dir / value
            if os.path.isfile(path):
                return encode_image(path.read_bytes())
        try:
            data = base64.b64decode("".join(value.split()), validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("image must be an inline base64 image or a file alongside a local input") from None
    return encode_image(data)


def encode_image(data: bytes) -> str:
    if not data.startswith(IMAGE_MAGIC):
        raise ValueError("image type is not supported by the upstream DeepInfer HLE loader")
    return base64.b64encode(data).decode("ascii")


def normalize(bench: str, row: dict[str, Any], index: int, source_dir: Path | None) -> dict[str, str]:
    identifier = task_id(bench, row, index)
    if bench == "gpqa":
        question, answer = normalize_gpqa(row, identifier)
    else:
        question = require_text(row.get("question") or row.get("problem"), "question")
        value = row.get("answer")
        answer = str(value) if value is not None else ""
        require_text(answer, "answer")
    result = {"task_id": identifier, "question": question, "answer": answer}

    if bench == "aime":
        if not re.fullmatch(r"[0-9]{1,3}", answer.strip()):
            raise ValueError("AIME answer must be an integer from 0 through 999")
        result["answer"] = str(int(answer))
    else:
        result["category"] = str(row.get("category") or row.get("domain") or row.get("High-level domain") or row.get("raw_subject") or "unknown")
    if bench == "hle":
        image = hle_image(row, source_dir)
        placeholder_count = question.count("<image>")
        if image and not placeholder_count:
            result["question"] = f"{question}\n<image>"
        elif placeholder_count != int(image is not None):
            raise ValueError("HLE image count does not match the number of <image> placeholders")
        if image:
            result["image"] = image
    return result


def write_dataset(args: argparse.Namespace, rows: Iterable[dict[str, Any]], output: Path, expected: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    images = 0
    digest = hashlib.sha256()
    source_dir = args.input.parent if args.input else None
    with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{output.name}.", dir=output.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            for index, row in enumerate(rows, 1):
                try:
                    record = normalize(args.bench, row, index, source_dir)
                    if record["task_id"] in seen:
                        raise ValueError("duplicate task_id")
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{args.bench} source row {index}: {exc}") from None
                seen.add(record["task_id"])
                images += int("image" in record)
                line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                file.write(line)
                digest.update(line)
            count = len(seen)
            if not count or (count != expected and not args.allow_other_count):
                raise ValueError(f"{args.bench}: found {count} tasks, expected {expected}. Use --allow-other-count for an intentional subset.")
            file.close()
            if args.force:
                os.replace(temporary, output)
            else:
                os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {count} tasks ({images} with images, expected {expected}) to {output}")
    print(f"SHA-256: {digest.hexdigest()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", choices=SOURCES)
    parser.add_argument("--input", type=Path, help="local source JSONL; skip Hugging Face download and authentication")
    parser.add_argument("--revision", help="override the Hugging Face dataset revision (for Hub mode)")
    parser.add_argument("--output", type=Path, help="override the default path in eval/data")
    parser.add_argument("--allow-other-count", action="store_true", help="allow an intentional dataset subset")
    parser.add_argument("--force", action="store_true", help="replace a previously prepared output after validation")
    args = parser.parse_args()
    if args.input and args.revision:
        parser.error("--revision cannot be used with --input")
    _, _, _, _, expected, filename, _ = SOURCES[args.bench]
    output = (args.output or ROOT / "eval" / "data" / filename).resolve()
    if output.exists() and not args.force:
        parser.error(f"output already exists: {output}. Use --force to regenerate it.")
    if args.input and args.input.resolve() == output:
        parser.error("choose a different path for output and input")
    try:
        rows = read_jsonl(args.input) if args.input else load_hf(args.bench, args.revision)
        write_dataset(args, rows, output, expected)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
