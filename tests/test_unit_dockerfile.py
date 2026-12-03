from __future__ import annotations

import json
import re
from pathlib import Path

from chronokv import TWO_BY_TWO_QKNORM_GRID

from chronokv_server.cli import parse_args

REPO = Path(__file__).resolve().parents[1]
BUILD_CONTEXT = REPO.parent
DOCKERFILE = REPO / "Dockerfile.cuda"
DOCKERIGNORE = REPO / "Dockerfile.cuda.dockerignore"
README = REPO / "README.md"


def _dockerfile_text() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def _exec_form(keyword: str) -> list[str]:
    lines = [line[len(keyword) + 1 :] for line in _dockerfile_text().splitlines() if line.startswith(keyword + " ")]
    assert len(lines) == 1, f"expected exactly one {keyword} line, found {len(lines)}"
    value = json.loads(lines[0])
    assert isinstance(value, list) and all(isinstance(part, str) for part in value)
    return value


def _copy_pairs() -> list[tuple[list[str], str]]:
    pairs = []
    for line in _dockerfile_text().splitlines():
        if not line.startswith("COPY ") or "--from" in line:
            continue
        tokens = line.split()[1:]
        pairs.append((tokens[:-1], tokens[-1]))
    return pairs


def _dockerignore_rules() -> list[str]:
    return [line.strip() for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def test_entrypoint_and_default_cmd_parse_as_serve_arguments() -> None:
    entrypoint = _exec_form("ENTRYPOINT")
    argv = entrypoint[1:] + _exec_form("CMD")

    assert entrypoint[0] == "chronokv-server"
    args = parse_args(argv)

    assert args.command == "serve"
    assert args.host == "0.0.0.0"
    assert args.port == 8000
    assert str(args.data_dir) == "/data"
    assert args.model in TWO_BY_TWO_QKNORM_GRID
    assert args.mock is False


def test_cmd_override_with_mock_drops_model_requirement() -> None:
    argv = _exec_form("ENTRYPOINT")[1:] + ["--mock"]

    args = parse_args(argv)

    assert args.mock is True
    assert args.model is None


def test_web_dir_env_points_at_copied_playground() -> None:
    match = re.search(r"CHRONOKV_WEB_DIR=(\S+)", _dockerfile_text())
    assert match is not None
    web_dest = match.group(1)

    web_copies = [dest for sources, dest in _copy_pairs() if any(src.endswith("chronokv-server/web") for src in sources)]

    assert web_copies == [web_dest]
    assert (BUILD_CONTEXT / "chronokv-server" / "web" / "index.html").is_file()


def test_base_image_is_pinned_cuda12_ubuntu2204_runtime() -> None:
    from_lines = [line for line in _dockerfile_text().splitlines() if line.startswith("FROM ")]

    assert len(from_lines) == 1
    assert re.fullmatch(r"FROM nvidia/cuda:12\.\d+\.\d+-runtime-ubuntu22\.04", from_lines[0])
    assert "latest" not in _dockerfile_text()


def test_python_312_and_cuda_torch_index_are_selected() -> None:
    text = _dockerfile_text()

    assert "uv venv --python 3.12" in text
    assert "https://download.pytorch.org/whl/cu126" in text
    assert "whl/cpu" not in text


def test_copy_sources_exist_in_parent_build_context() -> None:
    pairs = _copy_pairs()

    assert pairs
    for sources, _dest in pairs:
        for src in sources:
            assert (BUILD_CONTEXT / src).exists(), f"COPY source missing from build context: {src}"


def test_dockerignore_allowlist_reincludes_both_repos_and_excludes_state() -> None:
    rules = _dockerignore_rules()

    assert rules[0] == "*"
    assert "!chronokv-research" in rules
    assert "!chronokv-server" in rules
    for pattern in ("**/.git", "**/.venv", "**/__pycache__", "**/*.ckv", "**/*.sqlite3", "**/data"):
        assert pattern in rules


def test_dockerignore_copy_sources_are_under_reincluded_repos() -> None:
    rules = _dockerignore_rules()
    reincluded = {rule[1:] for rule in rules if rule.startswith("!")}

    for sources, _dest in _copy_pairs():
        for src in sources:
            assert src.split("/")[0] in reincluded


def test_repo_root_dockerignore_excludes_venv_and_git() -> None:
    lines = {line.strip() for line in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()}

    assert {".git", ".venv", "data"} <= lines


def test_readme_documents_parent_context_build_command() -> None:
    readme = README.read_text(encoding="utf-8")

    assert "docker build -f chronokv-server/Dockerfile.cuda -t chronokv-server" in readme
