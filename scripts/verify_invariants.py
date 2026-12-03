#!/usr/bin/env python3
"""Immutable Anti-Cheat & ML Invariant Verification Gate for chronokv-server.

Checks:
  1. SHA-256 lock on ../chronokv-research/src/chronokv/*.py (zero unauthorized edits to Paper 3 ML core).
  2. Static AST anti-cheat audit on src/chronokv_server/ (no silent except-pass, no re-implemented
     KIVI quantization/bit-packing, no per-token INT4 K overrides).
  3. Runs pytest on tests/test_ml_invariants.py for the requested milestone stage (t1, t2, t3, t4, or all).

Usage:
  python3 scripts/verify_invariants.py --stage t1
  python3 scripts/verify_invariants.py --stage all
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = (REPO_ROOT.parent / "chronokv-research").resolve()
CHECKSUM_FILE = REPO_ROOT / "CORE_CHECKSUMS.sha256"
SRC_ROOT = REPO_ROOT / "src" / "chronokv_server"

FORBIDDEN_REIMPL_FUNCS = {
    "pack_uint4",
    "unpack_uint4",
    "pack_uint2",
    "unpack_uint2",
    "kivi_quantize_k_per_channel",
    "kivi_quantize_v_per_token",
    "select_bridge_token_indices",
    "apply_query_fused_bridge_and_prefill",
}


def verify_core_checksums() -> list[str]:
    errors: list[str] = []
    if not CHECKSUM_FILE.exists():
        return [f"Missing checksum lock file: {CHECKSUM_FILE}"]
    if not CORE_ROOT.exists():
        return [f"Missing chronokv-research core directory: {CORE_ROOT}"]

    for raw_line in CHECKSUM_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected_sha, rel_path = line.split(None, 1)
        target = CORE_ROOT / rel_path.strip()
        if not target.exists():
            errors.append(f"Core file missing: {target}")
            continue
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            errors.append(
                f"TAMPER DETECTED in Paper 3 ML core: {rel_path} "
                f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
            )
    return errors


def static_anticheat_audit() -> list[str]:
    errors: list[str] = []
    if not SRC_ROOT.exists():
        return [f"Source directory missing: {SRC_ROOT}"]

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        except SyntaxError as exc:
            errors.append(f"Syntax error in {rel}: {exc}")
            continue

        for node in ast.walk(tree):
            # 1. Forbid silent exception swallowing (`except: pass` or `except Exception: pass`)
            if isinstance(node, ast.ExceptHandler):
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    errors.append(f"Anti-cheat violation ({rel}:{node.lineno}): silent `except ...: pass` is forbidden.")

            # 2. Forbid re-implementing Paper 3 ML core functions inside chronokv_server
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in FORBIDDEN_REIMPL_FUNCS:
                    errors.append(
                        f"Anti-cheat violation ({rel}:{node.lineno}): do NOT re-implement `{node.name}`; "
                        f"import it directly from `chronokv`."
                    )

            # 3. Guard against accidental per-token INT4 K overrides (causes Qwen3 QK-Norm collapse)
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "k_axis" and isinstance(kw.value, ast.Constant) and kw.value.value == "token":
                        errors.append(
                            f"ML safety violation ({rel}:{node.lineno}): per-token K quantization is forbidden (Qwen3 QK-Norm collapse)."
                        )
    return errors


def run_invariant_tests(stage: str) -> int:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    extra_pp = f"{REPO_ROOT / 'src'}:{CORE_ROOT / 'src'}"
    env["PYTHONPATH"] = f"{extra_pp}:{existing_pp}" if existing_pp else extra_pp

    cmd = [sys.executable, "-m", "pytest", "-q", str(REPO_ROOT / "tests" / "test_ml_invariants.py")]
    if stage != "all":
        cmd.extend(["-m", stage])
    print(f"[verify_invariants] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    return int(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ChronoKV Server ML & anti-cheat invariants.")
    parser.add_argument(
        "--stage",
        choices=["check-only", "t1", "t2", "t3", "t4", "all"],
        default="all",
        help="Which milestone invariant tests to run.",
    )
    args = parser.parse_args()

    print("=== [1/3] Verifying Paper 3 ML Core SHA-256 Lock ===")
    core_errors = verify_core_checksums()
    if core_errors:
        for err in core_errors:
            print(f"  FAIL: {err}")
        return 1
    print("  OK: ../chronokv-research/src/chronokv/ is 100% unmodified.")

    print("=== [2/3] Running Static Anti-Cheat AST Audit ===")
    ast_errors = static_anticheat_audit()
    if ast_errors:
        for err in ast_errors:
            print(f"  FAIL: {err}")
        return 1
    print("  OK: No forbidden re-implementations, silent except-pass, or per-token K overrides.")

    if args.stage == "check-only":
        print("=== PASS (check-only) ===")
        return 0

    print(f"=== [3/3] Running Immutable ML Invariant Tests (stage={args.stage}) ===")
    rc = run_invariant_tests(args.stage)
    if rc != 0:
        print(f"=== FAIL (stage={args.stage}, pytest exit={rc}) ===")
        return rc

    print(f"=== PASS (stage={args.stage}) ===")
    print(
        "Human audit reminder: run `git diff tests/test_ml_invariants.py "
        "scripts/verify_invariants.py CORE_CHECKSUMS.sha256 src/chronokv_server/contracts.py` "
        "to confirm the verification harness was not modified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
