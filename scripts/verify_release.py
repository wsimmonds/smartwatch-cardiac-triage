#!/usr/bin/env python3
"""One-command release self-verification: SHA-256 manifest, SBOM, checkpoint load, and unit tests."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys


def _fmt_size(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.1f} MiB"
    if n_bytes >= 1024:
        return f"{n_bytes / 1024:.1f} KiB"
    return f"{n_bytes} B"


def _verify_sha256_manifest(root: str, *, verbose: bool) -> int:
    sums_path = os.path.join(root, "SHA256SUMS.txt")
    entries: list[tuple[str, int, str, bool]] = []
    with open(sums_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split(None, 1)
            rel = rel.strip()
            full_path = os.path.join(root, rel)
            size = os.path.getsize(full_path)
            h = hashlib.sha256()
            with open(full_path, "rb") as bf:
                for chunk in iter(lambda: bf.read(1 << 20), b""):
                    h.update(chunk)
            ok = h.hexdigest() == expected
            entries.append((rel, size, h.hexdigest(), ok))
            if not ok and not verbose:
                print(f"[FAIL] SHA-256 mismatch: {rel}", file=sys.stderr)
                return 1

    if verbose:
        use_color = sys.stdout.isatty()
        c_bold = "\033[1m" if use_color else ""
        c_cyan = "\033[36m" if use_color else ""
        c_green = "\033[32m" if use_color else ""
        c_red = "\033[31m" if use_color else ""
        c_reset = "\033[0m" if use_color else ""
        w_rel = max(len(e[0]) for e in entries)
        print(f"{c_bold}{c_cyan}━━━ SHA-256 Release Manifest (SHA256SUMS.txt) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{c_reset}")
        print(f"  {c_bold}{'File':<{w_rel}}  {'Size':>10}  {'SHA-256 Prefix':<18}  Status{c_reset}")
        print(f"  {'-' * w_rel}  {'-' * 10}  {'-' * 18}  ------")
        for rel, size, digest, ok in entries:
            status = f"{c_green}OK{c_reset}" if ok else f"{c_red}FAIL{c_reset}"
            print(f"  {rel:<{w_rel}}  {_fmt_size(size):>10}  {digest[:16]}..  {status}")
        print()

    if any(not e[3] for e in entries):
        return 1
    checked = len(entries)
    print(f"[OK] Verified {checked}/{checked} SHA-256 checksums (weights + JSON artifacts)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify SHA-256 manifest, SBOM, doc/artifact parity, and tests.")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print SHA-256 manifest, artifact-to-checkpoint lineage, and per-doc check counts.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Include every individual value-by-value doc vs. artifact/model check.",
    )
    args = parser.parse_args(argv)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)

    # 1. Verify SHA256SUMS.txt
    rc = _verify_sha256_manifest(root, verbose=args.verbose or args.debug)
    if rc != 0:
        return rc

    # 2. Verify CycloneDX SBOM freshness against pyproject.toml and uv.lock
    rc = subprocess.call([sys.executable, os.path.join(root, "scripts", "generate_sbom.py"), "--check"])  # noqa: S603
    if rc != 0:
        return rc

    # 3. Verify artifact checkpoint SHAs, published doc numbers, and commands.md
    docs_cmd = [sys.executable, os.path.join(root, "scripts", "verify_docs.py")]
    if args.debug:
        docs_cmd.append("--debug")
    elif args.verbose:
        docs_cmd.append("--verbose")
    rc = subprocess.call(docs_cmd)  # noqa: S603
    if rc != 0:
        return rc

    # 4. Run offline pytest suite (includes frozen ensemble deserialization)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-q"])
    if rc != 0:
        return rc
    print("[OK] All AsyncWatchNet release checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
