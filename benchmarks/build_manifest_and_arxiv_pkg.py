"""Gera o manifesto criptográfico SHA-256 (originais + v2) e o pacote limpo para submissão arXiv.

Produz:
1. ``results/hashes_manifest.json`` — SHA-256 de todos os artefatos preservados do commit
   8ecb33a, modelo GGUF imutável, scripts, testes, novos resultados versionados v2 e PDF/LaTeX.
2. ``paper/arxiv_release_candidate/`` + ``paper/f3_tax_arxiv_rc.tar.gz`` — pacote limpo de
   submissão ao arXiv contendo o código-fonte LaTeX autocontido (sem arquivos auxiliares nem
   espaços no nome) e ``README_ARXIV.txt``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(rel_path: str) -> dict[str, Any]:
    p = REPO_ROOT / rel_path
    if not p.is_file():
        return {"path": rel_path, "exists": False}
    return {
        "path": rel_path,
        "exists": True,
        "bytes": p.stat().st_size,
        "sha256": sha256_file(p),
    }


def git_rev_parse(ref: str = "HEAD") -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", ref], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def git_branch() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def build_arxiv_package() -> Path:
    pkg_dir = REPO_ROOT / "paper" / "arxiv_release_candidate"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    main_tex = REPO_ROOT / "paper" / "f3_tax_arxiv_manuscript.tex"
    shutil.copy2(main_tex, pkg_dir / "main.tex")

    readme_arxiv = (
        "F3-Tax arXiv Submission Package (Release Candidate)\n"
        "===================================================\n"
        "Main LaTeX file: main.tex (identical to paper/f3_tax_arxiv_manuscript.tex)\n"
        "Engine compatibility: pdfLaTeX / LuaLaTeX / XeLaTeX (self-contained; inline TikZ figure & thebibliography)\n"
        "Zero external image or .bib dependencies required.\n"
    )
    (pkg_dir / "README_ARXIV.txt").write_text(readme_arxiv, encoding="utf-8")

    tar_path = REPO_ROOT / "paper" / "f3_tax_arxiv_rc.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(pkg_dir / "main.tex", arcname="main.tex")
        tar.add(pkg_dir / "README_ARXIV.txt", arcname="README_ARXIV.txt")
    return tar_path


def main() -> None:
    tar_path = build_arxiv_package()

    preserved_originals = [
        "results/ablation_predictions.jsonl",
        "results/ablation_metrics.csv",
        "results/lxml_benchmark_results.json",
        "data/benchmark_300_cases.json",
        "data/tipi_official_v2026.sqlite",
        "paper/archive_8ecb33a/f3_tax_arxiv_manuscript.tex",
    ]

    v2_artifacts = [
        "results/v2_reprocessed_predictions.jsonl",
        "results/v2_reprocessed_metrics.json",
        "results/v2_reprocessed_metrics.csv",
        "results/v2_lexical_baseline_metrics.json",
        "results/v2_lexical_baseline_predictions.jsonl",
        "results/v2_gbnf_runtime_audit.json",
        "results/v2_catalog_provenance_audit.json",
        "results/v2_sensitivity_excluding_22.json",
        "results/v2_latency_memory_profile.json",
        "paper/f3_tax_arxiv_manuscript.tex",
        "paper/f3_tax_arxiv_manuscript.pdf",
        "paper/f3_tax_arxiv_rc.tar.gz",
        "requirements-lock.txt",
        "src/nfe_ingestion.py",
        "src/symbolic_engine.py",
        "src/neuro_router.py",
        "tests/test_f3_tax.py",
        "benchmarks/reprocess_and_evaluate_v2.py",
        "benchmarks/run_lexical_baseline.py",
        "benchmarks/audit_gbnf_runtime.py",
        "benchmarks/audit_catalog_and_labels.py",
        "benchmarks/run_sensitivity_analysis_v2.py",
        "benchmarks/profile_stages_and_rss.py",
        "benchmarks/build_manifest_and_arxiv_pkg.py",
        "docs/REMEDIATION_REPORT_V2.md",
        "LIMITATIONS.md",
        "REPRODUCIBILITY.md",
        "README.md",
        "CITATION.cff",
    ]

    model_info = {
        "hf_repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "hf_immutable_revision": "7dabda4d13d513e3e842b20f0d435c732f172cbe",
        "gguf_filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        **file_entry("models/qwen2.5-3b-instruct-q4_k_m.gguf"),
    }

    manifest = {
        "schema_version": "2.1.0-publication-gate",
        "baseline_reviewed_commit": "8ecb33a5325356854995bacdb2770a9a3bc4dec6",
        "current_git_branch": git_branch(),
        "current_git_head_at_generation": git_rev_parse("HEAD"),
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "sqlite_version": sqlite3.sqlite_version,
            "lockfile": "requirements-lock.txt",
        },
        "immutable_model_artifact": model_info,
        "preserved_original_8ecb33a_artifacts": [file_entry(p) for p in preserved_originals],
        "historical_untracked_preprint_pdf_reference": {
            "path": "paper/F3-Tax arXiv Preprint.pdf",
            "tracked_in_git": False,
            "bytes_recorded_at_audit": 648672,
            "sha256_recorded_at_audit": "2a07c6c9ec87bfe3c35207a4f5eac36fb6a26763f7d73ca3e80fe7db08c0961f",
            "note": "Local untracked pre-remediation PDF snapshot recorded at v2 audit; git-tracked original manuscript source is preserved in paper/archive_8ecb33a/f3_tax_arxiv_manuscript.tex.",
        },
        "v2_remediation_artifacts": [file_entry(p) for p in v2_artifacts],
    }

    out_path = REPO_ROOT / "results" / "hashes_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built arXiv package: {tar_path} ({tar_path.stat().st_size} bytes)")
    print(f"Wrote cryptographic hash manifest: {out_path}")


if __name__ == "__main__":
    main()
