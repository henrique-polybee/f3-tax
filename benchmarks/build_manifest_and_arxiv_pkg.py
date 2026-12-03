"""Gera o manifesto criptográfico SHA-256 canônico (LF via .gitattributes) e o pacote arXiv.

Produz:
1. ``results/hashes_manifest.json`` — SHA-256 canônicos compatíveis com os arquivos
   efetivamente distribuídos pelo Git (LF padronizado via ``.gitattributes`` para arquivos
   textuais; bytes intactos para binários), preservando explicitamente os hashes históricos
   originais (Windows CRLF) registrados nas auditorias ``8ecb33a`` e ``0a100cd``.
2. ``paper/arxiv_release_candidate/`` + ``paper/f3_tax_arxiv_rc.tar.gz`` — pacote limpo e
   determinístico de submissão ao arXiv contendo o código-fonte LaTeX autocontido
   (``main.tex`` + ``README_ARXIV.txt``, ambos com quebras de linha LF).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import platform
import shutil
import sqlite3
import subprocess
import tarfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

BINARY_EXTENSIONS = {".sqlite", ".db", ".pdf", ".gz", ".gguf", ".png", ".jpg", ".jpeg", ".zip"}

# Hashes históricos originais (Windows CRLF) registrados nas auditorias 8ecb33a / 0a100cd.
# Conteúdo lógico 100% idêntico aos blobs LF canônicos distribuídos pelo Git (CRLF -> LF).
HISTORICAL_WINDOWS_CRLF_HASHES: dict[str, dict[str, Any]] = {
    "results/ablation_predictions.jsonl": {
        "bytes": 1153424,
        "sha256": "e84925008731430996f2eee1a8ee3211aa0d4e5434a7a5075ef96d64fd193186",
    },
    "results/ablation_metrics.csv": {
        "bytes": 823,
        "sha256": "9df17d96422d32810cd7dd8b7bf2856ce4d3bc5ceb8febea5824aa765e0667d7",
    },
    "results/lxml_benchmark_results.json": {
        "bytes": 1732,
        "sha256": "0e16e233095135e8a8f3b73f2c3f66f732183d0d85b553eaf848e936c37ae1b6",
    },
    "data/benchmark_300_cases.json": {
        "bytes": 143663,
        "sha256": "ff2b9ec3aa2adf7a86e69c036a4ca42fe0fb0c8571d5f700550ffad0a1c9b0c7",
    },
    "results/v2_reprocessed_predictions.jsonl": {
        "bytes": 1700173,
        "sha256": "7d0a4aee47093f6220fba45845eec8bab7d4ec2aaa5d334b3f5a78abd7fbcdb0",
    },
    "results/v2_reprocessed_metrics.json": {
        "bytes": 71263,
        "sha256": "d10601c0d34932b2b82e36aecec69ec6bab86e7a5b2225345dc9e97f26b6929c",
    },
    "results/v2_reprocessed_metrics.csv": {
        "bytes": 2259,
        "sha256": "8150296f5b1c9237ebc3111899cf9a31535914620fa1fffaef1efb405f9836ce",
    },
    "results/v2_lexical_baseline_metrics.json": {
        "bytes": 8069,
        "sha256": "df435b422e02ff1c5ccd194fc5fb4f339c510f1063e1cae0bd4d32e8563c21d9",
    },
    "results/v2_lexical_baseline_predictions.jsonl": {
        "bytes": 160070,
        "sha256": "eb8b9e4a7537c30088cfaeb50b1d794b2648882a03e7f9144a0327fc359997cb",
    },
    "results/v2_gbnf_runtime_audit.json": {
        "bytes": 11321,
        "sha256": "46190949c2e54d95cea0c05935b695626198e936f8278f98e46f15f2839f8b2c",
    },
    "results/v2_catalog_provenance_audit.json": {
        "bytes": 11645,
        "sha256": "63e1b8af5ffbe946546783250a3f9fdb68a79a07e08afd0e1f321c51ccee7805",
    },
    "results/v2_sensitivity_excluding_22.json": {
        "bytes": 58502,
        "sha256": "2e6b3ea1490eb1e99479382d2799f5c766af5bd881449d1bbfc4c01adab90948",
    },
    "results/v2_latency_memory_profile.json": {
        "bytes": 10180,
        "sha256": "258dc423ed84fd8aefa44862fa2c8339a2fe54db472d1035b633445baf7f86e4",
    },
    "requirements-lock.txt": {
        "bytes": 658,
        "sha256": "43a0e5849d8c16b77e541eb45027612725d19f6806d628529e3567a0540424db",
    },
}


def is_binary_path(path: Path) -> bool:
    return path.suffix.lower() in BINARY_EXTENSIONS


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

    binary = is_binary_path(p)
    raw = p.read_bytes()
    if not binary and b"\r\n" in raw:
        raise ValueError(
            f"Arquivo textual com CRLF detectado em {rel_path}; "
            "padronize para LF conforme .gitattributes antes de gerar o manifesto."
        )

    entry: dict[str, Any] = {
        "path": rel_path,
        "exists": True,
        "line_endings": "binary" if binary else "LF",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }

    hist = HISTORICAL_WINDOWS_CRLF_HASHES.get(rel_path)
    if hist is not None and not binary:
        # Confirma que a conversão LF -> CRLF reproduz exatamente o hash histórico Windows
        crlf_bytes = raw.replace(b"\n", b"\r\n")
        crlf_sha = hashlib.sha256(crlf_bytes).hexdigest()
        entry["historical_windows_crlf_bytes"] = hist["bytes"]
        entry["historical_windows_crlf_sha256"] = hist["sha256"]
        entry["crlf_to_lf_logical_equivalence_verified"] = (
            len(crlf_bytes) == hist["bytes"] and crlf_sha == hist["sha256"]
        )

    return entry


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


def _add_deterministic_file(tar: tarfile.TarFile, src_path: Path, arcname: str) -> None:
    data = src_path.read_bytes()
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tar.addfile(info, io.BytesIO(data))


def build_arxiv_package() -> Path:
    pkg_dir = REPO_ROOT / "paper" / "arxiv_release_candidate"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    main_tex = REPO_ROOT / "paper" / "f3_tax_arxiv_manuscript.tex"
    tex_bytes = main_tex.read_bytes().replace(b"\r\n", b"\n")
    (pkg_dir / "main.tex").write_bytes(tex_bytes)

    readme_arxiv = (
        "F3-Tax arXiv Submission Package (Official Release v1.0.0)\n"
        "=========================================================\n"
        "Main LaTeX file: main.tex (byte-identical to paper/f3_tax_arxiv_manuscript.tex)\n"
        "Engine compatibility: pdfLaTeX / LuaLaTeX / XeLaTeX / Tectonic (self-contained; inline TikZ figure & thebibliography)\n"
        "Line endings: canonical LF (enforced via .gitattributes)\n"
        "Zero external image or .bib dependencies required.\n"
    )
    (pkg_dir / "README_ARXIV.txt").write_text(readme_arxiv, encoding="utf-8", newline="\n")

    tar_path = REPO_ROOT / "paper" / "f3_tax_arxiv_rc.tar.gz"
    with tar_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w") as tar:
                _add_deterministic_file(tar, pkg_dir / "main.tex", "main.tex")
                _add_deterministic_file(tar, pkg_dir / "README_ARXIV.txt", "README_ARXIV.txt")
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

    release_metadata_artifacts = [
        ".gitattributes",
        "LICENSE",
        "CHANGELOG.md",
    ]

    model_info = {
        "hf_repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "hf_immutable_revision": "7dabda4d13d513e3e842b20f0d435c732f172cbe",
        "gguf_filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        **file_entry("models/qwen2.5-3b-instruct-q4_k_m.gguf"),
    }

    manifest = {
        "schema_version": "1.0.0-official-release",
        "release_version": "v1.0.0",
        "release_tag": "v1.0.0",
        "release_branch": "main",
        "release_date": "2026-12-03",
        "baseline_reviewed_commit": "8ecb33a5325356854995bacdb2770a9a3bc4dec6",
        "scientific_acceptance_branch": "review/major-revision",
        "scientific_acceptance_commit": "0a100cdf94b25c762e20d5438c325b07c581eece",
        "canonical_line_endings": "LF (enforced across Linux, macOS, and Windows via .gitattributes)",
        "line_ending_portability_note": (
            "During the original Windows audits (commits 8ecb33a and 0a100cd), text artifacts "
            "written by Python on Windows had CRLF (\\r\\n) bytes in the local working tree while "
            "Git stored canonical LF (\\n) blobs in the repository history. Release v1.0.0 "
            "standardizes all text checkouts to LF via .gitattributes so SHA-256 verification "
            "matches identically on clean clones across Linux, macOS, and Windows. All historical "
            "Windows CRLF SHA-256 digests are preserved verbatim under "
            "'historical_windows_crlf_sha256' and verified via exact LF<->CRLF bijection without "
            "altering a single character of logical experimental content."
        ),
        "git_branch_at_generation": git_branch(),
        "git_head_at_generation": git_rev_parse("HEAD"),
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
        "release_metadata_artifacts": [file_entry(p) for p in release_metadata_artifacts],
    }

    out_path = REPO_ROOT / "results" / "hashes_manifest.json"
    out_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Built deterministic arXiv package: {tar_path} ({tar_path.stat().st_size} bytes)")
    print(f"Wrote canonical LF cryptographic hash manifest: {out_path}")


if __name__ == "__main__":
    main()
