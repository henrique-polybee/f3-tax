# F3-Tax: Frugal Neuro-Symbolic Engine for Brazilian Tax Compliance

Repository for the arXiv preprint: **"F3-Tax: A Frugal Neuro-Symbolic Engine for Brazilian Tax Compliance on Edge Devices"**.

## Architecture

1. `nfe_ingestion.py`: $O(1)$ LXML streaming ingestion of NF-e XMLs with immediate DOM pruning.
2. `symbolic_engine.py`: SQLite covering index for TIPI RAG and exact `decimal.Decimal` CBS/IBS arithmetic.
3. `neuro_router.py`: Qwen2.5-3B-Q4_K_M GBNF-constrained semantic auditor.

## Reproducibility

```bash
pip install lxml llama-cpp-python pydantic psutil huggingface-hub
python nfe_ingestion.py
python symbolic_engine.py
python neuro_router.py
```
