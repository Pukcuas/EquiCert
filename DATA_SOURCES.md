# Data Sources and Provenance

All `.npz` boards bundled in this repository store **only anonymized integer arrays** (`old` binary scores, `revised` binary scores, anonymous per-row equivalence group IDs `choices`/`groups`, `repair_keep` withdrawal masks, and public item metadata). No raw benchmark text, copyrighted corpora, or raw model text outputs are redistributed here.

| Suite / Domain | Upstream Source | License / Notes | Included Format |
| :--- | :--- | :--- | :--- |
| **MMLU-Redux** (57 subjects) | Gema et al. (NAACL 2025), `edinburgh-dawg/mmlu-redux-2.0` | CC-BY-4.0 / MIT | Anonymized `.npz` boards (57 tasks) |
| **PlatinumBench** (14 tasks) | Vendrow et al. (2025), `arxiv:2502.03461` | Upstream research release | Anonymized `.npz` boards (14 tasks) |
| **ChaosNLI** (SNLI, MNLI-m, αNLI) | Nie et al. (EMNLP 2020), `easonnie/ChaosNLI` | CC-BY-SA-4.0 | Anonymized `.npz` boards (3 tasks) |
| **WANLI** | Liu et al. (Findings EMNLP 2022) | CC-BY-4.0 | Anonymized `wanli.npz` |
| **FOLIO / MALLS** | Brunello et al. (EMNLP 2026) | Upstream research release | Compact score/item CSVs (no raw text) |
| **Retrieval (LLMJudge, TREC DL19-23)** | Rahmani et al. (2025); Parry et al. (SIGIR 2025); Arabzadeh & Clarke (SIGIR 2025) | Public TREC / SIGIR releases | Anonymized `.npz` & judgment IDs |
| **Sentiment (SemEval-16/17)** | Nakov et al. (2016); Rosenthal et al. (2017) | SemEval public archives | Anonymized `.npz` boards |
| **QA & Open Gen (NQ301, MIFE-EN, IFBench)** | HELM / Eval benchmarks | Public eval logs | Anonymized `.npz` boards |
| **TACREV & Re-TACRED** (Pre-registered RE) | Alt et al. (ACL 2020, `DFKI-NLP/tacrev`); Stoica et al. (AAAI 2021, `gstoica27/Re-TACRED`) | MIT (`tacrev`); raw TACRED text is LDC-licensed and never required | Download via `scripts/download_external_data.sh` |
