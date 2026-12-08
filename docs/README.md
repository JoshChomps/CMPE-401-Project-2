# Engineering Documentation

Index of project documentation for the CMPE 401 Time Series Modelling Benchmark (Classification with Transformer & Forecasting with LSTM).

## Documents

- [Project Specification](project_spec.md) — Paraphrased summary of the assignment: tasks, objectives, dataset/example sources, and required reflection questions.
- [Architecture & Baseline Diagnostics](architecture.md) — Comparison of sequence classification vs. forecasting, tensor shapes, preprocessing pipelines, evaluation metrics, and verified baseline findings.
- [Experiment Plan](experiment_plan.md) — Controlled benchmark design covering baseline reproduction, hyperparameter/architecture modifications, and advanced verification tracks.
- [Search Methodology & Red-Team Checklist](search_methodology.md) — Task 2 protocol: validation-only greedy coordinate search, multi-seed confirmation, Occam step, theory-driven hypotheses, and legitimacy controls.
- [FordA Search Log](search_log.md) — Auto-generated stage-by-stage tables for every FordA Transformer modification tested.
- [Independent Verification](verification.md) — Second-layer checks with independent code paths: data integrity, metric recomputation, README cross-check, shifted-overlap leakage test with surrogate null, data/training pipeline tests.
- [Decision Audit](decision_audit.md) — Paired per-seed evidence behind every search decision (strong / moderate / weak).
- [Design Decisions & Threats to Validity](design_decisions.md) — Every unusual-looking choice and protocol weakness, with its evidence.
- [Jena Protocol Audit](jena_audit.md) — Problems in the official forecasting protocol, the leak-free rebuild, references and the official LSTM, and the archived exploratory stages.
