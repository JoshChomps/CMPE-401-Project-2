# Jena search — protocol v1 (archived)

Runs and stage decisions from the first Jena search (stages J01–J02 and a partial J03), made under
protocol v1, which built windows by row offset even across the CSV's 7 timestamp irregularities
(1.3% of windows had a wrong horizon; measured MAE impact ≤ 0.013 °C). Protocol v2
(`src/forecasting/engine.py`) drops those windows and versions the run hash, so runs from different
protocols can never mix. v1 runs also let Keras shuffle the batch order, which protocol v3 fixed. Kept for transparency; current numbers are in `docs/jena_audit.md`.
