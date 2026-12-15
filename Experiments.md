# Experiment Log

MAE in BHD, lower is better. Validation = 20% hold-out (random_state=42).

**Exp 0: Baseline.** Median rent for every listing. MAE ≈ 262.

**Exp 1: First linear model.** Cleaned data, one-hot + scaling, Ridge (alpha=1) on log(rent).
Validation MAE 113.78 | Kaggle 113.48.

**Exp 2: Added agent_id.** Agents with 5+ listings kept, the rest "other"; agency cutoff set to 5.
Validation MAE 112.37 | Kaggle 112.17.
Issue: agent grouping first used the agency list, so every agent became "other". Fixed with a
separate reference list. Lesson: check `nunique()` after grouping a column.
