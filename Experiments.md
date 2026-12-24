# Experiment Log

MAE in BHD, lower is better. Validation = 20% hold-out (random_state=42).

**Exp 0: Baseline.** Median rent for every listing. MAE ≈ 262.

**Exp 1: First linear model.** Cleaned data, one-hot + scaling, Ridge (alpha=1) on log(rent).
Validation MAE 113.78 | Kaggle 113.48.

**Exp 2: Added agent_id.** Agents with 5+ listings kept, the rest "other"; agency cutoff set to 5.
Validation MAE 112.37 | Kaggle 112.17.
Issue: agent grouping first used the agency list, so every agent became "other". Fixed with a
separate reference list. Lesson: check `nunique()` after grouping a column.

**Exp 3: Keyword flags.** Added 27 yes/no columns for words in the title/description (luxury,
sea view, studio, ...), same idea as the amenity columns. Rent differs clearly between listings
with and without most of these words. Validation MAE 112.37 → 110.32 (train 108.49) | Kaggle 110.32.

**Exp 4: Grid cells and bedrooms × governorate.** Rounded latitude/longitude into ~1 km grid cells
used as a category (listings without coordinates get "none"), and combined bedrooms with governorate,
because the price of an extra bedroom differs by region. Raw latitude/longitude was not useful to a
linear model, but the grid cells are. Validation MAE 110.32 → [107.48] (train [104.72]) | Kaggle 108.24.
Issue: my category list referred to a column (`pt_city`) that was not in the data; the code expected
a column the cleaned file didn't have. Lesson: build the lists with `select_dtypes` instead of typing them.

**Exp 5: Decision trees and bagging.** A single unrestricted decision tree memorizes the training
data (train MAE [3.5], validation [137]). Bagging 100 trees (each on a bootstrap sample, predictions
averaged) cut validation MAE to 106.81 (train 43.82). After tuning with grid search: validation 106.05
(train 49). Large train/validation gap, but validation is slightly better than Ridge (107.48), and
restricting the trees to shrink the gap made validation worse. Kaggle not submitted.

**Exp 6: Ensemble (Ridge + Bagging + Boosting).** Combined three different kinds of model on the
same 72 features: Ridge (smooth, linear effects), bagged trees, and gradient boosting (HistGradientBoosting).
[Voting averages the three predictions / Stacking trains a final linear model on out-of-fold
predictions, cv=3 ]. Their errors differ, so combining them cancels part of the
mistakes. Validation MAE [101.42] | **Kaggle 99.56** (best so far)
