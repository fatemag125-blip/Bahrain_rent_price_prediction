# Experiment Log

MAE in BHD, lower is better. Validation = 20% hold-out (random_state=42).

| Exp | Change | Validation MAE | Kaggle |
|---|---|---|---|
| 0 | Median baseline | ~262 | n/a |
| 1 | Ridge on cleaned data | 113.78 | 113.48 |
| 2 | + agent_id | 112.37 | 112.17 |
| 3 | + keyword flags | 110.32 | 110.32 |
| 4 | + grid cells, bedrooms × governorate | 107.48 | 108.24 |
| 5 | Bagged decision trees (tuned) | 106.05 | not submitted |
| 6 | Ensemble: Ridge + Bagging + Boosting | 101.42 | 99.56 |
| 7 | Ridge on 485 columns, trees on 72 | 99.90 | 96.65 |
| 8 | All models on 485 columns | 99.25 | 95.81 |
| 9 | + KNN as a fourth model | 98.72 | 95.49 |
| 10 | + twin features | 96.99 | **91.91** |

**Exp 0: Baseline.** Median rent for every listing. MAE ≈ 262.

**Exp 1: First linear model.** Cleaned data, one-hot + scaling, Ridge (alpha=1) on log(rent).
Validation MAE 113.78 | **Kaggle 113.48**.

**Exp 2: Added agent_id.** Agents with 5+ listings kept, the rest "other"; agency cutoff set to 5.
Validation MAE 112.37 | **Kaggle 112.17**.\
Issue: agent grouping first used the agency list, so every agent became "other". Fixed with a
separate reference list. Lesson: check `nunique()` after grouping a column.

**Exp 3: Keyword flags.** Added 27 yes/no columns for words in the title/description (luxury,
sea view, studio, ...), same idea as the amenity columns. Rent differs clearly between listings
with and without most of these words. Validation MAE 112.37 → 110.32 (train 108.49) | **Kaggle 110.32**.

**Exp 4: Grid cells and bedrooms × governorate.** Rounded latitude/longitude into ~1 km grid cells
used as a category (listings without coordinates get "none"), and combined bedrooms with governorate,
because the price of an extra bedroom differs by region. Raw latitude/longitude was not useful to a
linear model, but the grid cells are. Validation MAE 110.32 → 107.48 (train 104.72) | **Kaggle 108.24**.\
Issue: my category list referred to a column (`pt_city`) that was not in the data; the code expected
a column the cleaned file didn't have. Lesson: build the lists with `select_dtypes` instead of typing them.

**Exp 5: Decision trees and bagging.** A single unrestricted decision tree memorizes the training
data (train MAE 3.5, validation 137). Bagging 100 trees (each on a bootstrap sample, predictions
averaged) cut validation MAE to 106.81 (train 43.82). After tuning with grid search: validation 106.05
(train 49). Large train/validation gap, but validation is slightly better than Ridge (107.48), and
restricting the trees to shrink the gap made validation worse. Kaggle not submitted.

**Exp 6: Ensemble (Ridge + Bagging + Boosting).** Combined three different kinds of model on the
same 72 features: Ridge (smooth, linear effects), bagged trees, and gradient boosting (HistGradientBoosting),
using stacking (a final linear model learns how much to trust each one). Their errors differ, so
combining them cancels part of the mistakes. Validation MAE 101.42 (train 81.34) | **Kaggle 99.56**.

**Exp 7: Different columns for Ridge and the trees.** Stacking hands the same table to every model, and
each model's preprocessing chooses its columns. Ridge got 485 columns: the 72 base ones plus interactions
(apartment/villa × size and rooms, governorate × size, bedrooms × bathrooms), a property type + city
category, and the 400 most common words in titles and descriptions (counted with pandas). The trees kept
the 72 columns, because they can find such patterns themselves while a linear model cannot.
Validation MAE 101.42 → 99.90 (train 79.39) | **Kaggle 96.65**.\
Issue: at first the two versions gave identical results, because the cleaned file still had only 72
columns (the new block was not in `clean()` and the CSV had not been re-exported). Lesson: print the
table's shape before comparing models.

**Exp 8: All models on 485 columns.** Gave the trees the extra columns too.
Validation MAE 99.25 (train 77.72) | **Kaggle 95.81**.

**Exp 9: KNN as a fourth model.** Added a KNN regressor (k=10, closer listings count more) on a small
set of columns (property type, city, area, furnished, water/electricity, bedrooms, bathrooms, area, plot
size) to the stack. Similar listings tend to have similar rents, and its errors differ from the other
models'. Validation MAE 99.25 → 98.72 (train 75.31) | **Kaggle 95.49**.

**Exp 10: Twin features.** A "twin" is another listing with the same key attributes. For each listing I
added the median rent of its twins and the number of twins found, at three levels of similarity
(strict: type, city, area, bedrooms, bathrooms, size, agency, furnished; medium: type, area, bedrooms,
bathrooms; loose: type, city, bedrooms). To stop a listing from seeing its own rent, the values for
training rows are computed out-of-fold (5 parts, each using medians from the other 4); validation and
test rows use the training rows only. Validation MAE 98.72 → 96.99 (train 76.01) | **Kaggle 91.91**
(best result).\
Issue: the first run failed with `KeyError: 'twin_full'`, because the modeling notebook was reading the
old CSV. Lesson: after changing `clean()`, re-run the cleaning notebook, re-export, and reload.
