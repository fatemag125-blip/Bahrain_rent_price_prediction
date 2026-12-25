# Bahrain_rent_price_prediction

Kaggle competition (DSB4): predict monthly rent (BHD) for Bahrain rental listings.
Metric: Mean Absolute Error (MAE).

**Author:** Fatema Ghanem

## Results

| Model | Validation MAE | Kaggle |
|---|---|---|
| Median baseline | ~262 | n/a |
| Ridge regression (Exp. 1) | 113.78 | 113.48 |
| Ridge + agent_id (Exp. 2) | 112.37 | 112.17 |
| + keyword flags (Exp. 3) | 110.32 | 110.32 |
| + grid cells, bedrooms × governorate (Exp. 4) | 107.48 | 108.24 |
| Ensemble: Ridge + Bagging + Boosting (Exp. 6) | 101.42 | 99.56 |
| Ridge on 485 columns, trees on 72 (Exp. 7) | 99.90 | 96.65 |
| All models on 485 columns (Exp. 8) | 99.25 | 95.81 |
| + KNN as a fourth model (Exp. 9) | 98.72 | 95.49 |
| **+ twin features (Exp. 10), final model** | **96.99** | **91.91** |

See [`Experiments.md`](Experiments.md) for the full log.

## Structure

- `Notebooks/01_data_cleaning.ipynb`: cleaning, exports cleaned files
- `Notebooks/02_eda.ipynb`: exploration
- `Notebooks/03_model_building.ipynb`: models, validation, submission
- `Experiments.md`: experiment log

## Approach

- **EDA:** rent is heavily skewed, so the models predict log(rent). About 54% of listings are
  missing the same group of columns, so this is kept as a feature.
- **Cleaning:** dropped empty/ID columns, repaired unrealistic areas, filled missing values,
  turned amenities into 0/1 columns, grouped rare agencies and agents, and created location
  cells, keyword and word columns, and interaction features.
- **Baseline model:** Ridge linear regression in a scikit-learn pipeline (one-hot encoding + scaling),
  trained on log(rent), validated on a 20% hold-out of the data.
- **Final model:** a stacking ensemble of Ridge, bagged decision trees, gradient boosting and KNN.
  Ridge and the tree models use all the columns (interactions, word columns and the twin features);
  KNN uses a small set of columns (property type, city, area, furnished, bedrooms, bathrooms, size).
  "Twin features" (the median rent of similar listings, computed out-of-fold so a listing never sees
  its own rent) were added on top. A final linear model learns how much to trust each of the four models.

## Run

The competition data is not included in this repository. Download `train.csv`, `test.csv` and
`sample_submission.csv` from the Kaggle competition page and place them in the same folder as the
notebooks, then run the notebooks in order: 01 (creates `train_clean.csv` and `test_clean.csv`),
02, 03 (creates the submission file).\
Requirements: pandas, numpy, scikit-learn, matplotlib, seaborn.
