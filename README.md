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

See [`experiments.md`](experiments.md) for the full log.

## Structure

- `Notebooks/01_data_cleaning.ipynb`: cleaning, exports cleaned files
- `Notebooks/02_eda.ipynb`: exploration
- `Notebooks/03_model_building.ipynb`: model, validation, submission
- `experiments.md`: experiment log

## Approach

- **EDA:** rent is heavily skewed, so the model predicts log(rent). About 54% of listings are
  missing the same group of columns, so this is kept as a feature.
- **Cleaning:** dropped empty/ID columns, repaired unrealistic areas, filled missing values,
  turned amenities into 0/1 columns, grouped rare agencies and agents.
- **Model:** Ridge linear regression in a scikit-learn pipeline (one-hot encoding + scaling),
  trained on log(rent), validated on a 20% hold-out of data.
