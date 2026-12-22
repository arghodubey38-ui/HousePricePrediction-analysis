# House Price Prediction

A machine learning project that predicts the selling price of a house from its physical features, location and condition, using Linear Regression.

## Dataset

The data is read from `HousePricePrediction.csv`. It has 2919 rows and 13 columns. `SalePrice` is available for 1460 rows.

| Column | Description |
| --- | --- |
| Id | Unique identification number of the house |
| MSSubClass | Numerical code for the type of dwelling |
| MSZoning | General zoning classification |
| LotArea | Lot size in square feet |
| LotConfig | Lot configuration (Inside, Corner, etc.) |
| BldgType | Type of dwelling (1Fam, 2Fam, Duplex, etc.) |
| OverallCond | Overall condition rating of the house |
| YearBuilt | Original construction year |
| YearRemodAdd | Year of remodelling or additions |
| Exterior1st | Exterior covering of the house |
| BsmtFinSF2 | Type 2 finished basement area in square feet |
| TotalBsmtSF | Total basement area in square feet |
| SalePrice | Selling price of the house (target) |

## Workflow

1. Load and explore the data.
2. Fill missing `SalePrice` values with the mean price.
3. Drop rows that have any other missing values.
4. One-hot encode `MSZoning`, `LotConfig`, `BldgType` and `Exterior1st`.
5. Split the data into training (80%) and test (20%) sets with `random_state=0`.
6. Train a Linear Regression model and evaluate it.
7. Repeat the training with features scaled using `StandardScaler`.

## Results

| Metric | Value |
| --- | --- |
| R2 score | 0.374 |
| Mean Absolute Error | 30,830 |
| Root Mean Squared Error | 41,139 |
| Mean Absolute Percentage Error | 18.7% |

Feature scaling gave the same results, which is expected for ordinary Linear Regression.

## Limitations

Missing `SalePrice` values are filled with the mean before the train test split. As a result, both the training and test sets contain prices that are not real, so the metrics above do not reliably show how accurate the model is on actual sales.

## Requirements

- Python 3
- pandas
- numpy
- scikit-learn
- Jupyter Notebook

## How to Run

1. Install the libraries:

   ```
   pip install pandas numpy scikit-learn notebook
   ```

2. Place `HousePricePrediction.csv` in the same folder as the notebook.

3. Open the notebook and run all cells:

   ```
   jupyter notebook HousePricePrediction.ipynb
   ```

## Future Improvements

- Train and evaluate only on rows with a known `SalePrice`.
- Remove the `Id` column from the input features.
- Try other models such as Ridge, Random Forest or Gradient Boosting.
- Use cross validation for a more reliable evaluation.
