# Credit Card Fraud Detection System

A machine learning project that detects fraudulent credit card transactions in a highly imbalanced dataset (0.17% fraud), and chooses a decision threshold that balances catching fraud against raising false alarms.

## Dataset
- Kaggle: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group)
- 284,807 transactions, 31 columns: `Time`, `V1`-`V28` (anonymized PCA features), `Amount`, `Class`
- 492 frauds (0.173%), no missing values, 1,081 exact duplicate rows (kept)
- The CSV is not included in this repo (file size). Download it from Kaggle and place it in the project folder or upload it in Colab.

## Approach
1. **Stratified split:** 60% train / 20% validation / 20% test (`random_state=42`), keeping the fraud rate the same in every split.
2. **Exploratory analysis:** class imbalance, Amount and Time behaviour, fraud by hour of day, features most correlated with fraud (train data only).
3. **Models** (all fitted on training data only):
   - Baseline: StandardScaler + Logistic Regression
   - Class-weighted Logistic Regression
   - Random Forest (200 trees, balanced class weights)
4. **Feature engineering experiment:** 18 new row-wise features (time-of-day, log amount, summary statistics of V1-V28, feature interactions), evaluated on validation data only.
5. **Imbalance handling:** class weights (no resampling).
6. **Evaluation metrics:** PR-AUC, ROC-AUC, precision, recall, F1 and confusion matrices. Accuracy is not used for model selection because it is misleading at this imbalance.
7. **Model and threshold selection** on the validation set only (threshold chosen by maximising F1).
8. **Final evaluation** on the test set, run once.

## Results

### Validation (threshold 0.5)
| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline Logistic Regression | 0.7088 | 0.9643 | 0.8333 | 0.5063 | 0.6299 |
| Class-weighted Logistic Regression | 0.6790 | 0.9736 | 0.0599 | 0.8861 | 0.1123 |
| Random Forest | 0.8102 | 0.9462 | 0.9206 | 0.7342 | 0.8169 |

### Feature engineering (validation PR-AUC)
| Model | Raw features | + 18 engineered features |
|---|---|---|
| Logistic Regression | 0.7088 | 0.7683 |
| Random Forest | 0.8102 | 0.8004 |

The engineered features helped Logistic Regression but not Random Forest, so the final model uses the original features.

### Final test results (Random Forest, threshold 0.3198)
| Metric | Value |
|---|---|
| PR-AUC | 0.8585 |
| ROC-AUC | 0.9564 |
| Precision | 0.8817 |
| Recall | 0.8367 |
| F1-score | 0.8586 |

Confusion matrix: 56,853 true negatives, 11 false positives, 16 false negatives, 82 true positives (82 of 98 frauds caught).

A model that labels every transaction "legitimate" scores 99.83% accuracy while catching zero fraud, which is why PR-AUC, precision and recall are used instead.

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib (Google Colab)

## How to run
1. Open `CreditCardFraud.ipynb` in Google Colab.
2. Upload `creditcard.csv` when prompted.
3. Run all cells from top to bottom.

## Limitations
- Only 79 (validation) and 98 (test) fraud cases, so metrics are noisy; no cross-validation or confidence intervals.
- Random split rather than time-based split.
- Hyperparameters were not tuned.
- The threshold maximises F1, which treats false alarms and missed fraud equally; a real system would use actual business costs.
- Duplicate rows were not removed, so identical rows may appear in both train and test.
- V1-V28 are anonymized, so results cannot be interpreted in business terms.
- Exact numbers can shift slightly between scikit-learn versions.
