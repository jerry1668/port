# port
# Severity Assessment of Maritime Accidents in Ports and Near-Port Waters
This project conducts binary classification to evaluate the severity of maritime accidents in ports and near-port waters based on human, managerial, vessel, and environmental characteristics prior to accident occurrence. The experiments compare twenty combinations formed by four feature ranking methods (MI, LASSO, mRMR, and Boruta-SHAP) and five classification models (XGBoost, Random Forest, FT-Transformer, TabNet, and TabPFN). Each combination is evaluated via nested cross-validation, held-out testing, and analyses of feature selection stability. The model output represents the probability that an accident sample is classified as Very serious, which is intended for post-hoc severity assessment rather than the probability of accident occurrence.

## Data and Labels
The main experiments of this paper draw on accident records from nine countries spanning 1995 to 2025. After filtering for complete cases, a total of 1,382 records remain, including 774 General cases and 608 Very serious cases. Stratified jointly by the binary label and temporal grouping, the dataset is split at an 8:2 ratio with random seed 42, yielding 1,105 records in the development set and 277 records in the independent held-out test set.

Inputs support CSV, XLSX, and XLS files, with column names required to match those defined in the script.

Twenty-three predictor variables are considered as candidate model inputs. `Country` and `Year` are used for stratification and sample logging and are not fed into the predictive models. `File_Name` is excluded from model training but retained in the sample inventory and per-sample prediction outputs.

The current script raises an error upon encountering missing values, Unknown entries, or unmappable values. It does not perform missing-value imputation or automatic complete-case filtering on raw data.

## Experimental Workflow
1. Outer 5-fold and inner 3-fold nested cross-validation are implemented on the development set. Redundancy filtering and feature ranking are repeated within each training partition. The inner validation identifies the optimal feature count N* for each “feature ranking method × model” combination, while the outer validation assesses the full pipeline.
2. A separate 5-fold validation is run on the entire development set to determine the final N* for each combination. Candidate feature counts start at 5 with a step size of 2, supplemented by feature counts adjacent to the F1 peak previously evaluated for each model. The value yielding the highest average validation F1 is selected; in the event of identical unrounded F1 scores, the smaller N is preferred.
3. The final model is trained on the full development set, and Accuracy, Precision, Recall, F1, and ROC-AUC are reported on the independent held-out test set with a fixed binary classification threshold of 0.5. The held-out test set is not used for selecting N*, model combinations, or hyperparameters.
4. Feature selection stability metrics including the Nogueira stability score, Jaccard similarity, selection frequency, and the distribution of N* are aggregated from the features selected across the five outer folds. Three repeated 5-fold runs are further conducted to diagnose ranking and subset stability under a fixed N*.

Standardization parameters are fitted only within the current training partition. No external one-hot encoding, PCA, or SMOTE is applied. XGBoost uses its native categorical handling; FT-Transformer and TabNet adopt categorical embeddings; TabPFN receives explicit indices for categorical columns; Random Forest and LASSO use single-column integer encoding.

Boruta-SHAP is implemented in-script as a shadow-feature ranking procedure. It leverages XGBoost’s native Tree SHAP, ranks features by hit ratio and mean absolute SHAP contribution, and selects N* through cross-validation over eight ranking iterations.

## Computational Environment
Python 3.11 is used. Required dependencies include `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `matplotlib`, `torch`, `pytorch-tabnet`, and `tabpfn`. An appropriate Excel engine is additionally required for Excel input and merged workbook output; `openpyxl` is recommended for XLSX files.

The dataset will be released at a later date.
