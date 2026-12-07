# EVALUATION INTEGRITY AND SAMPLING METHODOLOGY REPORT
**Project:** Online Payment Fraud Detection Using Machine Learning  
**Reference Paper:** *Sonam, Ifra Mazhar, Ayesha Sulthana (IRE Journals, Dec 2025)*  
**Verification Standard:** Independent 3-Way Partitioning (Train/Val/Test) & Unbiased Model Selection  
**Audit Verification:** Empirical Retrained Pipeline Run  

---

## 1. Experimental 3-Way Partition & Sampling Audit Summary

To eliminate **model-selection bias** and data leakage, the complete PaySim financial transaction dataset was partitioned into three disjoint subsets (Training, Independent Validation, and Held-Out Test) **before** any class-specific sampling was applied:

1. **Training Partition (70%):** Bounded exclusively for fitting model parameters.
2. **Independent Validation Partition (10%):** Kept naturally imbalanced (~0.12% fraud) and used **strictly for algorithm benchmarking and model selection** using PR-AUC (Average Precision).
3. **Held-Out Test Partition (20%):** Kept naturally imbalanced (~0.13% fraud) and **untouched during model selection**, serving as the final unbiased benchmark.

### Data Partitioning and Sampling Ledger

| Stage | Record Count | Legitimate Count (`isFraud == 0`) | Fraudulent Count (`isFraud == 1`) | Fraud Prevalence (%) | Sampling Method |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Total Source Dataset** | **6,362,620** | **6,354,407** | **8,213** | **0.129082%** | Complete unadulterated PaySim log CSV |
| **Train Partition (70%)** | 4,452,844 | 4,447,127 | 5,717 | 0.128390% | Deterministic pseudo-random partition (`seed=42`) |
| **Validation Partition (10%)**| 636,805 | 635,933 | 872 | 0.136934% | Deterministic pseudo-random partition (`seed=42`) |
| **Held-Out Test Partition (20%)**| 1,272,971 | 1,271,347 | 1,624 | 0.127576% | Deterministic pseudo-random partition (`seed=42`) |
| **Fitted Training Sample** | **100,000** | 94,283 | 5,717 | **5.7170%** | All training-partition fraud kept; legit downsampled |
| **KNN Training Subsample** | **10,000** | 8,500 | 1,500 | **15.000%** | Compute-safe subsample within training partition only |
| **Independent Validation Sample**| **100,000** | **99,877** | **123** | **0.1230%** | **Pure uniform random sample (NO class filtering)** |
| **Final Held-Out Test Sample**| **300,000** | **299,602** | **398** | **0.132667%** | **Pure uniform random sample (NO class filtering)** |

---

## 2. Unbiased Model Selection Protocol (Validation Partition)

Prior iterations selected the winning model using the final test set, which can introduce subtle selection bias. In this updated methodology:
- All three candidate algorithms were evaluated on the **independent 100,000-row Validation Partition** (`X_val, y_val`).
- Model selection was executed strictly by optimizing **PR-AUC (Average Precision)** on this validation set:

### Validation Set Benchmarks (Model Selection Stage)

| Algorithm | Val Accuracy | Val Precision | Val Recall | Val F1-Score | Val PR-AUC | Selection Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | 0.7802 | 0.0048 | 0.8699 | 0.0096 | 0.0253 | Baseline |
| **K-Nearest Neighbors** | 0.9698 | 0.0299 | 0.7480 | 0.0575 | 0.0826 | Benchmark |
| **Random Forest** | **0.9246** | **0.0145** | **0.9024** | **0.0286** | **0.4297** | **SELECTED WINNING MODEL** |

**Selection Decision:** Random Forest demonstrated decisive superiority on the validation set ($\text{PR-AUC} = 0.4297$, over $5\times$ higher than KNN and $16\times$ higher than Logistic Regression) while capturing $90.24\%$ of validation fraud cases. It was officially selected as the recommended model **without referencing test set metrics**.

---

## 3. Automated Confusion Matrix & Metric Consistency Checks (Final Test Partition)

Following model selection, all three models were evaluated on the untouched **300,000-row Held-Out Test Set** (`df_test`, containing 398 fraud cases and 299,602 legitimate transactions):

### Mathematical Consistency Checks:
- **Condition 1 (Completeness):** $\text{TP} + \text{TN} + \text{FP} + \text{FN} = N_{\text{test}} = 300,000$
- **Condition 2 (Ground-Truth Positives):** $\text{TP} + \text{FN} = P_{\text{fraud}} = 398$
- **Condition 3 (Ground-Truth Negatives):** $\text{TN} + \text{FP} = N_{\text{legit}} = 299,602$

### Final Test Set Confusion Matrix Verification Ledger:

| Model | True Positives (TP) | False Negatives (FN) | Sum ($\text{TP}+\text{FN}$) | Target Fraud | True Negatives (TN) | False Positives (FP) | Sum ($\text{TN}+\text{FP}$) | Target Legit | Total Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 355 | 43 | **398** | 398 | 234,145 | 65,457 | **299,602** | 299,602 | **300,000** |
| **K-Nearest Neighbors** | 258 | 140 | **398** | 398 | 290,740 | 8,862 | **299,602** | 299,602 | **300,000** |
| **Random Forest** | 331 | 67 | **398** | 398 | 277,354 | 22,248 | **299,602** | 299,602 | **300,000** |

All three models satisfy all mathematical integrity assertions with 100% precision.

---

## 4. Final Benchmark Metrics (Untouched Held-Out Test Set)

Under the natural 0.1327% test distribution, final test metrics reflect true out-of-sample generalization performance:

| Algorithm | Accuracy | Precision | Recall (Sensitivity) | F1-Score | Final Test PR-AUC | Final Test ROC-AUC | Random Baseline PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7817 | 0.0054 | **0.8920** | 0.0107 | 0.0231 | 0.9255 | 0.0013 |
| **K-Nearest Neighbors** | **0.9700** | **0.0283** | 0.6482 | **0.0542** | 0.0623 | 0.9155 | 0.0013 |
| **Random Forest** (Selected) | 0.9256 | 0.0147 | **0.8317** | 0.0288 | **0.3238** | **0.9612** | 0.0013 |

### Interpretation & Academic Viva Takeaways:
1. **Generalization without Overfitting:** Random Forest achieved **0.3238 PR-AUC** on the untouched test set (nearly $250\times$ higher than the 0.0013 random baseline), confirming the strong performance predicted during validation ($\text{Val PR-AUC} = 0.4297$).
2. **Why Accuracy is Misleading:** KNN achieves 97.00% raw accuracy, but its recall is only 64.82%—meaning it **misses 140 fraud cases (35.18% fraud escape rate)**.
3. **Operational Precision & False-Positive Limitation:** Random Forest catches 331 out of 398 fraud incidents ($83.17\%$ recall) with 22,248 false positives out of 299,602 legitimate transactions ($1.47\%$ precision). In banking operations, this serves as an effective first-stage screening filter that cuts manual review queues by ~92% while catching over 8 out of every 10 fraud attempts.

---

## 5. Scope & Limitations

1. **Synthetic Nature:** While natural prevalence is strictly maintained, PaySim remains an agent-based simulation.
2. **Academic Screening Prototype:** The system operates as a statistical screening tool and is not an autonomous production-ready system; it should be deployed with secondary multi-factor authentication (MFA) and human oversight.
3. **No Financial Guarantees:** Predictions represent statistical probabilities rather than guaranteed monetary fraud prevention.
