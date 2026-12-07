# DATA SAMPLING AND EVALUATION AUDIT REPORT
**Project:** Online Payment Fraud Detection Using Machine Learning  
**Reference Paper:** *Sonam, Ifra Mazhar, Ayesha Sulthana (IRE Journals, Dec 2025)*  
**Audit Date:** Current System Audit  
**Audited Artifacts:** `src/data_loader.py`, `src/preprocessing.py`, `train_model.py`, `models/model_metrics.json`

---

## 1. Executive Summary

A rigorous audit of the data loading, sampling, and evaluation pipeline revealed a critical methodological flaw in how the evaluation dataset was constructed:
- The raw PaySim dataset contains **6,362,620 transactions**, of which **8,213 are fraudulent** (**0.129082% natural prevalence**).
- The previous implementation in `src/data_loader.py` retained **all 8,213 fraud records** while aggressively undersampling legitimate transactions to reach 100,000 rows.
- This class-specific sampling was applied **before** the train/test split.
- Consequently, the 20% held-out test partition inherited an artificial **8.215% fraud prevalence** (1,643 fraud cases in 20,000 test rows)—an inflation of **~63.6×** over reality.
- While class balancing is an acceptable technique *exclusively within training data*, applying it to the held-out evaluation set invalidates real-world performance metrics (especially Precision and PR-AUC).

---

## 2. Audit Findings Against Questions

### 1. How was the 100,000-row sample constructed?
In `src/data_loader.py` (lines 168–193), the function `load_dataset_uniform_sample`:
```python
# Lines 174-175:
fraud_mask = chunk[TARGET_COLUMN] == 1
combined_subset = pd.concat([sampled_subset, chunk[fraud_mask]]).drop_duplicates()

# Lines 183-193:
fraud_rows = df_sampled[df_sampled[TARGET_COLUMN] == 1]
needed_non_fraud = max(0, max_samples - len(fraud_rows))
sampled_non_fraud = non_fraud_rows.sample(n=min(len(non_fraud_rows), needed_non_fraud), random_state=random_seed)
df_final = pd.concat([fraud_rows, sampled_non_fraud], ignore_index=True)
```
The loader iterated through the raw CSV in chunks of 250,000 rows, extracted **100% of all fraud records** across all 6.36 million rows (8,213 fraud records), and then randomly sampled 91,787 legitimate records to produce exactly 100,000 rows.

### 2. Were all fraud records retained while legitimate records were downsampled?
**Yes.** All 8,213 fraudulent transactions from the 6.36M file were forcibly concentrated into the 100,000 sample, while 6,354,407 legitimate transactions were reduced to 91,787 transactions.

### 3. Did class-specific sampling occur before the train/test split?
**Yes.** The class-specific sampling occurred during the initial ingestion phase in `load_dataset_uniform_sample`. The subsequent stratified train/test split in `train_model.py` (`split_data_stratified`) partitioned this already-distorted 100,000-row DataFrame into 80,000 training records and 20,000 test records.

### 4. Did the reported training and testing counts accurately describe the actual data?
The reported counts accurately described the *in-memory manipulated sample* (80,000 training rows with 6,570 fraud; 20,000 testing rows with 1,643 fraud), but they **severely mischaracterized the natural distribution of the financial transaction domain**.

### 5. Were evaluation results based on a naturally distributed test dataset?
**No.** The held-out test dataset contained an 8.215% fraud prevalence (1 fraud in every 12 transactions). In the real PaySim financial system, fraud prevalence is **0.129%** (1 fraud in every 775 transactions). This artificial concentration inflated Precision and PR-AUC scores.

---

## 3. Real CSV Source Counts and Baseline Statistics

The following ground-truth counts were verified directly from `data/PS_20174392719_1491204439457_log.csv` via chunked stream aggregation:

| Metric | Ground Truth Value |
| :--- | :--- |
| **Total Transaction Rows** | **6,362,620** |
| **Total Legitimate Transactions (`isFraud == 0`)** | **6,354,407** |
| **Total Fraudulent Transactions (`isFraud == 1`)** | **8,213** |
| **Natural Fraud Prevalence** | **0.129082%** (1 in ~774.7 transactions) |
| **Natural Legitimate Prevalence** | **99.870918%** |

---

## 4. Root Cause and Impact Analysis

1. **Precision Inflation:** In an 8.2% fraud environment, a classifier with a modest false positive rate will appear to have a high Precision (e.g., ~48% to 68%). When deployed in a 0.129% natural environment, the exact same false positive rate produces vastly more false positives than true positives, resulting in much lower true operational Precision.
2. **PR-AUC Distortion:** The baseline (random guess) PR-AUC equals the positive class prevalence. At 8.215%, the baseline is 0.082; at 0.129%, the baseline is 0.00129. Measuring PR-AUC on an artificially enriched test set overstates performance.
3. **Correct Scientific Methodology Required:**
   - **Split First:** The complete dataset must be cleanly partitioned into Training and Held-Out Evaluation partitions BEFORE any class-specific sampling.
   - **Preserve Natural Test Distribution:** The held-out evaluation dataset must NEVER be oversampled or class-balanced; it must mirror the natural 0.129% fraud prevalence.
   - **Training Resampling Encapsulation:** Any undersampling of legitimate transactions or balancing must be applied **strictly and exclusively to the training partition**.
