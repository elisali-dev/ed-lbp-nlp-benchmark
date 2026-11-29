# Experimental Protocol

**Project:** Predicting ICD-Defined Low Back Pain from Emergency Department Chief Complaints: A Comparative NLP Study

**Milestone:** Model development complete | **Scope:** P4–P5 | **Revised:** 28 November 2026

This document records the shared experimental decisions established in P3 and the evaluation controls specified in `research_plan.md`. It is the implementation reference for all subsequent model notebooks. Model-specific configurations and their selected values are documented separately. P1–P3 outputs and P4 model artifacts are reused without regenerating labels, partitions or trained models.

**Scope revision:** Before held-out test evaluation, the planned training data efficiency experiment and optional knowledge-guided LLM are removed to keep the individual course project manageable. The fixed partitions, six model configurations and evaluation metrics remain unchanged. Previously generated training subsets are archived for future work. No test performance informed this decision.

**Research question:** How do different NLP models compare in their ability to predict ICD-defined low back pain from emergency department chief complaints?


## 1. Dataset and prediction task

| Component | Final decision |
|---|---|
| Modeling population | 422,682 ED encounters from 204,509 unique patients |
| Prediction task | Binary classification of ICD-defined LBP |
| Model input | Common preprocessed chief complaint only |
| Reference label | NCQA ICD-defined binary LBP label |
| Positive prevalence | 3.86% |
| Negative-to-positive ratio | 24.89:1 |
| Unit of prediction and evaluation | Encounter (stay_id) |


### Fixed dataset summary

| Partition | Encounters | Patients | Positive | Negative |
|---|---:|---:|---:|---:|
| Train | 295,877 | 143,119 | 11,429 | 284,448 |
| Validation | 42,268 | 20,483 | 1,632 | 40,636 |
| Test | 84,537 | 40,907 | 3,266 | 81,271 |
| Total | 422,682 | 204,509 | 16,327 | 406,355 |

Dataset: MIMIC-IV-ED v2.2. The model input is `chiefcomplaint_clean`; the target is `lbp_label`. Identifiers are used for linkage and tracking only. The reference label indicates agreement with recorded diagnoses matched to the frozen NCQA ICD value sets, not independently validated clinical disease status.

## 2. Fixed patient-grouped partitions

| Component | Final decision |
|---|---|
| Grouping unit | Patient (subject_id) |
| Stratification target | Encounter-level lbp_label |
| Splitting algorithm | StratifiedGroupKFold |
| Splitting strategy | Two-stage fixed splitting |
| Stage 1 | n_splits=5; first fold as test, remaining folds as development |
| Stage 2 | n_splits=8 within development; first fold as validation, remaining folds as training |
| Target partition proportions | 70% training / 10% validation / 20% test |
| Input ordering | Sort by stay_id before splitting |
| Shuffle | True |
| Splitting random seed | 42 for both stages |
| Cross-validation | Not performed; the algorithm is used to construct fixed partitions |
| Patient overlap across partitions | Strictly zero |
| Encounter overlap across partitions | Strictly zero |
| Encounter coverage | 100% |
| Split proportion tolerance | Absolute deviation ≤ 0.5 percentage points |
| Class prevalence tolerance | Absolute deviation ≤ 0.1 percentage points from overall prevalence |
| Tolerance failure handling | Investigate and document; no arbitrary seed switching or manual encounter reassignment |
| Identical complaint strings across partitions | Allowed when associated with different patients |
| Partition consistency | All six models use the same fixed partitions |

## 3. Class imbalance and preprocessing

| Component | Final decision |
|---|---|
| Class imbalance handling | Inverse-frequency class weighting |
| M1–M3 class weighting | class_weight="balanced" |
| M4 class weighting | Weighted cross-entropy |
| Class weight calculation | Recalculate using the full training partition |
| Oversampling / undersampling / SMOTE | Not applied for class balancing |
| Common preprocessing | Completed in Notebook 03 |
| Model-specific preprocessing | Performed within each model pipeline |
| Vocabulary fitting | Full training partition only |
| IDF estimation | Full training partition only |
| Other learned transformations | Full training partition only |
| Model initialization | Independent training from the original initialization or pretrained checkpoint, as applicable |

## 4. Development and evaluation controls

| Component | Final decision |
|---|---|
| Model development | Training and validation partitions only |
| Hyperparameter selection | Development data only |
| Classification threshold selection | Validation partition only, where applicable |
| Zero-shot prompts | Fixed without label-driven refinement |
| Test set access | Final evaluation after all core experimental configurations are frozen |
| Primary evaluation metric | Positive-class F1 |
| Supporting metrics | Precision, recall, confusion matrix, AP and AUROC where applicable |
| Test outcome use | No model, threshold, rule or prompt changes based on test performance |


### Model comparison and evaluation

| ID | Method | Final evaluation configuration |
|---|---|---|
| M0 | Rule-based regex | Frozen five-keyword rule |
| M1 | Word TF-IDF + logistic regression | Full training; C=0.1; threshold=0.90 |
| M2 | Character TF-IDF + logistic regression | Full training; C=1; threshold=0.90 |
| M3 | Frozen Bio_ClinicalBERT + logistic regression | Full training; C=0.1; threshold=0.90 |
| M4 | Fine-tuned Bio_ClinicalBERT | Full training; learning rate=2e-5; epoch 1 checkpoint; threshold=0.85 |
| M5 | Zero-shot local Qwen3.5:9b | Frozen v1 prompt; direct binary prediction |

The selected values above document the completed development runs. Saved model configurations and artifacts are the authoritative implementation references; verify agreement before test inference. Do not retrain or reselect configurations during final evaluation. M1–M3 select C and threshold jointly by validation F1, resolving ties by smaller C then higher threshold. M4 selects learning rate, epoch and threshold by validation F1, resolving ties by smaller learning rate, earlier epoch then higher threshold.

Use positive label 1 and `zero_division=0` for classification metrics. Report positive-class F1, precision, recall and confusion matrix for all models; report average precision (AP) and AUROC for M1–M4. AP is not trapezoidal PR-curve area. Do not invent confidence scores for hard-label models.

For supervised models, select the threshold maximizing validation F1 from 0.05, 0.10, ..., 0.95 (19 candidates); resolve ties using the higher threshold. Freeze the selected threshold before test evaluation. M0 and M5 use direct binary predictions. All six configurations are frozen before final test evaluation. No independent robustness, fairness, XAI, calibration, temporal drift or computational-efficiency experiment is planned.

## 5. Final test evaluation

Use `05_final_evaluation.ipynb` to load the existing model configurations and saved artifacts, select the 84,537 test encounters using the fixed partition file, and produce predictions on exactly the same encounter population for M0–M5. Preserve encounter order and verify prediction alignment, complete coverage and binary labels. Do not recompute the partitions or refit any learned transformation. Report the common test metrics and confusion matrices; compare F1 differences descriptively without claiming statistical significance or equivalence.

For M5, reuse `m5_config.json`, the frozen v1 prompt and `m5_prediction_cache.sqlite` from `results/04d_zero_shot_llm/`. Confirm the installed model digest and inference configuration match the saved configuration before reusing cache entries. Use local sequential inference for exact unseen texts only. Accept completed binary outputs without thinking output, with at most three attempts using unchanged settings, a 120-second timeout and one-second retry delay. Stop and resume on persistent failure; do not silently impute a prediction or drop an encounter. Map cached predictions to every test encounter. No test labels are used for inference or caching.

If an implementation issue arises, document it and resolve it without using test performance to select model settings. Retain the full evaluation population; do not introduce a smaller test subset or new experimental condition after viewing test performance.

## 6. Data outputs and reproducibility

| Component | Final decision |
|---|---|
| Modeling dataset | modeling_dataset.csv — already saved and validated |
| Partition membership file | dataset_splits.csv |
| Partition membership schema | stay_id, split |
| Archived training subset membership file | training_subsets.csv (not used in final evaluation) |
| Subset membership format | Wide format, one row per training encounter |
| Subset membership schema | stay_id, seed_42, seed_123, seed_2026 |
| Membership encoding | Smallest training fraction containing each encounter |
| Software reproducibility | Record relevant package versions and random seeds |
| Output validation | Verify saved files against in-memory membership data |
| Data storage | Local results/03_experimental_setup/ |
| GitHub | Code and documentation only; patient-level data excluded |


Store structured model results with model ID, partition, sample counts, configuration, threshold where applicable and metrics. Record relevant software versions, model revisions, prompts and configurations. Keep restricted encounter data, identifiers, clinical text, predictions, splits, embeddings and trained artifacts in controlled local or authorized environments; exclude `results/` and `models/` from Git and inspect notebook outputs before publication. Do not upload restricted data to unapproved services.

## 7. Literature foundation

| Component | Literature reference | Adopted principle |
|---|---|---|
| Fixed experimental partitions | Xie et al. (2022) | Common held-out benchmark |
| Comparative NLP evaluation | Lee et al. (2019); Chang et al. (2020) | Consistent evaluation conditions |
| Data separation | Valmianski et al. (2019) | Control dependencies between training and evaluation data |
| Preprocessing and evaluation integrity | Weidman et al. (2026), including implementation review | Critical implementation review informs our decision to avoid evaluation-corpus-dependent transformations |
| Group-aware stratification | Scikit-learn StratifiedGroupKFold | Patient separation with approximate class stratification |
