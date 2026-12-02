# Early Prediction of Sepsis

An educational machine learning project using the PhysioNet/Computing in Cardiology Challenge 2019 hourly patient records. It trains a baseline classifier to estimate the probability of the supplied `SepsisLabel` for each hourly record.

> **Important:** This is a student project and research baseline. It is not a medical device, has not been clinically validated, and must not be used to diagnose or treat anyone. A model score is not a clinical decision.

## What is included

- `src/train.py` loads patient `.psv` files, separates patients into training, validation, and test sets, trains a model, selects a threshold on validation data, and saves a model plus evaluation metrics.
- `src/predict.py` loads the trained artifact and creates per-hour risk predictions for new Challenge-format records.
- `requirements.txt` lists Python packages.
- `artifacts/` and `predictions/` are created when the scripts run.

## Dataset and setup

Get the Challenge 2019 data from the [official PhysioNet dataset page](https://physionet.org/content/challenge-2019/1.0.0/). Follow its access and data-use requirements. Keep the downloaded records in a local directory such as `data/training/`; the scripts search nested folders for `.psv` files. Each file represents one patient, uses `|` as the separator, and includes a `SepsisLabel` column.

Use Python 3.10 or newer. From this project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\train.py --data-dir data\training
```

Training writes `artifacts/sepsis_model.joblib` and `artifacts/metrics.json`. Run inference after training:

```powershell
python src\predict.py --model artifacts\sepsis_model.joblib --input data\example_patient.psv
```

For a folder of patients, pass the folder to `--input`. Predictions are written as CSV files to `predictions/` by default. Each row includes the original data plus `SepsisRisk` (a model probability) and `SepsisPrediction` (0/1 at the chosen threshold).

### One-click Windows runner

Double-click `Run-Sepsis-Project.bat`. Choose **1** to start background training or **2** to score one patient `.psv` file. For prediction, enter the full path or a path relative to the project folder; the resulting CSV opens automatically. Python and the packages in `requirements.txt` must already be installed. The batch file uses `.venv` if it exists, otherwise it uses Python on `PATH`.

### Start training in the background on Windows

After Python and the packages in `requirements.txt` are installed, start the independent background run from PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\Start-Training.ps1
```

The launcher returns immediately. Training runs in a separate hidden PowerShell process, reads only the local `archive/` files, and does not need an internet connection or this chat to remain open. It writes a log and a `RUNNING`, `COMPLETED`, or `FAILED` status file under `logs/`, then shows a Windows popup when it finishes. Keep the computer powered on and signed in for the popup; the log and status file are still saved if a popup cannot be shown. Install Python dependencies before going offline.

## How it was built, step by step

1. **Read the records.** The loader discovers `.psv` files recursively, reads each as a pipe-delimited table, checks for `SepsisLabel`, and derives a patient ID from the file name.
2. **Choose predictors.** All numeric columns other than the label and internal patient ID are used. The label is never given to the model as an input. Unparseable measurements become missing values.
3. **Separate patients.** A group-aware split assigns entire patients to training (about 60%), validation (about 20%), or final test (about 20%). Multiple hourly records from one patient cannot appear in more than one set. This gives a more honest estimate than randomly splitting individual rows.
4. **Handle missing measurements.** The Challenge records contain missing lab values. A median imputer learns replacement values using the training set only, and adds indicators for missingness. The transformation is bundled with the classifier so inference applies the same steps.
5. **Train the model.** A scikit-learn histogram gradient boosting classifier learns patterns between measurements and the hourly label. Positive rows receive greater sample weight to account for label imbalance.
6. **Pick a working cutoff.** The validation set is used to choose the probability threshold with the best F1 score among thresholds from 0.01 to 0.99. This is a simple project choice, not a clinically established operating point.
7. **Evaluate once on held-out patients.** The saved JSON includes PR-AUC (average precision), ROC-AUC, precision, recall/sensitivity, F1, a confusion matrix, and class counts for validation and test. With rare positive rows, PR-AUC and recall are especially useful to inspect alongside false alarms.
8. **Save and reuse.** `joblib` saves the fitted preprocessing and model, feature names, and selected threshold. The prediction script aligns each input table to those feature names, computes row-wise probabilities, and writes CSV outputs.

## Understanding the output

`SepsisRisk` is the model's estimated probability for that row under this training setup. `SepsisPrediction` is 1 when the probability meets or exceeds the validation-selected cutoff. It is an hourly-row classifier using the Challenge's provided target and current row measurements; it is not a complete reproduction of the official Challenge scoring procedure. The official Challenge labels are shifted to request early prediction, and the official score considers timing, so assess this project with that context in mind.

Review `artifacts/metrics.json` after training. A high ROC-AUC alone can be misleading when sepsis labels are uncommon; compare PR-AUC, sensitivity, precision, and the confusion matrix. Metrics vary with data split, package versions, and training choices. The results below are from the archive included with this project.

### Results from the included archive run

The model was trained locally from the `.psv` files in `archive/` (40,336 patient files total). The patient split assigned 24,201 patients to training, 8,067 to validation, and 8,068 to test. On the held-out test rows, the validation-selected threshold was 0.83:

| Metric | Test result |
| --- | ---: |
| Rows / positive rows | 310,997 / 5,247 |
| PR-AUC (average precision) | 0.095 |
| ROC-AUC | 0.812 |
| Precision | 0.126 |
| Recall / sensitivity | 0.268 |
| F1 | 0.172 |
| True positives / false negatives | 1,408 / 3,839 |
| False positives / true negatives | 9,749 / 296,001 |

The 95.6% accuracy is not a useful summary by itself because positive hourly labels are rare. This baseline misses many positive rows and generates many false alarms, so it should be presented as a learning exercise, not as a dependable early warning system. The full precision values are saved in `artifacts/metrics.json`.

## Suggested project presentation

Explain the prediction target, patient-level split, missing-data handling, class imbalance, model choice, threshold selection, and evaluation metrics. Include the run's actual `metrics.json`, note false positives and false negatives, and discuss limitations such as dataset population, sparse measurements, and lack of external clinical validation.
