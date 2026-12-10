# AI-Based Spam Email and Message Detection System

This project is being built incrementally. **Phase 1 covers data collection and preparation only.**

## Phase 1 setup

Open a VS Code terminal in this project folder, then run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src\data_preparation.py
python src\inspect_dataset.py
```

## Phase 2 setup

Phase 2 preprocesses the exact Phase 1 balanced train, validation, and test
files. It does not refit preprocessing from test data.

```powershell
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
python src\preprocessing.py
python src\inspect_preprocessing.py
```

## Phase 3 setup

Phase 3 creates unigram and bigram TF-IDF features and combines them with
URL, message-length, and suspicious-pattern features. TF-IDF is fitted only
on the training split.

```powershell
python -m pip install -r requirements.txt
python src\feature_extraction.py
python src\inspect_features.py
python -m unittest discover -s tests -v
```

## Phase 6 setup

Phase 6 visualizes completed model metrics and confusion-matrix results.
Traditional model metrics are real validation/test outputs. DistilBERT results
are omitted until CPU training completes.

```powershell
python -m pip install -r requirements.txt
python src\evaluate_model.py
python src\compare_models.py
python src\generate_evaluation_visuals.py
python -m unittest discover -s tests -v
```

## Phase 5 setup

Phase 5 fine-tunes DistilBERT only on the training split and evaluates it on
the validation split. CPU execution is supported. The test split remains
held out until all traditional and advanced models have been compared.

```powershell
python -m pip install -r requirements.txt
python src\train_distilbert.py
python src\evaluate_distilbert.py
python -m unittest discover -s tests -v
```

## Phase 4 setup

Phase 4 trains and compares Multinomial Naive Bayes, Logistic Regression,
Linear SVM, Random Forest, and XGBoost on the same features. Hyperparameters
are selected with validation metrics. The test split is used only once for
the final evaluation.

```powershell
python -m pip install -r requirements.txt
python src\train_model.py
python src\evaluate_model.py
python -m unittest discover -s tests -v
```

The preparation script downloads the UCI SMS Spam Collection and Apache SpamAssassin public email corpus, combines and cleans them, removes duplicates, creates stratified train/validation/test splits, and writes CSV files under `dataset/processed/`.

Training and testing are not the same as prediction:

- **Training:** fitting a model on the training split.
- **Validation:** tuning decisions and model settings.
- **Testing:** final held-out evaluation after tuning is complete.
- **Prediction:** using a fitted model to classify a new message.

This phase intentionally does not train or hardcode any classifier.

Approved feedback is added to the training split during feature extraction.
Approving a correction in the feedback page retrains the models and selects
the best one using validation metrics; pending or rejected feedback is excluded.
The held-out test set is not used during this automatic retraining, so displayed
test metrics are marked stale until `python src\evaluate_model.py` is run.

## Run the application

```powershell
.venv\Scripts\Activate.ps1
python src\data_preparation.py
python src\preprocessing.py
python src\feature_extraction.py
python src\train_model.py
python src\evaluate_model.py
python src\compare_models.py
python src\generate_evaluation_visuals.py
python src\app.py
```

Open `http://127.0.0.1:5000`.

## Main routes

- `/` — project home
- `/detect` — spam detection and feedback
- `/dashboard` — prediction statistics
- `/comparison` — model comparison
- `/feedback` — administrator feedback review

## Architecture

```text
Raw SMS/Email
    -> Data cleaning and deduplicated split
    -> Text preprocessing
    -> TF-IDF + numeric suspicious-pattern features
    -> Traditional model training
    -> Random Forest final selection
    -> Flask prediction API
    -> SQLite prediction and feedback storage
    -> Responsive HTML/JavaScript interface
```

## Implementation status

Implemented:

- Real UCI SMS and SpamAssassin email datasets
- Reproducible train/validation/test splitting
- HTML, URL, currency, number, stop-word, lemmatization, and obfuscated-text handling
- TF-IDF with unigrams/bigrams
- Naive Bayes, Logistic Regression, Linear SVM, Random Forest, and XGBoost
- Real test metrics and confusion matrix
- Flask prediction API and SQLite storage
- Home, detection, dashboard, comparison, and feedback pages

DistilBERT is a future enhancement requiring enough CPU/GPU time. Approved
feedback retraining uses only the training and validation splits; it does not
train on the held-out test split.
