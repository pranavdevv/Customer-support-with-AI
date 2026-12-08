# AI-Assisted Customer Support Ticket Triage

An end-to-end NLP web application that automatically triages incoming customer support tickets. Given a ticket subject and description, the backend cleans the text, predicts the support intent (`billing`, `technical`, `account`, `shipping`, `refund`, or `general`) with a confidence score and low-confidence review flag, assigns an explainable rule-based priority (`High`, `Medium`, or `Low`), and retrieves the top 3 matching FAQ knowledge-base articles using hybrid keyword (BM25) and semantic embedding search, persisting tickets and agent overrides in SQLite.

## Architecture

```text
Browser (HTML / CSS / JS)
   │
   ▼
Flask API (app.py)
   │
   ├──► preprocess.py  (entity masking, negation-preserving clean)
   ├──► classifier.py  (TF-IDF bigrams + Logistic Regression)
   ├──► priority.py    (rule-based urgency score + reasons)
   └──► search.py      (BM25 keyword + sentence-transformers / LSA fallback)
   │
   ▼
SQLite (data/tickets.db)
```

## Setup & Running Locally

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   ```
   - **Windows (cmd/PowerShell):** `venv\Scripts\activate`
   - **macOS / Linux:** `source venv/bin/activate`

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Train the intent classifier (`models/intent_model.joblib`):
   ```bash
   python train.py
   ```
   *(Optional)* View confusion matrix and misclassified examples:
   ```bash
   python evaluate.py
   ```

4. Start the web app:
   ```bash
   python app.py
   ```
   Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

> **Note:** On the first run, `sentence-transformers` downloads the `all-MiniLM-L6-v2` model (~90 MB). If the model cannot be downloaded or imported, semantic search automatically falls back to TF-IDF + TruncatedSVD (LSA) embeddings and logs a warning so the app still runs.

## Model Performance (`train.py`)

Trained on 270 synthetic labelled tickets (45 per intent across 6 classes) with a stratified 80/20 split (`random_state=42`):

- **Test Accuracy (80/20 split):** `0.8333` (83.33%)
- **Test Macro F1 (80/20 split):** `0.8368`
- **5-Fold Cross-Validation Macro F1:** `0.8001` (std = `0.0617`)

## Running Tests

```bash
pytest -v
```

## Limitations & Future Work

- **Limitations:**
  - Small, synthetic training dataset (270 examples across 6 intents).
  - Rule-based priority scoring is static and does not learn from ticket outcomes.
  - English-only preprocessing, classifier, and FAQ corpus.
  - No user authentication or role-based access control.
- **Future Work:**
  - Periodically retrain the intent classifier using stored agent overrides (`intent_overridden` / `priority_overridden`).
  - Fine-tune a transformer classifier once sufficient production ticket volume is collected.
  - Add sentiment analysis and multi-language support.
