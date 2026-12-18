# Intelligent News Article Classifier & Summarizer

An end-to-end Python NLP pipeline that categorizes multi-domain news articles (`Tech`, `Business`, `Sports`, `Health`) and generates concise extractive summaries without hallucination risk.

## Architecture

1. **Preprocessing (`src/preprocess.py`)**: Regex HTML/noise stripping, NLTK tokenization, stop-word filtering, and WordNet lemmatization.
2. **Topic Classification (`src/classifier.py`)**: Unigram + bigram TF-IDF vectorization paired with a class-balanced Logistic Regression classifier.
3. **Extractive Summarization (`src/summarizer.py`)**: Graph-based TextRank sentence scoring using cosine similarity and PageRank power iteration, preserving original sentence order.

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train & evaluate the classifier
python main.py --train

# 4. Run classification & summarization on an article
python main.py --text "Your news article text goes here..." --sentences 2

# 5. Run unit tests
pytest
```