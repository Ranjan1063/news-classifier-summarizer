import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize


def ensure_nltk_resources() -> None:
    """Download required NLTK datasets silently if missing."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


class TextPreprocessor:
    def __init__(self) -> None:
        ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_for_classification(self, text: str) -> str:
        """Lowercase, strip HTML/punctuation, remove stopwords, and lemmatize."""
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
        tokens = word_tokenize(text)
        cleaned = [
            self.lemmatizer.lemmatize(tok)
            for tok in tokens
            if tok not in self.stop_words and len(tok) > 2
        ]
        return " ".join(cleaned)

    def split_sentences(self, text: str) -> list[str]:
        """Split raw article into clean sentences for extractive summarization."""
        text = re.sub(r"\s+", " ", text).strip()
        return [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 15]