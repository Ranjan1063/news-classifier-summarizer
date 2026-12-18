from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


class NewsClassifier:
    def __init__(self) -> None:
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])

    def train(self, texts: list[str], labels: list[str]) -> str:
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        self.pipeline.fit(X_train, y_train)
        preds = self.pipeline.predict(X_test)
        return classification_report(y_test, preds, zero_division=0)

    def predict(self, cleaned_text: str) -> dict[str, float | str]:
        label = self.pipeline.predict([cleaned_text])[0]
        probs = self.pipeline.predict_proba([cleaned_text])[0]
        confidence = round(float(max(probs)), 4)
        return {"category": str(label), "confidence": confidence}

    def save(self, model_path: str | Path) -> None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, model_path)

    def load(self, model_path: str | Path) -> None:
        self.pipeline = joblib.load(model_path)