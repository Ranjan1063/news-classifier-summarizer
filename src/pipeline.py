from pathlib import Path
import pandas as pd
from src.classifier import NewsClassifier
from src.preprocess import TextPreprocessor
from src.summarizer import ExtractiveSummarizer

SAMPLE_DATA = [
    ("Tech", "Cloud providers are rolling out custom AI inference chips to lower data center latency. Engineers report significant throughput gains when running distributed transformer workloads across Kubernetes clusters."),
    ("Tech", "Open-source Python libraries continue to dominate machine learning workflows. Developers favor modular pipelines that separate text preprocessing from model serving."),
    ("Tech", "Cybersecurity researchers discovered a zero-day vulnerability in enterprise VPN appliances. Patches were issued immediately to prevent remote code execution."),
    ("Tech", "Semiconductor manufacturers announced next-generation 2nm fabrication milestones. Higher transistor density promises better battery life for mobile laptops."),
    ("Tech", "Database vendors are integrating native vector search directly into relational engines. This simplifies retrieval-augmented generation architectures for backend teams."),
    ("Business", "Central bank officials signaled a cautious approach to interest rate cuts amid sticky inflation. Equity markets reacted modestly as bond yields stabilized."),
    ("Business", "Cross-border payment startups raised record venture funding this quarter. Automated compliance and instant settlement remain top priorities for global merchants."),
    ("Business", "Retail giants reported strong e-commerce growth despite supply chain headwinds. Inventory optimization software helped protect operating margins."),
    ("Business", "Global energy firms are reallocating capital toward grid storage and renewable infrastructure. Analysts expect steady dividend yields over the next fiscal year."),
    ("Business", "Mergers and acquisitions in the enterprise SaaS sector rebounded sharply. Strategic buyers are targeting profitable workflow automation platforms."),
    ("Sports", "The national cricket team clinched the test series after a dominant final-day bowling spell. Spinners exploited the wearing pitch to take seven wickets in the afternoon session."),
    ("Sports", "Top European football clubs are preparing for the Champions League knockout stage. Managers emphasized squad rotation to prevent late-season muscle injuries."),
    ("Sports", "Olympic sprinters shattered two meet records during the weekend athletics grand prix. Coaches credited updated biomechanics training for faster block starts."),
    ("Sports", "Grand Slam tennis organizers introduced automated electronic line calling across all courts. Players praised the accuracy and reduction in match delays."),
    ("Sports", "Formula One teams unveiled aerodynamic upgrades ahead of the European leg. Wind tunnel correlation will be tested during Friday practice sessions."),
    ("Health", "Clinical trials show that combining strength training with aerobic exercise improves metabolic health. Researchers tracked biomarkers across five hundred participants over twelve months."),
    ("Health", "Public health agencies expanded vaccination drives ahead of the seasonal flu peak. Early data indicates strong protection against circulating strains."),
    ("Health", "Sleep researchers found that consistent wake times matter more than total duration for cognitive recovery. Irregular schedules disrupt circadian hormone regulation."),
    ("Health", "Hospitals are adopting AI-assisted radiology triage tools to flag critical scans faster. Radiologists retain final diagnostic oversight on every case."),
    ("Health", "Nutritional studies highlight the role of dietary fiber in supporting gut microbiome diversity. Whole grains and legumes showed the strongest clinical correlation."),
]


class NewsNLPSystem:
    def __init__(self, model_path: str = "models/news_classifier.joblib") -> None:
        self.model_path = Path(model_path)
        self.preprocessor = TextPreprocessor()
        self.classifier = NewsClassifier()
        self.summarizer = ExtractiveSummarizer()

    def ensure_dataset(self, csv_path: str = "data/sample_news.csv") -> pd.DataFrame:
        path = Path(csv_path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(SAMPLE_DATA, columns=["category", "text"])
            df.to_csv(path, index=False)
        return pd.read_csv(path)

    def train_model(self, csv_path: str = "data/sample_news.csv") -> str:
        df = self.ensure_dataset(csv_path)
        cleaned = [self.preprocessor.clean_for_classification(t) for t in df["text"]]
        report = self.classifier.train(cleaned, df["category"].tolist())
        self.classifier.save(self.model_path)
        return report

    def analyze_article(self, article: str, summary_sentences: int = 2) -> dict:
        if not self.model_path.exists():
            self.train_model()
        else:
            self.classifier.load(self.model_path)

        cleaned = self.preprocessor.clean_for_classification(article)
        prediction = self.classifier.predict(cleaned)
        sentences = self.preprocessor.split_sentences(article)
        summary = self.summarizer.summarize(sentences, top_n=summary_sentences)

        return {
            "category": prediction["category"],
            "confidence": prediction["confidence"],
            "summary": summary,
        }