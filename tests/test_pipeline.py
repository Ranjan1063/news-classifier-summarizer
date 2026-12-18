from src.pipeline import NewsNLPSystem


def test_end_to_end_classification_and_summarization(tmp_path):
    model_file = tmp_path / "test_model.joblib"
    csv_file = tmp_path / "test_news.csv"

    system = NewsNLPSystem(model_path=str(model_file))
    system.train_model(csv_path=str(csv_file))

    article = (
        "Python engineers released a new open-source machine learning compiler that speeds up "
        "transformer inference on CPUs. Benchmarks show a forty percent reduction in memory usage. "
        "Cloud teams plan to adopt the runtime across production clusters next quarter."
    )
    result = system.analyze_article(article, summary_sentences=2)

    assert result["category"] == "Tech"
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["summary"]) > 0
