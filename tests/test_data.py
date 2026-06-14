from ml.data import CATEGORIES, generate_synthetic_tickets
from ml.preprocess import clean_text, prepare_features


def test_generate_synthetic_tickets_has_expected_shape() -> None:
    df = generate_synthetic_tickets(rows_per_class=3, seed=7)

    assert len(df) == len(CATEGORIES) * 3
    assert set(df.columns) == {"text", "category"}
    assert set(df["category"]) == set(CATEGORIES)
    assert df["text"].str.len().min() > 20


def test_generate_synthetic_tickets_rejects_invalid_row_count() -> None:
    try:
        generate_synthetic_tickets(rows_per_class=0)
    except ValueError as exc:
        assert "rows_per_class" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_prepare_features_cleans_text() -> None:
    df = generate_synthetic_tickets(rows_per_class=1, seed=1)
    df.loc[0, "text"] = "  RESET     Password  "

    texts, labels = prepare_features(df)

    assert texts[0] == "reset password"
    assert len(texts) == len(labels)


def test_clean_text_collapses_whitespace() -> None:
    assert clean_text("  API     Timeout\nError ") == "api timeout error"

