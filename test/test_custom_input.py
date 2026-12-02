from src.custom_input import parse_custom_news


def test_one_news_per_non_empty_line():
    rows, truncated = parse_custom_news("  primera noticia \n\n segunda noticia\r\n   \ntercera")
    assert [row["id"] for row in rows] == ["U1", "U2", "U3"]
    assert [row["text"] for row in rows] == ["primera noticia", "segunda noticia", "tercera"]
    assert not truncated


def test_columns_match_dataset_and_long_title_is_shortened():
    rows, _ = parse_custom_news("palabra " * 20)
    assert set(rows[0]) == {"id", "title", "text", "group_id", "version"}
    assert len(rows[0]["title"]) <= 41 and rows[0]["title"].endswith("…")


def test_empty_and_truncation():
    assert parse_custom_news(" \n \n") == ([], False)
    rows, truncated = parse_custom_news("\n".join(f"noticia {i}" for i in range(10)), max_items=4)
    assert len(rows) == 4 and truncated
