from pathlib import Path

import update_readme

ROOT = Path(__file__).resolve().parents[1]


def test_readme_tables_are_the_tables_of_the_results():
    text = (ROOT / "README.md").read_text()
    tables = update_readme.load_tables(ROOT / "results")
    refreshed, missing = update_readme.refresh(text, tables)
    assert missing == []
    assert refreshed == text


def test_refresh_replaces_the_table_under_a_known_title_and_reports_unknown_ones():
    readme = "\n".join(
        ["Text.", "", "**One**", "", "| a |", "|---|", "| 1 |", "", "**Two**", ""]
        + ["| b |", "|---|", "| 2 |", "", "End."]
    )
    tables = {"": {"One": "| a |\n|---|\n| 9 |"}}
    refreshed, missing = update_readme.refresh(readme, tables)
    assert "| 9 |" in refreshed and "| 1 |" not in refreshed
    assert missing == ["Two"] and "| 2 |" in refreshed
    assert refreshed.startswith("Text.\n\n**One**\n\n| a |")
    assert refreshed.endswith("End.")


def test_parse_tables_pairs_each_title_with_the_table_below_it():
    text = "First\n\n| a |\n|---|\n| 1 |\n\nSecond title\n\n| b |\n|---|\n| 2 |\n"
    assert update_readme.parse_tables(text) == {
        "First": "| a |\n|---|\n| 1 |",
        "Second title": "| b |\n|---|\n| 2 |",
    }
