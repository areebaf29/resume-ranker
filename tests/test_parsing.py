import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resume_ranker.parsing import SUPPORTED, load_folder, read_text, redact_pii


def test_read_text_reads_txt_and_md(tmp_path):
    p = tmp_path / "cv.txt"
    p.write_text("Data analyst, 3 years.", encoding="utf-8")
    assert read_text(p) == "Data analyst, 3 years."

    p = tmp_path / "cv.md"
    p.write_text("# CV\nAnalyst", encoding="utf-8")
    assert read_text(p) == "# CV\nAnalyst"


def test_read_text_accepts_a_string_path_and_an_uppercase_suffix(tmp_path):
    p = tmp_path / "CV.TXT"
    p.write_text("Analyst", encoding="utf-8")
    assert read_text(str(p)) == "Analyst"


def test_read_text_rejects_an_unsupported_type(tmp_path):
    p = tmp_path / "cv.rtf"
    p.write_text("whatever", encoding="utf-8")
    with pytest.raises(ValueError):
        read_text(p)


def test_supported_types_are_the_documented_set():
    assert SUPPORTED == {".txt", ".md", ".pdf", ".docx"}


def test_load_folder_returns_names_and_texts_in_a_stable_order(tmp_path):
    (tmp_path / "b.txt").write_text("second", encoding="utf-8")
    (tmp_path / "a.txt").write_text("first", encoding="utf-8")
    names, texts = load_folder(tmp_path)
    assert names == ["a.txt", "b.txt"]
    assert texts == ["first", "second"]


def test_load_folder_walks_subfolders_and_keeps_relative_names(tmp_path):
    sub = tmp_path / "batch2"
    sub.mkdir()
    (sub / "cv.md").write_text("nested", encoding="utf-8")
    names, texts = load_folder(tmp_path)
    assert names == [os.path.join("batch2", "cv.md")]
    assert texts == ["nested"]


def test_load_folder_skips_empty_files_with_a_warning(tmp_path, capsys):
    (tmp_path / "empty.txt").write_text("   \n", encoding="utf-8")
    (tmp_path / "real.txt").write_text("content", encoding="utf-8")
    names, texts = load_folder(tmp_path)
    assert names == ["real.txt"] and texts == ["content"]
    assert "no extractable text" in capsys.readouterr().err


def test_load_folder_skips_unreadable_files_and_keeps_going(tmp_path, capsys):
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf at all")
    (tmp_path / "good.txt").write_text("content", encoding="utf-8")
    names, texts = load_folder(tmp_path)
    assert names == ["good.txt"] and texts == ["content"]
    assert "skipped broken.pdf" in capsys.readouterr().err


def test_load_folder_ignores_unsupported_files(tmp_path):
    (tmp_path / "photo.png").write_bytes(b"\x89PNG")
    (tmp_path / "cv.txt").write_text("content", encoding="utf-8")
    names, _ = load_folder(tmp_path)
    assert names == ["cv.txt"]


def test_redact_pii_removes_emails():
    out = redact_pii("Reach me at areeba.fatima+work@example.co.uk today.")
    assert "areeba.fatima" not in out
    assert "@" not in out


def test_redact_pii_removes_phone_numbers_in_several_formats():
    for number in ("+91 93020 98461", "(020) 7946-0123", "9302098461"):
        out = redact_pii(f"Call {number} please.")
        assert "93020" not in out.replace(" ", "")
        assert "7946" not in out


def test_redact_pii_removes_profile_urls():
    out = redact_pii("See https://github.com/areebaf29 and linkedin.com/in/areeba and www.example.com/cv")
    assert "github.com" not in out
    assert "linkedin.com" not in out
    assert "example.com" not in out


def test_redact_pii_keeps_the_rest_of_the_text():
    out = redact_pii("Data analyst with 4 years in retail analytics. mail: a@b.com")
    assert "Data analyst with 4 years in retail analytics." in out
    assert "a@b.com" not in out


def test_redact_pii_leaves_text_without_pii_untouched():
    text = "Skills: Python, SQL, Spark. Two projects shipped."
    assert redact_pii(text) == text


def test_redact_pii_keeps_employment_date_ranges():
    """A date range is content: blanking it deleted years of experience."""
    for text in ("Software Engineer, 2019 - 2021 at Acme", "Analyst, 12/2020 - 03/2022"):
        assert redact_pii(text) == text


def test_read_text_recovers_a_windows_encoded_file(tmp_path):
    """A cp1252 file used to lose every accented letter on the way in."""
    p = tmp_path / "cv.txt"
    p.write_bytes("Resume of Rene: caf\u00e9, na\u00efve, 3 years".encode("cp1252"))
    assert read_text(p) == "Resume of Rene: caf\u00e9, na\u00efve, 3 years"
