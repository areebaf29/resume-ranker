"""Reading a resume file off disk: the decodings and the formats.

The rest of the suite works on strings. These cases cover the step before
that, where a file's bytes may not be UTF-8 and a .docx keeps its text in
paragraphs and tables rather than in one stream.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from resume_ranker.parsing import read_text


def test_a_utf8_file_is_read_as_written(tmp_path: Path):
    path = tmp_path / "cv.md"
    path.write_text("Priya Raman\nFive years of Python.", encoding="utf-8")
    assert read_text(path) == "Priya Raman\nFive years of Python."


def test_a_cp1252_file_keeps_its_accents(tmp_path: Path):
    path = tmp_path / "cv.txt"
    path.write_bytes("Rémi Dubois\nData engineer.".encode("cp1252"))
    assert read_text(path) == "Rémi Dubois\nData engineer."


def test_bytes_in_neither_encoding_are_replaced_not_raised(tmp_path: Path):
    # 0x81 and 0x8D are undefined in cp1252, so both decodings fail.
    path = tmp_path / "cv.txt"
    path.write_bytes(b"Name: \x81\x8d\nPython")
    text = read_text(path)
    assert "Python" in text
    assert "\ufffd" in text


def test_a_docx_keeps_paragraphs_and_table_cells(tmp_path: Path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Hana Suzuki")
    document.add_paragraph("Backend engineer")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Python"
    table.cell(0, 1).text = "Postgres"
    path = tmp_path / "cv.docx"
    document.save(str(path))

    text = read_text(path)
    for expected in ("Hana Suzuki", "Backend engineer", "Python", "Postgres"):
        assert expected in text


def test_an_unknown_extension_is_refused_by_name(tmp_path: Path):
    path = tmp_path / "cv.rtf"
    path.write_bytes(b"{\\rtf1}")
    with pytest.raises(ValueError, match="cv.rtf"):
        read_text(path)
