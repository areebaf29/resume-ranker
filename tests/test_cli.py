"""Bad arguments should fail with a message, not a traceback."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resume_ranker.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESUMES = os.path.join(ROOT, "examples", "resumes")
JOB = os.path.join(ROOT, "examples", "job_description.txt")


def test_a_normal_run_succeeds(capsys):
    assert main(["--resumes", RESUMES, "--job", JOB, "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert "resume" in out and "matched:" in out


def test_top_zero_is_rejected(capsys):
    # This used to end in a numpy ValueError traceback from the ranker.
    assert main(["--resumes", RESUMES, "--job", JOB, "--top", "0"]) == 2
    assert "--top must be a positive integer" in capsys.readouterr().err


def test_a_negative_top_is_rejected(capsys):
    assert main(["--resumes", RESUMES, "--job", JOB, "--top", "-4"]) == 2
    assert "--top must be a positive integer" in capsys.readouterr().err


def test_an_unwritable_csv_path_reports_the_path_instead_of_raising(capsys):
    # Used to raise FileNotFoundError from inside the csv block.
    assert main(["--resumes", RESUMES, "--job", JOB, "--top", "1",
                 "--csv", "/nonexistent/dir/out.csv"]) == 2
    assert "cannot write /nonexistent/dir/out.csv" in capsys.readouterr().err


def test_a_csv_in_a_real_folder_is_written(tmp_path):
    target = tmp_path / "ranking.csv"
    assert main(["--resumes", RESUMES, "--job", JOB, "--top", "2", "--csv", str(target)]) == 0
    lines = target.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("rank,resume,score")
    assert len(lines) == 3


def test_an_empty_resume_folder_exits_one(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--resumes", str(empty), "--job", JOB]) == 1
    assert "No readable resumes" in capsys.readouterr().err


def test_an_empty_job_description_is_rejected(tmp_path, capsys):
    # Ranking against an empty file gives every resume a zero score, which looks
    # like a result but is not one.
    blank = tmp_path / "jd.txt"
    blank.write_text("   \n\n", encoding="utf-8")
    assert main(["--resumes", RESUMES, "--job", str(blank)]) == 2
    assert "is empty" in capsys.readouterr().err
