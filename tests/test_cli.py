import os

from driftscope import demo


def test_demo_cli_writes_a_fail_report_for_a_bug(tmp_path, capsys):
    out = tmp_path / "r.html"
    demo.main(["--bug", "mask", "--cal-variants", "6", "--out", str(out)])
    text = capsys.readouterr().out
    assert os.path.exists(out) and "FAIL" in text and "mask in layer 2" in text and "confirmed" in text
    assert "Confirmed by experiment" in out.read_text(encoding="utf-8")
