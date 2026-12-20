from cscall.eval_runner import run_eval, render_markdown
from cscall.manifest import load_manifest


def fake_transcriber(audio_path: str) -> str:
    # Deterministic fake keyed by file name; pretends to mis-hear u3.
    return {
        "tests/fixtures/audio/a.wav": "order kahan hai",
        "tests/fixtures/audio/b.wav": "your refund is processed",
        "tests/fixtures/audio/c.wav": "thoda wait karo",  # dropped "please"
    }[audio_path]


def test_run_eval_overall_metrics():
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    report = run_eval(utts, fake_transcriber)
    assert report["overall"]["n"] == 3
    # 1 deleted word out of 11 total reference words
    assert report["overall"]["wer"] > 0.0


def test_run_eval_groups_by_accent():
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    report = run_eval(utts, fake_transcriber, group_by="accent")
    assert set(report["groups"].keys()) == {"north", "south"}
    assert report["groups"]["north"]["wer"] == 0.0  # north utts transcribed perfectly


def test_invalid_group_by_raises():
    import pytest
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    with pytest.raises(ValueError, match="group_by"):
        run_eval(utts, fake_transcriber, group_by="speakr")


def test_render_markdown_contains_table():
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    report = run_eval(utts, fake_transcriber, group_by="accent")
    md = render_markdown(report)
    assert "| WER |" in md
    assert "north" in md


def test_run_eval_writes_per_clip_hypotheses(tmp_path):
    import json
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    out = tmp_path / "hyps.jsonl"
    run_eval(utts, fake_transcriber, hyps_out=str(out))
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [u.id for u in utts]
    assert rows[2]["hyp"] == "thoda wait karo"
    assert rows[2]["ref"] == utts[2].text
    assert {"speaker", "cs_bucket", "audio_path"} <= rows[0].keys()


def test_run_eval_reports_progress_and_streams_rows(tmp_path, capsys):
    import json
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    out = tmp_path / "hyps.jsonl"
    seen = []

    def spying(path):
        # rows for earlier clips must already be on disk when the next clip decodes
        if out.exists():
            seen.append(len(out.read_text(encoding="utf-8").splitlines()))
        return fake_transcriber(path)

    run_eval(utts, spying, hyps_out=str(out), progress_every=1)
    assert seen == [0, 1, 2]
    assert "3/3" in capsys.readouterr().err


def test_run_eval_resumes_from_partial_hyps_file(tmp_path):
    import json
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    out = tmp_path / "hyps.jsonl"
    # a previous run finished the first clip, then died
    first = {"id": utts[0].id, "audio_path": utts[0].audio_path, "speaker": utts[0].speaker,
             "cs_bucket": utts[0].cs_bucket, "ref": utts[0].text, "hyp": "order kahan hai"}
    out.write_text(json.dumps(first) + "\n", encoding="utf-8")
    calls = []

    def counting(path):
        calls.append(path)
        return fake_transcriber(path)

    report = run_eval(utts, counting, hyps_out=str(out), resume=True)
    assert calls == [u.audio_path for u in utts[1:]]          # first clip not re-decoded
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [u.id for u in utts]
    assert report["overall"]["n"] == 3


def test_run_eval_without_resume_overwrites(tmp_path):
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    out = tmp_path / "hyps.jsonl"
    out.write_text('{"id": "stale", "hyp": "x"}\n', encoding="utf-8")
    run_eval(utts, fake_transcriber, hyps_out=str(out))
    assert "stale" not in out.read_text(encoding="utf-8")


def test_transcriber_may_return_extra_per_clip_fields(tmp_path):
    import json
    utts = load_manifest("tests/fixtures/mini_manifest.jsonl")
    out = tmp_path / "hyps.jsonl"
    run_eval(utts, lambda p: (fake_transcriber(p), {"final_latency_ms": 42}), hyps_out=str(out))
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert all(r["final_latency_ms"] == 42 for r in rows)
    # resumed rows keep their extra fields
    calls = []
    run_eval(utts, lambda p: calls.append(p) or ("x", {}), hyps_out=str(out), resume=True)
    assert calls == []
    assert all(json.loads(l)["final_latency_ms"] == 42 for l in out.read_text(encoding="utf-8").splitlines())
