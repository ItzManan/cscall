import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from add_mucs import clean  # noqa: E402
from make_children_train import drop_overlapping  # noqa: E402
from strict_eval_ids import strict_ids  # noqa: E402


def rows(*texts):
    return [{"id": str(i), "text": t} for i, t in enumerate(texts)]


def test_strict_ids_drops_eval_clips_sharing_a_5gram_or_contained_whole():
    train = rows("one two three four five six", "a small red dish here")
    ev = rows("zero one two three four five", "one two three four nine ten", "red dish", "blue dish")
    assert strict_ids(ev, train) == ["1", "3"]


def test_drop_overlapping_works_across_scripts_and_on_short_clips():
    held = rows("वो बाजार से फल लेने गया था")
    new = rows("कल वो बाजार से फल लेने आया", "बाजार से", "मुझे market जाना है")
    assert [r["text"] for r in drop_overlapping(new, held)] == ["मुझे market जाना है"]


def test_clean_keeps_only_mixed_script_text_without_markup_or_digits():
    assert clean("इस स्थिति में;  echo password दिखायेगा") == "इस स्थिति में echo password दिखायेगा"
    assert clean("\\n नयी line के लिए है") is None
    assert clean("यहाँ 5 files हैं और भी") is None
    assert clean("यह पूरी तरह हिंदी है") is None
