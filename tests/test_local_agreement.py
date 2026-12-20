from cscall.streaming.local_agreement import LocalAgreement


def test_commits_whole_words_agreed_by_two_hypotheses_holding_back_the_last():
    la = LocalAgreement()

    first = la.update("Hello wor")
    second = la.update("hello wor!")

    assert (first.committed, first.unstable) == ("", "Hello wor")
    # both agree on "hello wor", but the newest last word may be cut off mid-word
    assert (second.committed, second.unstable) == ("hello", "wor!")


def test_never_commits_a_half_word():
    la = LocalAgreement()
    for hyp in ["hello wor", "hello wor"]:
        la.update(hyp)

    third = la.update("hello world how")
    fourth = la.update("hello world how are")

    assert third.committed == ""
    assert third.unstable == "world how"
    assert fourth.committed == "world how"
    assert fourth.unstable == "are"


def test_emits_original_surface_text_not_normalized_text():
    la = LocalAgreement()
    la.update("मेरा ऑर्डर कहाँ है")
    second = la.update("मेरा ऑर्डर कहाँ है?")

    assert second.committed == "मेरा ऑर्डर कहाँ"     # Devanagari kept, not ITRANS
    assert second.unstable == "है?"


def test_punctuation_and_case_differences_still_agree():
    la = LocalAgreement()
    la.update("Hello,   world again")
    second = la.update("hello world! again")

    assert second.committed == "hello world!"
    assert second.unstable == "again"


def test_committed_words_are_not_retracted_when_a_later_hypothesis_changes_them():
    la = LocalAgreement()
    la.update("order kahan hai")
    la.update("order kahan hai")         # commits "order kahan"
    third = la.update("order kaha hai bhai")   # rewrites committed "kahan"
    fourth = la.update("order kahan hai bhai")

    # agreement continues after the committed words, so the rewrite doesn't block it
    assert (third.committed, third.unstable) == ("hai", "bhai")
    assert (fourth.committed, fourth.unstable) == ("", "bhai")


def test_final_flush_emits_remaining_uncommitted_text():
    la = LocalAgreement()
    la.update("keep this")

    assert la.final_flush() == "keep this"
    assert la.final_flush() == ""


def test_empty_hypotheses_do_not_crash_or_commit():
    la = LocalAgreement()

    assert (la.update("").committed, la.update(" ").unstable) == ("", "")
    third = la.update("hello")
    fourth = la.update("")

    assert (third.committed, third.unstable) == ("", "hello")
    assert (fourth.committed, fourth.unstable) == ("", "hello")


def test_agreement_one_commits_everything_immediately():
    la = LocalAgreement(agreement=1)
    update = la.update("short answer")
    assert (update.committed, update.unstable) == ("short answer", "")
