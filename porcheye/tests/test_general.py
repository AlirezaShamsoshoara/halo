from porcheye.eval.general import first_letter


def test_first_letter_reads_the_option_from_a_short_reply():
    assert first_letter("B") == "B"
    assert first_letter("The answer is (c).") == "C"
    assert first_letter("none of these") is None
