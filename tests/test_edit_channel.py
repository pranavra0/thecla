from benchmarks.research.edit_channel.experiment import proposals


def test_sentence_initial_contractions_preserve_casing_and_can_be_reversed():
    assert [(p.old, p.alt) for p in proposals("Your invited. It's noon.")] == [
        ("Your", "You're"),
        ("It's", "Its"),
    ]
