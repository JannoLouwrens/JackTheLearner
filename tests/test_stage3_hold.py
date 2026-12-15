"""S37 (ruling 213): the stage-3 hold is honoured by `ready()`, so `run next` cannot offer it.

Planted: a ledger where every spec is NOT_RUN and unblocked. With the hold, none
of the held ids is ready; with the hold emptied (the mutant), all of them are —
so the test fails if `ready()` stops reading STAGE3_HOLD. Every held id must be
a registered spec (a typo would hold nothing, silently).
"""
from experiments.protocol import Status
from experiments.registry import BY_ID, COLAB_HOLD, STAGE3_HOLD, ready


class _AllOpen:
    def status(self, sid):
        return Status.NOT_RUN

    def blocked_by(self, spec):
        return []


def test_hold_ids_registered():
    for hold in (STAGE3_HOLD, COLAB_HOLD):   # COLAB_HOLD: ruling 222, S39
        assert hold and hold <= set(BY_ID), hold - set(BY_ID)


def test_ready_skips_hold_and_mutant_does_not():
    held = {s.id for s in ready(_AllOpen())} & (STAGE3_HOLD | COLAB_HOLD)
    assert not held, held
    mutant = {s.id for s in ready(_AllOpen(), hold=frozenset())}
    assert STAGE3_HOLD | COLAB_HOLD <= mutant  # the control: without the hold they ARE ready


if __name__ == "__main__":
    test_hold_ids_registered()
    test_ready_skips_hold_and_mutant_does_not()
    print("ALL PASS")
