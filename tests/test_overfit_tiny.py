"""Training sanity checks on a 10-point dataset (plan section 3.5)."""


def test_loss_decreases_under_full_batch_gd():
    # TODO(M1): 10 points, small step, loss after each step <= loss before.
    raise NotImplementedError("M1: loss-decrease test")


def test_width_64_memorizes_10_points():
    # TODO(M1): width-64 network drives training loss on 10 points to near zero.
    raise NotImplementedError("M1: tiny-overfit test")


def test_zero_hidden_layer_matches_ridge():
    # TODO(M1 + M2): the zero-hidden-layer code path reproduces baselines.ridge.
    raise NotImplementedError("M1/M2: ridge equivalence test")
