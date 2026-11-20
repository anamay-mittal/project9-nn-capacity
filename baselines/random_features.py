"""Random-features baseline. Owner: M2.

The same network with W1 and b1 frozen at initialization; only W2 and b2 are
trained. A gap to the full network shows that learning the hidden layer matters.
Must reuse nn.model for the forward pass and gradients.
"""


def train(config):
    from experiments.run import run
    return run(dict(config, random_features=True))
