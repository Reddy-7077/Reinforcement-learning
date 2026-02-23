import numpy as np

def compute_ensemble_action(actions, sharpes):
    sharpes = np.array(sharpes)

    # use only positive sharpes
    sharpes = np.maximum(sharpes, 0)

    if sharpes.sum() == 0:
        weights = np.ones_like(sharpes) / len(sharpes)
    else:
        weights = sharpes / sharpes.sum()

    # weighted vote
    vote = np.sum(weights * actions)
    return 1 if vote >= 0.5 else 0
