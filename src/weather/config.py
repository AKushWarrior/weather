"""Settings, each with the reason for its value."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    """How to train and check a model.

    The defaults are the ones the published report was made with. Quantities that a fit can choose (how far a station's
    influence reaches, how much to trust a short record, how many trees to grow) are not here.
    """

    #: Hours in a window. The training cases are built for one width, so another needs ``cases.build`` run again.
    window: int = 3
    #: A folder holding the training store, or None for the published one.
    store: str | None = None
    #: Cases used to fit the trees. Neighboring stations share their weather, so more rows of the same days add little.
    most_cases: int = 6_000_000
    #: Cases used to fit the parents, which have about a hundred coefficients.
    parent_cases: int = 1_500_000
    #: Days left empty between training and scoring, so that no forecast spans the split.
    gap_days: int = 16
    #: The share of station clusters left out to test on stations the model never saw.
    unseen: float = 0.2
    #: Score the model on later seasons and unseen stations before the final fit. Off, the report is empty.
    validate: bool = True
    seed: int = 20

    #: The trees are shallow and their leaves large for the same reason: the cases are far fewer than the rows.
    leaves: int = 48
    leaf_cases: int = 4000
    learning_rate: float = 0.06
    most_trees: int = 900
    threads: int = 0
