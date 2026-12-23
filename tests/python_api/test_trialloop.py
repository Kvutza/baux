from __future__ import annotations

from dataclasses import replace

import baux
import numpy as np
from baux._trials import Loop, Space
from baux.bo import AskId
from baux.config.presets import turbo_zero
from baux.region import RegionalSearchPolicy
from baux.state import OptimizerState


def testtrialretry():
    config = replace(
        turbo_zero(num_init=1),
        trust_region=RegionalSearchPolicy(count=2),
    )
    loop = Loop(Space({"x": (0.0, 1.0)}), config, 37)
    initial = {"seed": ({"x": 0.5}, 1.0, None)}
    loop.update(initial)
    warmup = loop.suggest([])
    history = {**initial, "warmup": (warmup, 0.0, None)}
    loop.update(history)
    first = loop.suggest([])
    first_ids = loop.optimizer.pending_ids
    assert first_ids is not None
    second = loop.suggest([first])
    second_ids = loop.optimizer.pending_ids
    assert second_ids is not None and len(second_ids) == 2
    assert set(second_ids) >= set(first_ids)
    second_id = next(identity for identity in second_ids if identity not in first_ids)

    # Completing one ticket frees its slot while preserving the other ID.
    history = {**history, "first": (first, 2.0, None)}
    loop.update(history)
    assert loop.optimizer.pending_ids == (second_id,)
    third = loop.suggest([second])
    third_ids = loop.optimizer.pending_ids
    assert third_ids is not None and len(third_ids) == 2
    assert second_id in third_ids
    third_id = next(identity for identity in third_ids if identity != second_id)

    history = {**history, "second": (second, 3.0, None)}
    loop.update(history)
    assert loop.optimizer.pending_ids == (third_id,)
    loop.update({**history, "third": (third, 4.0, None)})
    assert loop.optimizer.pending_ids is None
    assert set(loop._seen) == {"seed", "warmup", "first", "second", "third"}


def testoneregionimport():
    config = replace(
        turbo_zero(num_init=1),
        trust_region=RegionalSearchPolicy(count=1),
    )
    loop = Loop(Space({"x": (0.0, 1.0)}), config, 41)
    initial = {"seed": ({"x": 0.5}, 1.0, None)}
    loop.update(initial)
    proposal = loop.suggest([])
    assert loop.optimizer.pending_ids is not None
    loop.update({**initial, "trial": (proposal, 2.0, None)})
    assert loop.optimizer.pending_ids is None
    assert set(loop._seen) == {"seed", "trial"}


def test_completerestart():
    config = replace(
        turbo_zero(num_init=1),
        trust_region=RegionalSearchPolicy(count=2),
    )
    state = baux.init(
        domain=np.array([[0.0, 1.0], [0.0, 1.0]]),
        config=config,
        seed=77,
    )
    state, batch = baux.ask(state, 2)
    assert len(batch.ids) == 2
    id1, id2 = batch.ids
    assert isinstance(id1, AskId) and isinstance(id2, AskId)

    s1 = baux.complete(state, [id1], np.array([[1.5]]))
    assert s1.pending_ids == (id2.value,)
    assert state.pending_ids == (id1.value, id2.value)

    s2 = baux.cancel(s1, [id2])
    assert s2.pending_ids is None

    s_ask, _ = baux.ask(s2, 1)
    s_rst, abandoned = baux.restart_region(s_ask, 0, np.array([0.5, 0.5]))
    assert isinstance(abandoned, tuple)
    assert isinstance(s_rst, OptimizerState)
