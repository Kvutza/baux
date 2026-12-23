from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

_ext_dir = str(Path(__file__).resolve().parent / "parity" / "_ext")
if _ext_dir not in sys.path:
    sys.path.insert(0, _ext_dir)

_baux_home = Path(tempfile.gettempdir()) / "baux_test_home"
_baux_home.mkdir(parents=True, exist_ok=True)
os.environ["HOME"] = str(_baux_home)

import baux
from baux.surrogate import NeighborIndex

pytestmark = pytest.mark.slow


def test_005():
    from ops.stress import EnnAddStressConfig, checkpoint_ns, enn_stress

    num_obs = 30
    rows = list(
        enn_stress(
            index_driver=NeighborIndex.FLAT,
            num_obs=num_obs,
            config=EnnAddStressConfig(num_dim=4, seed=0, query_n=10, query_seed=1),
        )
    )
    assert [n for n, _, _ in rows] == list(checkpoint_ns(num_obs))
    for n, query_s, segment_s in rows:
        assert n >= 1 and query_s >= 0.0 and segment_s >= 0.0


def test_006(monkeypatch):
    from ops.stress import EnnAddStressConfig, checkpoint_ns, enn_stress

    sync_calls: list[int] = []
    real_sync = baux.ensure_sync

    def _countsync2(model):
        sync_calls.append(1)
        return real_sync(model)

    monkeypatch.setattr(baux, "ensure_sync", _countsync2)
    num_obs = 30
    list(
        enn_stress(
            index_driver=NeighborIndex.FLAT,
            num_obs=num_obs,
            config=EnnAddStressConfig(num_dim=4, seed=0, query_n=5, query_seed=1),
        )
    )
    assert sync_calls == [1] * len(checkpoint_ns(num_obs))


@pytest.mark.parametrize("driver,subdir", [(NeighborIndex.BPANN_DISK, "bpann")])
def test_007(monkeypatch, tmp_path, driver, subdir):
    from ops.stress import EnnAddStressConfig, checkpoint_ns, enn_stress

    sync_calls: list[int] = []
    real_sync = baux.ensure_sync

    def _countsync2(model):
        sync_calls.append(1)
        return real_sync(model)

    monkeypatch.setattr(baux, "ensure_sync", _countsync2)
    num_obs = 30
    list(
        enn_stress(
            index_driver=driver,
            num_obs=num_obs,
            config=EnnAddStressConfig(
                num_dim=4,
                seed=0,
                query_n=5,
                query_seed=1,
                work_dir=str(tmp_path / subdir),
            ),
        )
    )
    assert sync_calls == [] and len(list(checkpoint_ns(num_obs))) > 0


def test_008(monkeypatch, tmp_path):
    from ops.stress import EnnAddStressConfig, enn_stress

    flush_calls: list[int] = []

    def _countflush2(self):
        flush_calls.append(1)

    monkeypatch.setattr(baux.ENNState, "schedule_flush", _countflush2, raising=False)
    num_obs = 30
    list(
        enn_stress(
            index_driver=NeighborIndex.BPANN_DISK,
            num_obs=num_obs,
            config=EnnAddStressConfig(
                num_dim=4, seed=0, query_n=5, query_seed=1, work_dir=str(tmp_path)
            ),
        )
    )
    assert flush_calls == [1] * num_obs


def test_009():
    from ops.stress import EnnAddStressConfig, checkpoint_ns, enn_stress

    num_obs = 30
    rows = list(
        enn_stress(
            index_driver=NeighborIndex.FLAT,
            num_obs=num_obs,
            config=EnnAddStressConfig(
                num_dim=4, seed=0, query_n=10, query_seed=1, batch_size=7
            ),
        )
    )
    assert [n for n, _, _ in rows] == list(checkpoint_ns(num_obs))


def test_010(monkeypatch, tmp_path):
    from ops.stress import EnnAddStressConfig, enn_stress

    flush_calls: list[int] = []

    def _countflush2(self):
        flush_calls.append(1)

    monkeypatch.setattr(baux.ENNState, "schedule_flush", _countflush2, raising=False)
    num_obs = 30
    list(
        enn_stress(
            index_driver=NeighborIndex.BPANN_DISK,
            num_obs=num_obs,
            config=EnnAddStressConfig(
                num_dim=4,
                seed=0,
                query_n=5,
                query_seed=1,
                work_dir=str(tmp_path),
                batch_size=7,
            ),
        )
    )
    assert flush_calls == [1] * 6


def test_012(monkeypatch):
    from ops.stress import EnnAddStressConfig, enn_stress
    from ops.stress import iter_batches as real_iter

    gen_delay_s = 0.05

    def _slowbatches(num_obs, *, num_dim, seed, batch_size, stop_points=None):
        for x_batch, y_batch in real_iter(
            num_obs,
            num_dim=num_dim,
            seed=seed,
            batch_size=batch_size,
            stop_points=stop_points,
        ):
            # ast-grep-ignore: no-py-testsleep (simulated generator latency)
            time.sleep(gen_delay_s)
            yield x_batch, y_batch

    monkeypatch.setattr("ops.stress.iter_batches", _slowbatches)
    rows = list(
        enn_stress(
            index_driver=NeighborIndex.FLAT,
            num_obs=3,
            config=EnnAddStressConfig(
                num_dim=2, seed=0, query_n=2, query_seed=1, batch_size=3
            ),
        )
    )
    assert len(rows) == 2
    for _n, _query_s, segment_s in rows:
        assert segment_s < gen_delay_s


def test_013(monkeypatch):
    from ops.stress import EnnAddStressConfig, enn_stress

    tell_calls: list[int] = []
    ask_calls: list[int] = []
    fit_calls: list[int] = []

    def _counttell2(*args, **kwargs):
        tell_calls.append(1)
        return baux.tell(*args, **kwargs)

    def _countask2(*args, **kwargs):
        ask_calls.append(1)
        return baux.ask(*args, **kwargs)

    def _countfit2(*args, **kwargs):
        fit_calls.append(1)
        return baux.fit(*args, **kwargs)

    monkeypatch.setattr(baux, "tell", _counttell2)
    monkeypatch.setattr(baux, "ask", _countask2)
    monkeypatch.setattr(baux, "fit", _countfit2)
    list(
        enn_stress(
            index_driver=NeighborIndex.FLAT,
            num_obs=30,
            config=EnnAddStressConfig(num_dim=4, seed=0, query_n=5, query_seed=1),
        )
    )
    assert tell_calls == [] and ask_calls == [] and fit_calls == []


def test_015(monkeypatch):
    from ops.stress import EnnAddStressConfig, enn_stress

    query_delay_s = 0.05

    def _slowquery(model, x_query):
        # ast-grep-ignore: no-py-testsleep (simulated query latency)
        time.sleep(query_delay_s)
        return query_delay_s

    monkeypatch.setattr("ops.stress._times", _slowquery)
    rows = list(
        enn_stress(
            index_driver=NeighborIndex.FLAT,
            num_obs=3,
            config=EnnAddStressConfig(num_dim=2, seed=0, query_n=2, query_seed=1),
        )
    )
    assert len(rows) == 2
    for _n, query_s, segment_s in rows:
        assert query_s >= query_delay_s - 1e-6 and segment_s < query_delay_s
