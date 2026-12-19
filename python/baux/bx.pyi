"""Type stubs for the `baux.bx` PyO3 extension module."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

__file__: str

class _CapabilityRow(TypedDict):
    name: Literal["cpu", "cuda", "metal", "webgpu"]
    compiled: bool
    available: bool | None
    reason: str | None
    operations: dict[str, str]
    host_operations: list[str]

class Key:
    def __init__(self, source: Key | bytes | int | None = ...) -> None: ...
    @staticmethod
    def entropy() -> Key: ...
    @staticmethod
    def from_bytes(data: bytes) -> Key: ...
    @staticmethod
    def from_pair(hi: int, lo: int) -> Key: ...
    @property
    def hi(self) -> int: ...
    @property
    def lo(self) -> int: ...
    def seed(self) -> int: ...
    def split(self) -> tuple[Key, Key]: ...
    def split_n(self, n: int) -> list[Key]: ...
    def fold(self, tag: int) -> Key: ...

class Device:
    def __init__(self, name: str) -> None: ...
    @staticmethod
    def cpu() -> Device: ...
    @staticmethod
    def metal() -> Device: ...
    @staticmethod
    def cuda() -> Device: ...
    @staticmethod
    def webgpu() -> Device: ...
    @staticmethod
    def auto() -> Device: ...
    @property
    def kind(self) -> str: ...
    @property
    def is_cpu(self) -> bool: ...
    @property
    def is_metal(self) -> bool: ...
    @property
    def is_cuda(self) -> bool: ...
    @property
    def is_webgpu(self) -> bool: ...

class Tensor:
    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(
        self,
        *,
        stream: int | None = ...,
        max_version: tuple[int, int] | None = ...,
        dl_device: tuple[int, int] | None = ...,
        copy: bool | None = ...,
    ) -> object: ...

class Posterior:
    @property
    def mean(self) -> Tensor: ...
    @property
    def se(self) -> Tensor: ...
    def draw(self, seeds: Sequence[int]) -> Tensor: ...

class ENNParams:
    k_neighbors: int
    epistemic_scale: float
    aleatoric_scale: float
    def __init__(
        self,
        k_neighbors: int,
        epistemic_scale: float,
        aleatoric_scale: float,
    ) -> None: ...

class ENN:
    def __init__(
        self,
        train_x: NDArray[np.float64],
        train_y: NDArray[np.float64],
        train_yvar: NDArray[np.float64] | None = ...,
        scale_x: bool = ...,
        index_driver: str = ...,
        work_dir: str | None = ...,
        enn_storage: str | None = ...,
        y_bounds: NDArray[np.float64] | None = ...,
        device: Device | str | None = ...,
        index: str | None = ...,
        *extra: object,
        **kwargs: object,
    ) -> None: ...
    @property
    def device(self) -> str: ...
    @property
    def y_bounds(self) -> NDArray[np.float64]: ...
    @property
    def num_outputs(self) -> int: ...
    @property
    def num_dim(self) -> int: ...
    @property
    def diagonal_metric(self) -> dict[str, object] | None: ...
    def __len__(self) -> int: ...
    def index_bytes(self) -> int: ...
    def x_obs(self) -> NDArray[np.float64]: ...
    def y_obs(self) -> NDArray[np.float64]: ...
    def yvar_obs(self) -> NDArray[np.float64] | None: ...
    def row_y(self, i: int) -> NDArray[np.float64]: ...
    def train_rows(
        self, indices: Sequence[int]
    ) -> tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None
    ]: ...
    def add(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        yvar: NDArray[np.float64] | None = ...,
    ) -> ENN: ...
    def append_cow(
        self,
        x: NDArray[np.float64] | None = ...,
        y: NDArray[np.float64] | None = ...,
        yvar: NDArray[np.float64] | None = ...,
        stiefel: NDArray[np.float64] | None = ...,
        affine: tuple[list[float], list[float], list[float]] | None = ...,
        metric: str | None = ...,
        local_k: int | None = ...,
    ) -> ENN: ...
    def ensure_sync(self) -> ENN: ...
    def schedule_flush(self) -> ENN: ...
    def persist_index(self) -> ENN: ...
    def fork(self) -> ENN: ...
    def posterior(
        self,
        x: NDArray[np.float64],
        k_neighbors: int,
        epistemic_scale: float,
        aleatoric_scale: float,
        exclude_nearest: bool = ...,
        observation_noise: bool = ...,
        tie_mode: int = ...,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.intp] | None,
    ]: ...
    def batch_posterior(
        self,
        x: NDArray[np.float64],
        k_values: Sequence[int],
        epistemic_scales: Sequence[float],
        aleatoric_scales: Sequence[float],
        exclude_nearest: bool = ...,
        observation_noise: bool = ...,
        tie_mode: int = ...,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]: ...
    def posterior_draw(
        self,
        x: NDArray[np.float64],
        k_neighbors: int,
        epistemic_scale: float,
        aleatoric_scale: float,
        function_seeds: Sequence[int],
        exclude_nearest: bool = ...,
        observation_noise: bool = ...,
        tie_mode: int = ...,
    ) -> tuple[NDArray[np.float64], list[list[int]]]: ...
    def conditional_posterior(
        self,
        x_whatif: NDArray[np.float64],
        y_whatif: NDArray[np.float64],
        x: NDArray[np.float64],
        k_neighbors: int,
        epistemic_scale: float,
        aleatoric_scale: float,
        exclude_nearest: bool = ...,
        observation_noise: bool = ...,
        tie_mode: int = ...,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.intp] | None,
    ]: ...
    def conditional_draw(
        self,
        x_whatif: NDArray[np.float64],
        y_whatif: NDArray[np.float64],
        x: NDArray[np.float64],
        k_neighbors: int,
        epistemic_scale: float,
        aleatoric_scale: float,
        function_seeds: Sequence[int],
        exclude_nearest: bool = ...,
        observation_noise: bool = ...,
        tie_mode: int = ...,
    ) -> tuple[NDArray[np.float64], list[list[int]]]: ...
    def neighbors(
        self,
        x: NDArray[np.float64],
        k: int,
        exclude_nearest: bool = ...,
    ) -> NDArray[np.intp]: ...
    def nearest_neighbors(
        self,
        x: NDArray[np.float64],
        search_k: int,
        exclude_nearest: bool = ...,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def posterior_neighbors(
        self,
        x: NDArray[np.float64],
        search_k: int,
        exclude_nearest: bool = ...,
        tie_neighbors: bool = ...,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def device_posterior(
        self,
        x: object,
        k_neighbors: int,
        epistemic_scale: float,
        aleatoric_scale: float,
        exclude_nearest: bool = ...,
        observation_noise: bool = ...,
        tie_mode: int = ...,
    ) -> Posterior: ...

class Telemetry:
    dt_fit: float
    dt_gen: float
    dt_sel: float
    dt_tell: float
    num_candidates: int

class BayesOptimizer:
    def ask(
        self, num_arms: int = ..., seed: int | None = ...
    ) -> tuple[BayesOptimizer, NDArray[np.float64]]: ...
    def tell(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        seed: int | None = ...,
        y_var: NDArray[np.float64] | None = ...,
    ) -> BayesOptimizer: ...
    def complete_ids(
        self,
        ids: Sequence[int],
        y: NDArray[np.float64],
        seed: int | None = ...,
        y_var: NDArray[np.float64] | None = ...,
    ) -> BayesOptimizer: ...
    def cancel_ids(
        self, ids: Sequence[int], seed: int | None = ...
    ) -> BayesOptimizer: ...
    def restart_region(
        self,
        region: int,
        new_center: NDArray[np.float64],
        seed: int | None = ...,
    ) -> tuple[BayesOptimizer, list[int]]: ...
    def import_observations(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        seed: int | None = ...,
        y_var: NDArray[np.float64] | None = ...,
    ) -> BayesOptimizer: ...
    def posterior_mu(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fork(self) -> BayesOptimizer: ...
    def shares_storage(self, other: BayesOptimizer) -> bool: ...
    def shares_slabs(self, other: BayesOptimizer) -> bool: ...
    def adopt_posterior(self, donor: BayesOptimizer) -> BayesOptimizer: ...
    def freeze(self) -> bytes: ...
    def freeze_host(
        self,
        seed: int,
        epoch: int,
        identified: bool,
        id_map: Sequence[tuple[int, int]],
    ) -> bytes: ...
    def thaw(self, data: bytes) -> BayesOptimizer: ...
    def thaw_host(
        self,
        data: bytes,
        default_seed: int = ...,
        default_epoch: int = ...,
        default_identified: bool = ...,
    ) -> tuple[BayesOptimizer, tuple[int, int, bool, list[tuple[int, int]]]]: ...
    def pending_ids(self) -> list[int] | None: ...
    def has_surrogate(self) -> bool: ...
    @property
    def ingestion_failure(self) -> str | None: ...
    def init_progress(self) -> tuple[int, int] | None: ...
    def telemetry(self) -> Telemetry: ...
    def num_observations(self) -> int: ...
    def num_regions(self) -> int: ...
    def tr_length(self) -> float: ...
    def device(self) -> str: ...
    def best_y(self) -> float | None: ...
    def unit_incumbent(self) -> NDArray[np.float64] | None: ...
    def incumbent_x(self) -> NDArray[np.float64] | None: ...
    def lengthscales(self) -> NDArray[np.float64] | None: ...
    def bounds(self) -> NDArray[np.float64]: ...
    def digest_hex(self) -> str: ...
    def digest_host(self, seed: int, epoch: int, identified: bool) -> str: ...
    def x_obs(self) -> NDArray[np.float64] | None: ...
    def y_obs(self) -> NDArray[np.float64] | None: ...

class MultiTrustRegion:
    def __init__(
        self,
        num_dim: int,
        num_regions: int = ...,
        sharing_policy: str = ...,
        seed: int | None = ...,
    ) -> None: ...
    def num_regions(self) -> int: ...
    def num_dim(self) -> int: ...
    def active_count(self) -> int: ...
    def get_centers(self) -> NDArray[np.float64]: ...
    def get_lengths(self) -> NDArray[np.float64]: ...
    def get_incumbents(self) -> NDArray[np.float64]: ...
    def tell(
        self,
        x_batch: NDArray[np.float64],
        y_batch: NDArray[np.float64],
    ) -> MultiTrustRegion: ...
    def allocate(self, budget: int) -> list[tuple[int, int, int]]: ...
    def allocate_with(
        self, budget: int, utility: NDArray[np.float64]
    ) -> list[tuple[int, int, int]]: ...
    def select(
        self,
        candidates: Sequence[tuple[int, int, int, float]],
        num_arms: int,
    ) -> list[tuple[int, int, int, float]]: ...
    def variance(self, region: int) -> float | None: ...
    def restart_region(
        self, region: int, new_center: NDArray[np.float64]
    ) -> MultiTrustRegion: ...
    def fork(self) -> MultiTrustRegion: ...

class DenseLinear:
    def __init__(
        self,
        weight: ArrayLike,
        bias: ArrayLike | None = ...,
        device: Device | str | None = ...,
    ) -> None: ...
    @property
    def in_features(self) -> int: ...
    @property
    def out_features(self) -> int: ...
    @property
    def device(self) -> str: ...
    def __call__(self, x: ArrayLike) -> NDArray[np.float32]: ...

class _StepGuard:
    def __init__(self) -> None: ...
    @property
    def ema_loss(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def backoffs(self) -> int: ...
    def observe(self, loss: float) -> tuple[_StepGuard, float]: ...

class _Pending:
    @property
    def done(self) -> bool: ...
    def wait(self) -> tuple[_Arena, tuple[float, float, int, float, int]]: ...

class _Arena:
    @staticmethod
    def dense(
        layers: int,
        width: int,
        q_heads: int,
        kv_heads: int,
        ff_width: int,
        vocab: int,
        seq_len: int,
        seed: int,
        mode: str = ...,
        pull: str = ...,
        dtype: str = ...,
        device: str = ...,
        ridge: float = ...,
        momentum: float = ...,
        decay: float = ...,
        kron_rank: int = ...,
        strip_width: int = ...,
        polar_steps: int = ...,
        tied_cap: float = ...,
        ada_ns: bool = ...,
        kacz_rows: int = ...,
        kacz_iters: int = ...,
        kacz_vel: float = ...,
        metric_gs: bool = ...,
        secant: float = ...,
        expert_opt: str = ...,
        embed_opt: str = ...,
        norm_opt: str = ...,
        recipe: str = ...,
        history_path: str | None = ...,
        manifest_path: str | None = ...,
        opt_spec: Mapping[str, object] | None = ...,
    ) -> _Arena: ...
    @staticmethod
    def mhc(
        layers: int = ...,
        d_model: int = ...,
        q_heads: int = ...,
        kv_heads: int = ...,
        head_dim: int = ...,
        ffn_width: int = ...,
        experts: int = ...,
        top_k: int = ...,
        vocab: int = ...,
        context: int = ...,
        shortlist_k: int = ...,
        seed: int = ...,
        key: Key | None = ...,
        mode: str = ...,
        pull: str = ...,
        expert_opt: str = ...,
        embed_opt: str = ...,
        norm_opt: str = ...,
        device: str = ...,
        ridge: float = ...,
        momentum: float = ...,
        decay: float = ...,
        kacz_rows: int = ...,
        kacz_iters: int = ...,
        dtype: str = ...,
        polar_steps: int = ...,
        kron_rank: int = ...,
        strip_width: int = ...,
        tied_cap: float = ...,
        ada_ns: bool = ...,
        kacz_vel: float = ...,
        metric_gs: bool = ...,
        secant: float = ...,
        recipe: str = ...,
        history_path: str | None = ...,
        chunk_rows: int | None = ...,
        attn: str = ...,
        block_size: int = ...,
        sel_k: int = ...,
        capacity: float = ...,
        layer_order: Sequence[int] | None = ...,
        manifest_path: str | None = ...,
        opt_spec: Mapping[str, object] | None = ...,
    ) -> _Arena: ...
    def step(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        lr: float,
        lr_embed: float,
        eta: float = ...,
        lr_experts: float | None = ...,
        lr_norms: float | None = ...,
    ) -> tuple[_Arena, tuple[float, float, int, float, int]]: ...
    def profile(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        lr: float,
        lr_embed: float,
        eta: float = ...,
        lr_experts: float | None = ...,
        lr_norms: float | None = ...,
    ) -> tuple[
        _Arena,
        tuple[float, float, int, float, int],
        tuple[
            str,
            float,
            float,
            int,
            int,
            list[tuple[str, int, int, float, float, int, int, int, int, int]],
        ],
    ]: ...
    def submit(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        lr: float,
        lr_embed: float,
        eta: float = ...,
        lr_experts: float | None = ...,
        lr_norms: float | None = ...,
    ) -> _Pending: ...
    def loss(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        zero: list[str] | None = ...,
    ) -> float: ...
    def stats(self) -> tuple[bool, int, int, list[tuple[str, float]]]: ...
    def save_bytes(self) -> bytes: ...
    def load_bytes(self, bytes: bytes) -> _Arena: ...
    def save_store(self, root: str, keep: int = ...) -> None: ...
    def load_store(self, root: str, step: int | None = ...) -> tuple[_Arena, int]: ...
    def digest(self) -> str: ...
    def layout(self) -> list[tuple[str, int, list[int]]]: ...
    def plan_info(self) -> tuple[str, int, int, int, int, bool]: ...
    def group_policy(self) -> tuple[str, str, str, str]: ...
    def stage_policy(
        self,
    ) -> tuple[
        list[tuple[str, str, str, str, str, float, float]],
        tuple[float, float, float],
        tuple[str, float, float, float],
    ]: ...
    def credit_policy(
        self,
    ) -> tuple[str, list[tuple[str, str]], int, int, int, int, int, int]: ...
    @property
    def param_count(self) -> int: ...
    @property
    def seq_len(self) -> int: ...
    @property
    def step_count(self) -> int: ...
    @property
    def consumed(self) -> bool: ...
    @property
    def device(self) -> str: ...

class _FbtModule:
    StepGuard: type[_StepGuard]
    Pending: type[_Pending]
    Arena: type[_Arena]
    def schedule_eta(
        self,
        kind: str,
        round: int,
        total: int,
        warmup_frac: float = ...,
        decay_frac: float = ...,
        warmup: int = ...,
        t0: float = ...,
    ) -> float: ...
    def train_boep(
        self,
        preset: str,
        arch: str = ...,
        rounds: int = ...,
        seq_len: int = ...,
        check_interval: int = ...,
        save_interval: int = ...,
        lr: float = ...,
        lr_embed: float = ...,
        ridge: float = ...,
        decay: float = ...,
        momentum: float = ...,
        schedule: str = ...,
        seed: int | None = ...,
        key: Key | None = ...,
        save_path: str | None = ...,
        load_path: str | None = ...,
        manifest_path: str | None = ...,
        history_path: str | None = ...,
        recipe: str = ...,
        skip_preflight: bool = ...,
        device: str = ...,
        mode: str = ...,
        dtype: str = ...,
        pull: str = ...,
        expert_opt: str = ...,
        embed_opt: str = ...,
        norm_opt: str = ...,
        skip_batches: int = ...,
        kron_rank: int = ...,
        strip_width: int = ...,
        polar_steps: int = ...,
        tied_cap: float = ...,
        ada_ns: bool = ...,
        kacz_iters: int = ...,
        kacz_vel: float = ...,
        metric_gs: bool = ...,
        secant: float = ...,
        layers: int | None = ...,
        width: int | None = ...,
        q_heads: int | None = ...,
        kv_heads: int | None = ...,
        head_dim: int | None = ...,
        ff_dim: int | None = ...,
        experts: int | None = ...,
        top_k: int | None = ...,
        shortlist_k: int = ...,
        keep_checkpoints: int = ...,
        chunk_rows: int | None = ...,
        opt_spec: Mapping[str, object] | None = ...,
    ) -> dict[str, float]: ...
    def checkpoint_steps(self, root: str) -> list[int]: ...
    def rollback(self, root: str, step: int) -> list[int]: ...
    def save_states(
        self,
        items: list[tuple[str, _Arena]],
        root: str,
        step: int,
        keep: int = ...,
    ) -> None: ...
    def load_states(
        self,
        items: list[tuple[str, _Arena]],
        root: str,
        step: int | None = ...,
    ) -> list[tuple[str, _Arena]]: ...

class _ModelModule:
    ENN: type[ENN]
    ENNParams: type[ENNParams]
    Posterior: type[Posterior]
    Tensor: type[Tensor]

class _FitModule:
    def fit_model(
        self,
        model: ENN,
        k: int,
        num_candidates: int,
        num_samples: int,
        infer_aleatoric: bool = ...,
        seed: int | None = ...,
        warm: ENNParams | None = ...,
    ) -> ENNParams: ...
    def subsample_loglik(
        self,
        model: ENN,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        k_values: Sequence[int],
        epistemic_scales: Sequence[float],
        aleatoric_scales: Sequence[float],
        p: int,
        seed: int | None = ...,
        y_std: NDArray[np.float64] | None = ...,
    ) -> list[float]: ...
    def row_loglik(
        self,
        model: ENN,
        rows: Sequence[int],
        k_values: Sequence[int],
        epistemic_scales: Sequence[float],
        aleatoric_scales: Sequence[float],
        p: int,
        seed: int | None = ...,
        y_std: NDArray[np.float64] | None = ...,
    ) -> list[float]: ...

class _OptimizerModule:
    BayesOptimizer: type[BayesOptimizer]
    Telemetry: type[Telemetry]
    MultiTrustRegion: type[MultiTrustRegion]
    Device: type[Device]
    DenseLinear: type[DenseLinear]
    def create_optimizer(
        self,
        bounds: NDArray[np.float64],
        kind: str,
        k: int = ...,
        num_init: int = ...,
        num_regions: int = ...,
        seed: int | None = ...,
        cfg: Mapping[str, object] | None = ...,
        gp: object | None = ...,
        fit_steps: int = ...,
        gp_factory: object | None = ...,
        device: Device | str | None = ...,
    ) -> BayesOptimizer: ...
    def enn_tr(
        self,
        bounds: NDArray[np.float64],
        k: int = ...,
        num_init: int = ...,
        num_regions: int = ...,
        seed: int | None = ...,
        config: Mapping[str, object] | None = ...,
        device: Device | str | None = ...,
    ) -> BayesOptimizer: ...
    def dense_apply(
        self,
        x: ArrayLike,
        weight: ArrayLike,
        bias: ArrayLike | None = ...,
        device: Device | str | None = ...,
    ) -> NDArray[np.float32]: ...
    def dense_dist2(
        self,
        a: ArrayLike,
        b: ArrayLike,
        device: Device | str | None = ...,
    ) -> NDArray[np.float32]: ...

class _HashModule:
    Key: type[Key]
    def normal_hash(
        self,
        function_seeds: NDArray[np.int64],
        data_indices: NDArray[np.int64],
        num_metrics: int,
    ) -> NDArray[np.float64]: ...

class _HypervolumeModule:
    def hypervolume2d_max(
        self,
        points: NDArray[np.float64],
        ref_point: NDArray[np.float64],
    ) -> float: ...

class _UtilModule:
    def standardize_y(self, y: NDArray[np.float64]) -> tuple[float, float]: ...
    def pareto2d_max(
        self,
        a: NDArray[np.float64],
        b: NDArray[np.float64],
        idx: NDArray[np.intp] | None = ...,
    ) -> NDArray[np.intp]: ...
    def sobol_indices(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    def sobol_sequence(
        self, dimension: int, num_points: int, seed: int | None = ...
    ) -> NDArray[np.float64]: ...
    def pareto_arms(
        self,
        x_cand: NDArray[np.float64],
        mu: NDArray[np.float64],
        se: NDArray[np.float64],
        num_arms: int,
        seed: int,
    ) -> NDArray[np.float64]: ...
    def ensure_config_file(self, path: str | None = ...) -> str: ...

class Var:
    def __init__(self, bits: NDArray[np.uint16]) -> None: ...
    @staticmethod
    def device_info() -> dict[str, object]: ...
    @property
    def size(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def shape(self) -> tuple[int]: ...
    def read(self) -> NDArray[np.uint16]: ...

class _Span:
    def __init__(
        self,
        key: int,
        offset: int,
        length: int,
        scale: float,
        weight: float = ...,
    ) -> None: ...

class Trial:
    def weights(self) -> Var: ...
    def var(self) -> Var: ...
    def describe(
        self,
    ) -> list[tuple[int, float, float, list[tuple[int, float]]]]: ...
    def geometry(self) -> list[tuple[int, float]]: ...
    def base_id(self) -> int: ...

class Region:
    def __init__(
        self,
        base: Var,
        base_value: float,
        blocks: Sequence[_Span],
        capacity: int,
        max_pending: int = ...,
        base_variance: float = ...,
        length_init: float = ...,
        length_min: float = ...,
        length_max: float = ...,
        failure_tolerance: int | None = ...,
        sampler: str = ...,
        reference_seed: int = ...,
    ) -> None: ...
    def enable_paired_relative(self, failure_tolerance: int = ...) -> Region: ...
    def enable_relative(self, failure_tolerance: int) -> Region: ...
    def ask(
        self,
        num_arms: int = ...,
        *,
        seed: int | None = ...,
        k: int = ...,
        num_candidates: int = ...,
        beta: float = ...,
        fit_samples: int = ...,
        fit_candidates: int = ...,
    ) -> tuple[Region, Trial]: ...
    def incumbent(self) -> Var: ...
    def tell(
        self,
        proposal: Trial,
        values: ArrayLike,
        variances: ArrayLike | None = ...,
    ) -> tuple[Region, list[bool]]: ...
    def sync(self) -> tuple[Region, list[bool]]: ...
    def set_profiling(self, enabled: bool) -> Region: ...
    def last_profile(self) -> tuple[float, float, float, float] | None: ...
    def fork(self) -> Region: ...
    def length(self) -> float: ...
    def best(self) -> float: ...
    def best_variance(self) -> float: ...
    def history_len(self) -> int: ...
    def restarts(self) -> int: ...

class RegionTrial:
    @property
    def region(self) -> int: ...
    @property
    def generation(self) -> int: ...
    def weights(self) -> Var: ...
    def var(self) -> Var: ...

class Portfolio:
    def __init__(
        self,
        starts: NDArray[np.uint16],
        values: NDArray[np.float32],
        blocks: Sequence[_Span],
        capacity: int | None = ...,
        length_init: float = ...,
        length_min: float = ...,
        length_max: float = ...,
        allocation: str = ...,
        exploration: float = ...,
        sharing: str = ...,
    ) -> None: ...
    def ask(
        self,
        seed: int | None = ...,
        neighbors: int = ...,
        region: int | None = ...,
        acquisition: str = ...,
    ) -> tuple[Portfolio, RegionTrial]: ...
    def tell(
        self,
        proposal: RegionTrial,
        value: float,
        variance: float = ...,
    ) -> tuple[Portfolio, bool]: ...
    def cancel(self, proposal: RegionTrial) -> Portfolio: ...
    def import_region(
        self, region: int, weights: Var, value: float, variance: float = ...
    ) -> Portfolio: ...
    def import_observations(
        self, weights: Var, value: float, variance: float = ...
    ) -> tuple[Portfolio, list[int]]: ...
    def restart(self, region: int, base: Var, value: float) -> Portfolio: ...
    def incumbent(self, region: int) -> Var: ...
    def flush_sharing(self, region: int) -> Portfolio: ...
    def fork(self) -> Portfolio: ...
    @property
    def sharing_backlog(self) -> list[int]: ...
    @property
    def delivered_imports(self) -> int: ...
    @property
    def best(self) -> tuple[int, float]: ...
    @property
    def trials(self) -> list[int]: ...
    @property
    def device_bytes(self) -> int: ...

class _ExperimentalModule:
    Var: type[Var]
    Span: type[_Span]
    Region: type[Region]
    Trial: type[Trial]
    Portfolio: type[Portfolio]
    RegionTrial: type[RegionTrial]
    def __getattr__(self, name: str) -> object: ...

class _CudaModule:
    def target(self) -> str: ...
    def check(self) -> None: ...
    def trace(self, output: PathLike[str] | str) -> None: ...

class Program:
    def __init__(
        self,
        source: str,
        inputs: Sequence[tuple[Sequence[int], str]],
        outputs: Sequence[tuple[Sequence[int], str]],
        entry: str = ...,
    ) -> None: ...
    @property
    def source(self) -> str: ...
    @property
    def entry(self) -> str: ...
    @property
    def inputs(self) -> list[tuple[list[int], str]]: ...
    @property
    def outputs(self) -> list[tuple[list[int], str]]: ...

class NativeBuffer:
    @property
    def shape(self) -> list[int]: ...
    @property
    def dtype(self) -> str: ...
    def read(self) -> bytes: ...

class NativePending:
    def ready(self) -> bool: ...
    def wait(self) -> list[NativeBuffer]: ...

class NativeSession:
    def __init__(self, *args: object, **kwargs: object) -> None: ...
    @staticmethod
    def compile_tvm(
        source: str,
        entry: str,
        importer: str,
        inputs: Sequence[tuple[Sequence[int], str]],
        outputs: Sequence[tuple[Sequence[int], str]],
    ) -> NativeSession: ...
    @staticmethod
    def compile_xla(
        source: str,
        device: str,
        inputs: Sequence[tuple[Sequence[int], str]],
        outputs: Sequence[tuple[Sequence[int], str]],
    ) -> NativeSession: ...
    @staticmethod
    def load_tvm(
        library: str,
        entry: str,
        device: str,
        inputs: Sequence[tuple[Sequence[int], str]],
        outputs: Sequence[tuple[Sequence[int], str]],
    ) -> NativeSession: ...
    def put(self, shape: Sequence[int], dtype: str, data: bytes) -> NativeBuffer: ...
    def run(self, inputs: Sequence[NativeBuffer]) -> list[NativeBuffer]: ...
    def submit(self, inputs: Sequence[NativeBuffer]) -> NativePending: ...

class TvmBuffer:
    @property
    def shape(self) -> list[int]: ...
    @property
    def dtype(self) -> str: ...
    def read(self) -> bytes: ...

class TvmPending:
    def ready(self) -> bool: ...
    def wait(self) -> list[TvmBuffer]: ...

class TvmSession:
    def __init__(self, source: str, entry: str, importer: str) -> None: ...
    def put(self, shape: Sequence[int], dtype: str, data: bytes) -> TvmBuffer: ...
    def run(self, inputs: Sequence[TvmBuffer]) -> list[TvmBuffer]: ...
    def submit(self, inputs: Sequence[TvmBuffer]) -> TvmPending: ...

class ResidentModel:
    def __init__(
        self,
        *,
        model: str = ...,
        initialization: str = ...,
        seed: int | None = ...,
        backend: str = ...,
    ) -> None: ...
    @staticmethod
    def layout() -> list[tuple[str, int, list[int]]]: ...
    @staticmethod
    def visits() -> list[int]: ...
    @property
    def backend(self) -> str: ...
    @property
    def parameters(self) -> int: ...
    @property
    def rows(self) -> int: ...
    def weights(self) -> bytes: ...
    def submit(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        mask: NDArray[np.uint8],
    ) -> NativePending: ...

train: _FbtModule
fbt: _FbtModule
model: _ModelModule
fit: _FitModule
optimizer: _OptimizerModule
hash: _HashModule
hypervolume: _HypervolumeModule
util: _UtilModule
experimental: _ExperimentalModule
cuda: _CudaModule

def capabilities(*, probe: bool = ...) -> list[_CapabilityRow]: ...
def dosa_topk(
    q: NDArray[np.float64],
    k: NDArray[np.float64],
    w: NDArray[np.float64],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    top_k: int,
    budget: int = ...,
    capacity: int = ...,
    device: str = ...,
) -> tuple[NDArray[np.int64], NDArray[np.float64], dict[str, float]]: ...
def verify_upstream_lock(
    name: str, override_dir: str | None = ..., repo_root: str | None = ...
) -> str: ...
def blake3_hex(data: bytes) -> str: ...
def blake3_file(path: str) -> str: ...
def fit_model(
    model: ENN,
    k: int,
    num_candidates: int,
    num_samples: int,
    infer_aleatoric: bool,
    seed: int,
    warm: ENNParams | None = ...,
) -> ENNParams: ...
