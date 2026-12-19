"""BoTorch integration using baux's native, correlated function draws.

GPU queries use the matching native CUDA/Metal posterior and DLPack arrays.
CPU queries use the original host-array interface. Explicit compatibility mode
``allow_host_transfer=True`` permits the host-array path for GPU queries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

try:
    import torch
    from botorch.models.model import Model as BaseModel
    from botorch.posteriors.posterior import Posterior as BasePosterior
    from botorch.sampling.base import MCSampler
    from botorch.sampling.get_sampler import GetSampler
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "BoTorch adapter requires optional extra; "
        'install with `pip install "baux[botorch]"`',
        name=exc.name,
    ) from exc

from .enn.enn_state import ENNState, enn_init
from .enn.posterior_flags import ENNParams, PosteriorFlags


class Model(BaseModel):
    """Expose an existing ENN to BoTorch without replacing its distribution.

    Supports unbatched training data, arbitrary query batches, multiple outputs,
    and boolean observation noise. Bounded outputs, posterior transforms,
    conditioning/fantasies, and input gradients are deliberately unsupported.
    """

    def __init__(
        self,
        enn: (
            ENNState
            | tuple[ArrayLike, ArrayLike]
            | tuple[ArrayLike, ArrayLike, ArrayLike | None]
        ),
        params: ENNParams,
        *,
        allow_host_transfer: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(enn, tuple):
            if len(enn) == 2:
                enn_obj = enn_init(enn[0], enn[1])
            elif len(enn) == 3:
                enn_obj = enn_init(enn[0], enn[1], enn[2])
            else:
                raise TypeError("expected (train_x, train_y[, train_yvar]) tuple")
        elif isinstance(enn, ENNState):
            enn_obj = enn
        else:
            raise TypeError(
                f"expected ENNState or (train_x, train_y) tuple, got {type(enn)}"
            )

        if np.isfinite(enn_obj.y_bounds).any():
            raise ValueError("bounded outputs do not expose exact posterior moments")
        self.enn = enn_obj
        self.params = params
        self.allow_host_transfer = allow_host_transfer

    @property
    def num_outputs(self) -> int:
        """Number of objective outputs modeled by the underlying ENN."""
        return self.enn.num_outputs

    @property
    def batch_shape(self) -> torch.Size:
        """Empty batch shape for unbatched ENN training data."""
        return torch.Size()

    @override
    def posterior(
        self, X, output_indices=None, observation_noise=False, posterior_transform=None
    ):
        if X.device.type not in ("cpu", "cuda", "mps") or X.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError(
                "baux's BoTorch boundary requires CPU, CUDA, or MPS "
                "float32/float64 tensors"
            )
        if X.requires_grad:
            raise NotImplementedError(
                "baux does not provide input gradients to BoTorch"
            )
        if X.ndim < 2 or X.shape[-1] != self.enn.num_dim or X.numel() == 0:
            raise ValueError("queries must have nonempty shape (..., q, dimensions)")
        if not torch.isfinite(X).all():
            raise ValueError("queries must be finite")
        if not isinstance(observation_noise, bool):
            raise NotImplementedError("only boolean observation_noise is supported")
        if posterior_transform is not None:
            raise NotImplementedError(
                "use an MC objective instead of a posterior transform"
            )
        indices = (
            list(range(self.num_outputs))
            if output_indices is None
            else list(output_indices)
        )
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(
                not isinstance(i, int) or i < 0 or i >= self.num_outputs
                for i in indices
            )
        ):
            raise ValueError("output indices must be distinct valid output positions")
        return Posterior(
            self.enn,
            self.params,
            X,
            indices,
            PosteriorFlags(observation_noise=observation_noise),
            allow_host_transfer=self.allow_host_transfer,
            owner=self,
        )


class Posterior(BasePosterior):
    """Native marginals and joint draws with one function seed per MC sample."""

    def __init__(
        self,
        enn: ENNState,
        params: ENNParams,
        queries: torch.Tensor,
        indices: list[int],
        flags: PosteriorFlags,
        *,
        allow_host_transfer: bool,
        owner: Model | None = None,
    ) -> None:
        self._enn = enn
        self._owner = owner
        self._params = params
        self._indices = indices
        self._flags = flags
        self._rows = len(enn)
        self._dtype = queries.dtype
        self._device = queries.device
        self._allow_host_transfer = allow_host_transfer
        self._shape = queries.shape[:-1] + torch.Size([len(indices)])
        self._native = None
        if queries.device.type != "cpu" and not allow_host_transfer:
            self._initdevice(queries)
            return
        self._inithost(queries)

    def _initdevice(self, queries: torch.Tensor) -> None:
        device_queries = (
            queries.detach()
            .to(dtype=torch.float32)
            .reshape(-1, queries.shape[-1])
            .contiguous()
        )
        if not torch.isfinite(device_queries).all():
            raise ValueError("device queries must be representable as finite FP32")
        self._native = self._enn._rust.device_posterior(
            device_queries,
            k_neighbors=int(self._params.k_neighbors),
            epistemic_scale=float(self._params.epistemic_scale),
            aleatoric_scale=float(self._params.aleatoric_scale),
            exclude_nearest=bool(self._flags.exclude_nearest),
            observation_noise=bool(self._flags.observation_noise),
            tie_mode=int(bool(self._flags.tie_neighbors)),
        )
        self._mean = (
            torch.from_dlpack(self._native.mean)
            .to(dtype=self.dtype)[..., self._indices]
            .reshape(self._shape)
        )
        self._variance = (
            torch.from_dlpack(self._native.se)
            .to(dtype=self.dtype)
            .square()[..., self._indices]
            .reshape(self._shape)
        )

    def _inithost(self, queries: torch.Tensor) -> None:
        self._queries = (
            queries.detach()
            # Transfer before widening: combined MPS -> CPU float64 conversion
            # returned zero queries on the supported local Torch runtime.
            .to(device="cpu")
            .to(dtype=torch.float64)
            .numpy()
            .reshape(-1, queries.shape[-1])
            .copy()
        )
        marginal = self._enn.posterior(self._queries, self._params, flags=self._flags)
        self._mean = self._tensor(marginal.mu[:, self._indices])
        self._variance = self._tensor(marginal.se[:, self._indices] ** 2)

    def _check(self) -> None:
        if (self._owner is not None and self._owner.enn is not self._enn) or (
            len(self._enn) != self._rows
        ):
            raise RuntimeError("baux changed; request a fresh posterior")

    def _tensor(self, values: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(
            np.ascontiguousarray(values), dtype=self.dtype, device=self._device
        ).reshape(self._shape)

    @property
    def device(self) -> torch.device:
        """PyTorch device hosting this posterior's query and output tensors."""
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        """Floating-point dtype of this posterior's mean, variance, and samples."""
        return self._dtype

    @property
    def mean(self) -> torch.Tensor:
        """Posterior predictive mean tensor at the queried points."""
        self._check()
        return self._mean

    @property
    def variance(self) -> torch.Tensor:
        """Posterior predictive variance tensor at the queried points."""
        self._check()
        return self._variance

    @override
    def _extended_shape(self, sample_shape=None):
        if sample_shape is None:
            sample_shape = torch.Size()
        return sample_shape + self._shape

    @override
    def rsample(self, sample_shape=None):
        shape = torch.Size([1]) if sample_shape is None else sample_shape
        seeds = torch.randint(0, torch.iinfo(torch.int64).max, shape, device="cpu")
        return self.rsample_from_base_samples(shape, seeds)

    @override
    def rsample_from_base_samples(self, sample_shape, base_samples):
        self._check()
        if base_samples.dtype != torch.int64:
            raise ValueError("baux base samples must be int64 function seeds")
        if base_samples.device.type != "cpu" and not self._allow_host_transfer:
            raise NotImplementedError(
                "function seeds require host arrays; pass "
                "allow_host_transfer=True to permit device-to-host exchange"
            )
        if base_samples.shape != sample_shape:
            raise ValueError("baux requires exactly one function seed per MC sample")
        if sample_shape.numel() == 0:
            return torch.empty(
                self._extended_shape(sample_shape),
                dtype=self.dtype,
                device=self._device,
            )
        if self._native is not None:
            # Function seeds are small host metadata, never query/parameter rows.
            native = self._native.draw(base_samples.detach().reshape(-1).tolist())
            values = torch.from_dlpack(native).to(dtype=self.dtype)
            values = values.reshape(
                sample_shape + self._shape[:-1] + torch.Size([self._enn.num_outputs])
            )
            return values[..., self._indices]
        draws, _ = self._enn.posterior_draw(
            self._queries,
            self._params,
            function_seeds=base_samples.detach().to(device="cpu").reshape(-1).numpy(),
            flags=self._flags,
        )
        values = np.moveaxis(draws[:, self._indices, :], -1, 0)
        return torch.as_tensor(
            np.ascontiguousarray(values), dtype=self.dtype, device=self._device
        ).reshape(self._extended_shape(sample_shape))


class Sampler(MCSampler):
    """Reuse native function seeds across candidates and acquisition evaluations."""

    def __init__(self, sample_shape: torch.Size, seed: int | None = None) -> None:
        super().__init__(sample_shape, seed)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        self.base_samples = torch.randint(
            0,
            torch.iinfo(torch.int64).max,
            sample_shape,
            generator=generator,
            device="cpu",
        )

    @override
    def forward(self, posterior):
        return posterior.rsample_from_base_samples(self.sample_shape, self.base_samples)

    @override
    def _update_base_samples(self, posterior, base_sampler):
        self._instance_check(base_sampler)
        if self.sample_shape != base_sampler.sample_shape:
            raise ValueError("sampler shapes must match")
        self.base_samples = base_sampler.base_samples.clone()


@GetSampler.register(Posterior)
def _sampler(posterior, sample_shape, seed=None):
    return Sampler(sample_shape, seed)


__all__ = ["Model", "Posterior", "Sampler"]
