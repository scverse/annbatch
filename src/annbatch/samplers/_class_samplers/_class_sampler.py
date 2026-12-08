"""ClassSampler -- class-based chunk sampler."""

from __future__ import annotations

import itertools
import math
import warnings
from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from annbatch.abc import Sampler
from annbatch.samplers._utils import (
    check_lt_1,
    codes_without_na,
    get_torch_worker_info,
    resolve_rng,
    validate_chunk_batch_preload_sizes,
    validate_mask_n_obs_and_resolve,
)
from annbatch.utils import _derive_rng, _OpenPassTracking, split_given_size

from ._rle_manager import RLEManager

if TYPE_CHECKING:
    from collections.abc import Iterator

    from annbatch.types import LoadRequest


class _ClassRunSampler(_OpenPassTracking, Sampler):
    """Construction, masking and pass bookkeeping shared by samplers that read whole single-class chunks."""

    _batch_size: int
    _chunk_size: int
    _preload_nchunks: int
    _num_samples: int
    _n_obs: int
    _rng: np.random.Generator
    _drop_last: bool
    _rle_manager: RLEManager

    def __init__(
        self,
        chunk_size: int,
        preload_nchunks: int,
        batch_size: int,
        *,
        classes: pd.Categorical,
        num_samples: int,
        class_weights: np.ndarray | None = None,
        mask: slice | None = None,
        drop_last: bool = False,
        rng: np.random.Generator | None = None,
    ):
        check_lt_1([num_samples], ["num_samples"])
        # our own copy of the codes, so editing the caller's categorical later cannot reach the sampler
        codes = np.array(codes_without_na(classes, "classes"))
        classes = pd.Categorical.from_codes(codes, dtype=classes.dtype, validate=False)
        n_obs = int(codes.shape[0])

        validate_chunk_batch_preload_sizes(chunk_size, preload_nchunks, batch_size)
        if mask is None:
            mask = slice(0, None)
        start, stop = validate_mask_n_obs_and_resolve(mask, n_obs)

        self._n_obs = n_obs
        self._rng = resolve_rng(rng)
        self._num_samples = num_samples
        self._drop_last = drop_last
        self._batch_size, self._chunk_size, self._preload_nchunks = batch_size, chunk_size, preload_nchunks

        # classes and their weights are mask-independent; kept so any mask can renormalize from them
        self._rle_manager = RLEManager(
            mask=slice(start, stop),
            classes=classes,
            weights=class_weights,
            chunk_size=self._chunk_size,
        )

    @property
    def mask(self) -> slice:
        return self._rle_manager.mask

    @mask.setter
    def mask(self, value: slice) -> None:
        # resolve + eagerly rebuild so range errors (run-length, no active class) surface on assignment
        start, stop = validate_mask_n_obs_and_resolve(value, self._n_obs)
        mask = slice(start, stop)
        # a pass draws all its slices up front, so a mask moved now would be reported by the
        # getter but never read
        if mask != self.mask and self._num_open_passes > 0:
            raise ValueError(
                f"mask cannot move to {mask} while a pass is being iterated, since that pass's slices "
                "are already drawn. Finish or close the iterator first."
            )
        self._rle_manager.mask = mask

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def shuffle(self) -> bool:
        return True

    def n_batches(self, n_obs: int) -> int:
        del n_obs  # determined by num_samples, not the loader size
        if self._drop_last:
            return self._num_samples // self._batch_size
        return math.ceil(self._num_samples / self._batch_size)

    def validate(self, n_obs: int) -> None:
        """Validate that the codes describe exactly the loader's observations."""
        if n_obs != self._n_obs:
            raise ValueError(
                f"classes length ({self._n_obs}) does not match loader n_obs ({n_obs}). "
                "The classes column must describe exactly the loader's observations."
            )

    def _sample(self, n_obs: int) -> Iterator[LoadRequest]:
        worker_info = get_torch_worker_info()
        if worker_info is not None and worker_info.num_workers > 1:
            raise NotImplementedError(f"Multiple workers are not supported with {type(self).__name__}.")

        # each pass draws from its own generator, so a pass cut short leaves the next unchanged
        return self._track_pass(self._iter_requests(_derive_rng(self._rng, key=0)))

    def _shuffled_batches(self, slices: list[slice], rng: np.random.Generator) -> Iterator[LoadRequest]:
        """Load requests of ``preload_nchunks`` slices each, cut into batches shuffled within themselves."""
        for window in itertools.batched(slices, self._preload_nchunks):
            n_rows = (len(window) - 1) * self._chunk_size + (window[-1].stop - window[-1].start)
            splits = split_given_size(np.arange(n_rows), self._batch_size)
            if self._drop_last and splits[-1].size < self._batch_size:
                splits = splits[:-1]
                if len(splits) == 0:
                    continue
            for batch in splits:
                # can't vectorize this because we need to return a list, not ndarray
                rng.shuffle(batch)
            yield {"requests": list(window), "splits": splits}

    @abstractmethod
    def _iter_requests(self, rng: np.random.Generator) -> Iterator[LoadRequest]:
        """The load requests of one pass, drawn from ``rng``."""


class _BatchClassPureSampler:
    """A sampler whose every batch comes from a single class of :attr:`classes`."""

    _rle_manager: RLEManager

    @property
    def classes(self) -> pd.Categorical:
        """The class of every observation. Read-only, so in-place edits raise."""
        own = self._rle_manager._classes
        return pd.Categorical.from_codes(own.codes, dtype=own.dtype, validate=False)


class _ClassSamplerMeta(ABCMeta):
    """Warns on WeightedClassSampler-vs-ClassSampler checks; remove with that inheritance."""

    def __instancecheck__(cls, instance: object) -> bool:
        # like ABCMeta, also check the class an object claims (mocks, proxies)
        # https://peps.python.org/pep-3119/#the-abc-module-an-abc-support-framework
        claimed = instance.__class__
        return _warn_weighted_subclasscheck(cls, claimed) or (
            type(instance) is not claimed and _warn_weighted_subclasscheck(cls, type(instance))
        )

    def __subclasscheck__(cls, subclass: type) -> bool:
        return _warn_weighted_subclasscheck(cls, subclass)


def _warn_weighted_subclasscheck(cls: type, subclass: type) -> bool:
    if cls is ClassSampler:
        from ._weighted_class_sampler import WeightedClassSampler

        if issubclass(subclass, WeightedClassSampler):
            warnings.warn(
                "WeightedClassSampler will stop subclassing ClassSampler; "
                "use isinstance(x, (WeightedClassSampler, ClassSampler)).",
                FutureWarning,
                stacklevel=3,
            )
    return ABCMeta.__subclasscheck__(cls, subclass)


class ClassSampler(_BatchClassPureSampler, _ClassRunSampler, metaclass=_ClassSamplerMeta):
    """Sample class-coherent batches with replacement.

    Every batch the :class:`~annbatch.Loader` yields is drawn from a single class:
    a class is drawn ``c ~ Categorical(p)`` (``p`` proportional to ``class_weights``,
    uniform by default) once per ``lcm(chunk_size, batch_size)`` rows, and every batch
    inside that block draws its observations from ``c``. A load request may span several
    classes but no batch mixes them, which makes over- or under-sampling specific
    populations straightforward.

    Sampling is **with replacement** -- each pass draws ``num_samples`` observations
    rather than partitioning a fixed epoch -- so there is no notion of an epoch and the
    number of iterations is fixed. The only size requirement is that
    ``chunk_size * preload_nchunks`` is divisible by ``batch_size`` (already enforced by the
    loader).

    *Class selection.* A class with a non-positive weight is excluded: it is
    never sampled and its runs are exempt from the run-length rule below. Set a
    weight to ``0`` to drop a class; there is no separate exclusion argument.

    *Run-length rule.* Every contiguous run of a *non-excluded* class must span
    at least ``chunk_size`` observations; otherwise no aligned slice fits inside it
    and the sampler raises at construction, naming the offending classes by their
    label.

    *Mask.* Assigning :attr:`mask` restricts sampling to a contiguous observation
    range ``[start, stop)``. The RLE is rebuilt over that window (slice starts stay
    in global coordinates) and cached on the resolved ``(start, stop)`` pair, so
    reassigning the same mask is free. Class weights are renormalized from the
    original values over only the classes present in the new range; if no
    class with a positive weight remains, the assignment raises. Assigning a different
    range while a pass is being iterated also raises, since a pass draws all of its
    slices when it starts.

    Multiple workers are not supported with this sampler.

    Implementation
    --------------
    A run-length encoding (RLE) of ``classes.codes`` is built over the :attr:`mask`
    range. A class boundary may only fall where a chunk edge and a batch edge coincide,
    which happens every ``lcm(chunk_size, batch_size)`` rows; so classes are assigned per
    *group* of ``group_chunks = batch_size // gcd(chunk_size, batch_size)`` chunks (one ``lcm``
    block) -- one class ``c ~ Categorical(p)`` is drawn independently for each group and
    shared across its chunks. Each chunk is then a single-class on-disk read and each batch
    falls inside one group, hence one class. Drawing per *minimal* group packs as many
    classes into a window as coherence allows: up to ``preload_nchunks // group_chunks``
    distinct classes (equivalently ``preload_nchunks * chunk_size // lcm(chunk_size,
    batch_size)``). ``preload_nchunks`` is always a multiple of ``group_chunks`` because
    ``chunk_size * preload_nchunks`` is divisible by ``batch_size``, so groups tile each window.
    A uniform chunk-start within ``c`` is drawn per chunk (a prefix-sum lookup maps it to the
    absolute slice in *O(log n_runs)*), and rows within each batch are shuffled, so batches are
    class-coherent but not ordered. Memory scales with the number of runs
    (``<= n_obs // chunk_size``).

    Examples
    --------
    >>> from annbatch import Loader
    >>> from annbatch.samplers import ClassSampler
    >>> # Get categorical column from collection
    >>> classes = collection.obs(columns=["categories"])["categories"].values
    >>> sampler = ClassSampler(
    ...     chunk_size=10,
    ...     preload_nchunks=4,
    ...     batch_size=10,
    ...     classes=classes,
    ...     num_samples=1000,
    ... )
    >>> loader = Loader(batch_sampler=sampler).use_collection(collection)

    Parameters
    ----------
    chunk_size
        Number of observations in each slice yielded. Also the minimum run length
        required of every non-excluded class (see the run-length rule).
    preload_nchunks
        Number of chunks to load per iteration.
    batch_size
        Number of observations per batch. ``chunk_size * preload_nchunks`` must be divisible
        by it; it need not divide or be a multiple of ``chunk_size``, though only a multiple
        gives each batch its own class draw.
    classes
        A :class:`pandas.Categorical` with one entry per observation, e.g.
        ``df["cell_type"].values`` when the column already has a categorical dtype.
        If loading categories from a :class:`~annbatch.DatasetCollection`, they can be retrieved via
        ``collection.obs(columns=["cell_type"])["cell_type"].values`` (if the column was stored with categorical dtype)
        or converted using ``pd.Categorical(collection.obs(columns=["label"])["label"])`` (if stored as integers or strings).
        Length must equal the loader's ``n_obs``. The obs axis need not be contiguous per class, but
        every run of a non-excluded class must be at least ``chunk_size`` long
        (see the run-length rule above). NA values (``codes == -1``) are not allowed.
    num_samples
        Total number of observations to draw.
    class_weights
        Optional weights, one per class in ``classes.categories``
        (so ``len(class_weights) == len(classes.categories)``), controlling
        how often each class is drawn. A non-positive weight excludes that class
        entirely. When ``None`` (the default) every class is drawn uniformly. For
        proportional (≈ plain global random) sampling pass each class's observation
        count. The weights are kept and, whenever a mask narrows the range, the weights
        of the classes still present are renormalized.
    mask
        Optional contiguous observation range to restrict sampling to. Defaults to
        the whole dataset.
    drop_last
        Whether to drop the last incomplete batch.
    rng
        Random number generator. Note that :func:`torch.manual_seed` has no effect
        here; pass a seeded :class:`numpy.random.Generator` to control randomness.
    """

    def _iter_requests(self, rng: np.random.Generator) -> Iterator[LoadRequest]:
        n_slices, remainder = divmod(self._num_samples, self._chunk_size)
        if remainder > 0:
            n_slices += 1
        # classes may change only on lcm(chunk_size, batch_size) boundaries (where chunk and
        # batch edges align), i.e. every `group_chunks = lcm // chunk_size = batch_size // gcd`
        # chunks. Draw one class per group and repeat it across the group's chunks.
        group_chunks = self._batch_size // math.gcd(self._chunk_size, self._batch_size)
        n_groups = math.ceil(n_slices / group_chunks)
        group_classes = rng.choice(self._rle_manager.codes, size=n_groups, p=self._rle_manager.weights)
        slices = self._rle_manager.slices_from_classes(np.repeat(group_classes, group_chunks)[:n_slices], rng)
        if remainder > 0:
            last = int(slices[-1].start)
            slices[-1] = slice(last, last + remainder)
        yield from self._shuffled_batches(slices, rng)
