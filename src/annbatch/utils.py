from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, overload

import anndata as ad
import numpy as np
import pandas as pd
import scipy as sp
import zarr

from .compat import CupyArray, CupyCSRMatrix, JaxArray, JAXCSRMatrix, Tensor

if TYPE_CHECKING:
    from collections.abc import Iterable

    from annbatch.types import OutputInMemoryArray_T


class RemapColumns:
    """A ``transform`` (see :meth:`annbatch.Loader.add_dataset`) moving a sparse dataset's columns onto ``target``.

    Column ``j``, named ``source[j]``, becomes column ``target.get_loc(source[j])``. Only the column indices change:
    the stored values are kept, and a ``target`` feature the dataset lacks stays implicit, not a stored zero, as
    with :func:`anndata.concat` and ``join="outer"``. :attr:`col_map` records where each column went, i.e. which
    ``target`` features the dataset measured. Within a row the new indices keep the dataset's own order, so they are
    unsorted unless that order agrees with ``target``'s.

    Parameters
    ----------
        source
            The dataset's feature names in column order, e.g. its :attr:`~anndata.AnnData.var_names`.
        target
            The loader's feature names, e.g. the union of every dataset's ``var_names`` or a model's gene
            vocabulary; pass ``pd.DataFrame(index=target)`` as the loader's ``var``.
        drop_missing
            Drop the values of ``source`` features that ``target`` lacks (e.g. genes outside a vocabulary) instead
            of raising.

    Examples
    --------
        >>> union = pd.Index(["g0", "g1", "g2"])
        >>> loader = Loader(var=pd.DataFrame(index=union), batch_size=64)
        >>> for a in adatas:
        ...     loader.add_adata(a, transform=RemapColumns(a.var_names, union))
    """

    col_map: np.ndarray
    """``col_map[j]`` is the ``target`` column that the dataset's column ``j`` lands in, ``-1`` if dropped."""
    n_var: int
    """The number of ``target`` features."""

    def __init__(self, source: Iterable[str], target: Iterable[str], *, drop_missing: bool = False) -> None:
        source, target = pd.Index(source), pd.Index(target)
        for name, index in (("source", source), ("target", target)):
            if not index.is_unique:
                raise ValueError(f"{name} feature names must be unique.")
        col_map = target.get_indexer(source)
        if not drop_missing and (missing := source[col_map < 0]).size:
            raise ValueError(
                f"{missing.size} source features are not in target, e.g. {list(missing[:5])}; "
                "pass drop_missing=True to drop them."
            )
        self.col_map = col_map.astype(np.int32 if len(target) <= np.iinfo(np.int32).max else np.int64)
        self.n_var = len(target)
        self._drops = bool((col_map < 0).any())

    def __call__(self, x: sp.sparse.csr_matrix | sp.sparse.csr_array) -> sp.sparse.csr_matrix | sp.sparse.csr_array:
        """``x``'s rows with their columns in ``target``."""
        if not isinstance(x, sp.sparse.csr_matrix | sp.sparse.csr_array):
            raise TypeError(f"RemapColumns moves the columns of CSR data, got {type(x).__name__}.")
        if x.shape[1] != self.col_map.size:
            raise ValueError(f"Expected {self.col_map.size} columns, the length of source, got {x.shape[1]}.")
        indices = self.col_map[x.indices]
        if not self._drops:
            return type(x)((x.data, indices, x.indptr), shape=(x.shape[0], self.n_var))
        keep = indices >= 0
        indptr = np.concatenate([[0], np.cumsum(keep)])[x.indptr]
        return type(x)((x.data[keep], indices[keep], indptr), shape=(x.shape[0], self.n_var))


def split_given_size(a: np.ndarray, size: int, *, copy: bool = False) -> list[np.ndarray]:
    """Wrapper around `np.split` to split up an array into `size` chunks.

    The pieces are views into `a` unless `copy` is set; set it when `a` is shuffled in place
    after the pieces are handed out.
    """
    pieces = np.split(a, np.arange(size, len(a), size))
    return [piece.copy() for piece in pieces] if copy else pieces


def interval_indexer_from_slices(slices: Iterable[slice]) -> pd.IntervalIndex:
    """Generate an IntervalIndex from a list of slices representing start-stop bounds."""
    len_bounds = list(itertools.accumulate((sum(s.stop - s.start for s in v) for v in slices), initial=0))
    starts = len_bounds[:-1]
    ends = len_bounds[1:]
    return pd.IntervalIndex.from_tuples(
        list(zip(starts, ends, strict=True)),
        closed="left",
    )


@dataclass
class CSRContainer:
    """A low-cost container for moving around the buffers of a CSR object"""

    elems: tuple[np.ndarray, np.ndarray, np.ndarray]
    shape: tuple[int, int]
    dtype: np.dtype


# TODO: make this part of the public zarr or zarrs-python API.
# We can do chunk coalescing in zarrs based on integer arrays, so I think
# there would make sense with ezclump or similar.
# Another "solution" would be for zarrs to support integer indexing properly, if that pipeline works,
# or make this an "experimental setting" and to use integer indexing for the zarr-python pipeline.
# See: https://github.com/zarr-developers/zarr-python/issues/3175 for why this is better than simpler alternatives.
class MultiBasicIndexer(zarr.core.indexing.Indexer):
    """Custom indexer to enable joint fetching of disparate slices"""

    def __init__(self, indexers: list[zarr.core.indexing.Indexer]):
        self.shape = (sum(i.shape[0] for i in indexers), *indexers[0].shape[1:])
        self.drop_axes = indexers[0].drop_axes  # maybe?
        self.indexers = indexers

    def __iter__(self):
        total = 0
        for i in self.indexers:
            for c in i:
                out_selection = c[2]
                gap = out_selection[0].stop - out_selection[0].start
                yield type(c)(c[0], c[1], (slice(total, total + gap), *out_selection[1:]), c[3])
                total += gap


def _spawn_worker_rng(rng: np.random.Generator, worker_id: int) -> np.random.Generator:
    """Create a worker-specific RNG using the sequence-of-integers seeding pattern.

    Uses NumPy's recommended approach for multi-process RNG. See:
    https://numpy.org/doc/stable/reference/random/parallel.html#sequence-of-integer-seeds
    """
    root_seed = rng.integers(np.iinfo(np.int64).max)
    return np.random.default_rng([worker_id, root_seed])


def check_lt_1(vals: list[int], obs: list[str]) -> None:
    """Raise a ValueError if any of the values are less than one.

    The format of the error is "{obs[i]} must be greater than 1, got {values[i]}"
    and is raised based on the first found less than one value.

    Parameters
    ----------
        vals
            The values to check < 1
        obs
            The label for the value in the error if the value is less than one.

    Raises
    ------
        ValueError: _description_
    """
    if any(is_lt_1 := [v < 1 for v in vals]):
        label, value = next(
            (label, value)
            for label, value, check in zip(
                obs,
                vals,
                is_lt_1,
                strict=True,
            )
            if check
        )
        raise ValueError(f"{label} must be greater than 1, got {value}")


class SupportsShape(Protocol):  # noqa: D101
    @property
    def shape(self) -> tuple[int, int] | list[int]: ...  # noqa: D102


def check_var_shapes(objs: list[SupportsShape]) -> None:
    """Small utility function to check that all objects have the same shape along the second axis"""
    if not all(objs[0].shape[1] == d.shape[1] for d in objs):
        raise ValueError("TODO: All datasets must have same shape along the var axis.")


@overload
def convert(input: OutputInMemoryArray_T, preload_to_gpu: bool, to: Literal["torch"]) -> Tensor: ...
@overload
def convert(input: OutputInMemoryArray_T, preload_to_gpu: bool, to: Literal["jax"]) -> JaxArray | JAXCSRMatrix: ...
def convert(
    input: OutputInMemoryArray_T, preload_to_gpu: bool, to: Literal["torch", "jax"]
) -> Tensor | JaxArray | JAXCSRMatrix:
    """Convert the input array to an output array based on the user's to argument"""
    if to == "torch":
        return _to_torch(input, preload_to_gpu)
    return _to_jax(input)


def _to_jax(input: OutputInMemoryArray_T) -> JaxArray | JAXCSRMatrix:
    """Convert to jax"""
    import jax.numpy as jnp
    from jax.experimental.sparse import CSR

    if isinstance(input, CupyArray | np.ndarray):
        return jnp.from_dlpack(input)
    if isinstance(input, CupyCSRMatrix | sp.sparse.csr_matrix):
        return CSR(
            (
                jnp.from_dlpack(input.data),
                jnp.from_dlpack(input.indices),
                jnp.from_dlpack(input.indptr),
            ),
            shape=input.shape,
        )
    raise TypeError(f"Cannot convert {type(input)} to jax.Array")


def _to_torch(input: OutputInMemoryArray_T, preload_to_gpu: bool) -> Tensor:
    """Convert to torch"""
    import torch

    if isinstance(input, sp.sparse.csr_matrix):
        # TODO: better way to toggle this off for "production" but on for tests?
        with torch.sparse.check_sparse_tensor_invariants(enable=False):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Sparse CSR tensor support is in beta state", UserWarning)
                # https://github.com/pytorch/pytorch/issues/178309
                # Without this, under `enable=True` above, there would be the above error.
                if input.nnz == 0:
                    indptr = torch.from_numpy(input.indptr)
                    tensor = torch.sparse_csr_tensor(
                        indptr,
                        torch.tensor([], dtype=indptr.dtype),
                        torch.tensor([]),
                        size=input.shape,
                        dtype=torch.from_numpy(input.data).dtype,  # TODO: better way to do this?
                    )
                else:
                    tensor = torch.sparse_csr_tensor(
                        torch.from_numpy(input.indptr),
                        torch.from_numpy(input.indices),
                        torch.from_numpy(input.data),
                        size=input.shape,
                    )
            return tensor
    if isinstance(input, np.ndarray):
        tensor = torch.from_numpy(input)
        return tensor
    if isinstance(input, CupyArray):
        return torch.from_dlpack(input)
    if isinstance(input, CupyCSRMatrix):
        with torch.sparse.check_sparse_tensor_invariants(enable=False):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Sparse CSR tensor support is in beta state", UserWarning)
                return torch.sparse_csr_tensor(
                    torch.from_dlpack(input.indptr),
                    torch.from_dlpack(input.indices),
                    torch.from_dlpack(input.data),
                    size=input.shape,
                )
    raise TypeError(f"Cannot convert {type(input)} to torch.Tensor")


def _read_backed(elem: zarr.Array | zarr.Group) -> Any:
    """Back a dense or sparse array by the store."""
    encoding_type = elem.attrs.get("encoding-type")
    match encoding_type, type(elem):
        case "array", zarr.Array:
            return elem
        case "csr_matrix", zarr.Group:
            return ad.io.sparse_dataset(elem)
        case _, _:
            raise TypeError(f"Unrecognized encoding type {encoding_type} for {elem.name}")


def load_all_aligned(g: zarr.Group) -> ad.AnnData:
    """Load ``X``, ``obs``, ``var`` and the ``obsm``/``layers`` keys a store can back.

    Everything backable is loaded although :class:`~annbatch.Loader` yields only ``X``/``obs``/``var`` for now,
    so that dropping the extras happens in exactly one place - :meth:`Loader._add_adata_unchecked` - and yielding
    them later is a change to that method alone. Only dense arrays and CSR matrices are taken; anything else
    (a dataframe or an awkward array in ``obsm``, say) the loader could not yield anyway, so it is skipped.
    """
    var = g["var"]
    return ad.AnnData(
        X=_read_backed(g["X"]),
        obs=ad.io.read_elem(g["obs"]),
        var=pd.DataFrame(index=pd.Index(ad.io.read_elem(var[var.attrs.get("_index")]))),
        **{
            elem: {
                k: _read_backed(v)
                for k, v in g[elem].members()
                if v.attrs.get("encoding-type") in {"csr_matrix", "array"}
            }
            for elem in ("obsm", "layers")
            if elem in g
        },
    )


def _check_df_or_none(elem: object, name: str) -> pd.DataFrame | None:
    if not isinstance(elem, pd.DataFrame | None):
        raise TypeError(f"Expected DataFrame or None for {name}, not {type(elem)}")
    return elem
