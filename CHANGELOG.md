# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Feature

- {class}`~annbatch.Loader` now yields all `obsm` and `layers` that are passed in with an {class}`anndata.AnnData` object.
- New {class}`~annbatch.samplers.BoundClassSampler`: draws each batch from the class of the matching batch of a {class}`~annbatch.samplers.ClassSampler` or {class}`~annbatch.samplers.BoundClassSampler` it replays, so a second dataset (e.g. controls) stays paired with the first every pass.
- {class}`~annbatch.samplers.ClassSampler` and {class}`~annbatch.samplers.BoundClassSampler` expose their `classes` as a read-only property.

### Breaking

- `rng` must be a {class}`numpy.random.Generator` in {class}`~annbatch.abc.Sampler`
- `preload_to_gpu` now only applies to `cupy` handling in-memory instead of loading the {class}`torch.Tensor` to the GPU. We recommend calling We recommend `.cuda(non_blocking=True, **kwargs)`.
- {class}`~annbatch.samplers.WeightedClassSampler` no longer subclasses {class}`~annbatch.samplers.ClassSampler`, since its batches mix classes. `isinstance(sampler, ClassSampler)` is now `False` for it; check `isinstance(sampler, (ClassSampler, WeightedClassSampler))` to accept both.
- `copy.copy` of a {class}`~annbatch.abc.Sampler` now raises {class}`TypeError`: a shallow copy shares the sampler's random number generator and state. Use `copy.deepcopy`.
- Seeded output of {class}`~annbatch.samplers.RandomSampler`, {class}`~annbatch.samplers.ClassSampler` and {class}`~annbatch.samplers.WeightedClassSampler` differs from 0.3.1, since each pass now draws from its own generator (see Fixed).

### Fixed

- A {class}`~annbatch.samplers.ClassSampler` or {class}`~annbatch.samplers.WeightedClassSampler` deep-copied or pickled during a pass refused every later `mask` change.
- A {class}`~annbatch.samplers.DistributedSampler` copied during a pass reported the wrong number of batches afterwards.
- A {class}`~annbatch.Loader` copied or pickled during iteration refused every later dataset.
- A pass of {class}`~annbatch.samplers.RandomSampler`, {class}`~annbatch.samplers.ClassSampler` or {class}`~annbatch.samplers.WeightedClassSampler` that was cut short (e.g. a `break` or `limit_train_batches`) changed every later pass. Each pass now draws from its own generator, seeded by one draw from `rng`.

### Fixed

- Editing the `classes` categorical in place after building a {class}`~annbatch.samplers.ClassSampler` or {class}`~annbatch.samplers.WeightedClassSampler` reached the sampler, and its next `mask` change rebuilt the runs from the edited codes. Samplers now keep their own copy.

## [0.3.1]

### Changed

- {class}`~annbatch.Loader` no longer validates its batch sampler each time datasets are added; the sampler is validated against the loader's full `n_obs` when iteration starts, so a misconfigured sampler now raises on the first `next(iter(loader))` rather than in `add_adata`/`add_dataset` (https://github.com/scverse/annbatch/issues/289).
- Adding datasets to a {class}`~annbatch.Loader` while it is being iterated now raises {class}`RuntimeError`; finish or close the iterator first.
- `rng=True`/`rng=False` now raise {class}`TypeError` instead of being taken as a seed.

### Deprecated

- Passing an integer seed as `rng` now seeds a generator from it with a {class}`FutureWarning` in {class}`~annbatch.abc.Sampler`; pass a {class}`numpy.random.Generator` such as `np.random.default_rng(0)` instead.

### Fixed

- `class_weights` given as a {class}`pandas.Series` was read positionally, discarding the index and attaching the weights to the wrong classes; it now raises {class}`TypeError`. Pass `class_weights.reindex(classes.categories).to_numpy()` instead.
- A falsy seed such as `rng=0` was silently swapped for a fresh unseeded {class}`numpy.random.Generator`, losing reproducibility; it now seeds the generator (see Deprecated).
- {class}`~annbatch.samplers.DistributedSampler` rank-sharded and re-seeded the sampler it wrapped in place, leaving the caller's own sampler stuck on one rank's shard.
- {class}`~annbatch.samplers.DistributedSampler`'s `len`/`n_batches` and `validate` re-assigned the wrapped sampler's mask on every call; they now only read it, and the shard is applied for the duration of each pass.
- Adding datasets one at a time to a {class}`~annbatch.Loader` validated the sampler against only the rows being added, so a valid `mask` or a {class}`~annbatch.samplers.ClassSampler` covering all datasets was rejected (e.g. `add_adata(a).add_adata(b)` with `classes` for both); see https://github.com/scverse/annbatch/issues/289.
- {class}`~annbatch.samplers.RandomSampler` and {class}`~annbatch.samplers.WeightedClassSampler` handed out `splits` that were views into one row-id buffer they reshuffled between load requests, so an already-yielded request's splits changed underneath the caller (e.g. with `list(sampler.sample(n_obs))`).
- A {attr}`~annbatch.samplers.ClassSampler.mask` assigned part-way through a pass had no effect on that pass, whose slices are all drawn when it starts; it now raises.
- {class}`~annbatch.samplers.ClassSampler`'s summary said a class is drawn per batch; it is drawn per `lcm(chunk_size, batch_size)` rows, so consecutive batches share a draw unless `batch_size` is a multiple of `chunk_size`.

## [0.3.0]

### Feature

- {class}`~annbatch.samplers.WeightedClassSampler` now allows intra-batch weighted sampling.

### Fixed

- {class}`~annbatch.samplers.ClassSampler` picked one of a class's runs uniformly instead of picking uniformly among its chunk starts, oversampling the rows of short runs.

## [0.2.2]

### Feature

- Only `X`, `obs`, and `var` are currently yielded when reading a {class}`~annbatch.DatasetCollection` or adding data via {meth}`~annbatch.Loader.add_adata`/{meth}`~annbatch.Loader.add_adatas`. When observation-aligned {attr}`~anndata.AnnData.obsm` or {attr}`~anndata.AnnData.layers` elements are present, they are not yielded for now and a {class}`FutureWarning` is emitted; a **future release will yield them as well**. To silence the warning, drop these elements beforehand (e.g. via a custom `load_adata` for {meth}`~annbatch.Loader.use_collection`). {attr}`~anndata.AnnData.obsp` is not yielded at all: it is `obs`-aligned on both axes, so a row batch of it is `n_batch` x `n_batch`.

### Fixed

- {class}`~annbatch.samplers.ClassSampler` was producing potentially corrupted, multi-class samples despite its promise of "pure" batches.

## [0.2.1]

### Feature

- A new `to` argument will replace `to_torch` (now deprecated) in {class}`~annbatch.Loader`. `to_torch` previously had automatic recognition of `torch` and would yield batches with {class}`torch.Tensor` if it were installed. The new `to` argument requires explicit setting as one of `torch` or `jax` (or `None` to disable automatic `torch` inference until `to_torch` is removed). `preload_to_gpu` will remain an in-memory shuffle-accelerator but now will go 0-copy to jax if `to="jax"` as well using `dlpack` (just as it did for `torch`).

## [0.2.0]

### Feature

- Add a `merge` argument to {meth}`annbatch.DatasetCollection.add_adatas` to handle how columns in {attr}`~anndata.AnnData.var` are handled when creating the on-disk dataset.
- Now {attr}`annbatch.types.LoadRequest.requests` (formerly `annbatch.types.LoadRequest.chunks`) can also be a numpy array of integers.
- Support in memory matrices ({class}`scipy.sparse.csr_matrix`, {class}`scipy.sparse.csr_array`, {class}`numpy.ndarray`) requiring `numba` for the sparse cases (new additional dependency group for `numba` included).
- Added {class}`annbatch.samplers.ClassSampler`: a replacement sampler that takes a {class}`pandas.Categorical` (e.g. `adata.obs["cell_type"].astype("category")`). Sampling is with replacement; for each batch, classes are drawn by `class_weights` (uniform by default).

### Breaking

- Removal of deprecated `annbatch.ChunkSampler`
- Deprecated `n_iters` method of {class}`~annbatch.abc.Sampler` in favor of `n_batches` to match the actual semantics of the returned value.
- Added `n_batches` method to {class}`~annbatch.abc.Sampler` and all sampler implementations.
- Remove deprecated `concat_strategy` argument from {class}`~annbatch.Loader`
- {attr}`annbatch.types.LoadRequest.splits` now index in **request order** -- position `j` is the `j`-th observation when the request's `chunks` are concatenated in the order given. Previously, `splits` had to index into the loader's internal dataset-grouped memory layout. The {class}`~annbatch.Loader` now remaps splits to that layout itself, so custom samplers must produce chunk-order splits and stop compensating for the dataset reordering.
- Deprecated `annbatch.types.LoadRequest.chunks` in favor of {attr}`annbatch.types.LoadRequest.requests`.

### Fixed

- Handling of different data types i.e., `float32` vs `float64` in the same {class}`~annbatch.Loader`

## [0.1.6]

### Performance

- New internal use of {class}`numpy.ndarray` for indexing means the small chunk sizes (i.e., perfect random sampling) is much more performant.

### Docs

- New docs including a logo!

## [0.1.5]

### Fixed

- Handle indexers for `indices` and `data` separately because their underlying chunking can differ

## [0.1.4]

### Performance

- Preallocate buffers for in-memory handling. `concat_strategy` argument no longer has any affect as the new strategy is as memory efficient and as fast as both strategies.

### Features

- Added `groupby` support to {meth}`annbatch.DatasetCollection.add_adatas` to group observations per dataset before writing collections. When appending to an existing on-disk collection, groupby columns must already exist and categorical categories must be identical to those on-disk.

## [0.1.3]

### Features

- Added {class}`annbatch.samplers.RandomSampler` and {class}`annbatch.samplers.SequentialSampler` as replacements for `annbatch.ChunkSampler`.
- Exposed {class}`annbatch.samplers.DistributedSampler` for distributed training.

### Breaking

- Deprecated `annbatch.ChunkSampler` in favor of {class}`annbatch.samplers.RandomSampler` and {class}`annbatch.samplers.SequentialSampler`.

## [0.1.2]

### Fixed

- To handle `torch>=2.11` + `cupy-cuda12x`, because `torch` installs `cuda13` by default from this version onwards, we now install `cupy-cuda12x[ctk]` to ensure the `cuda` version used matches that of `cupy`. For information on this change [see the cupy docs](https://docs.cupy.dev/en/stable/install.html#installing-cupy).

## [0.1.1]

### Fixed

- Exclude `torch` 2.11 on account of https://github.com/cupy/cupy/issues/9827

## [0.1.0]

### Breaking

- Renamed `annbatch.Loader.add_anndatas` to {meth}`annbatch.Loader.add_adatas`.
- Renamed `annbatch.Loader.add_anndata` to {meth}`annbatch.Loader.add_adata`.
- The `sparse_chunk_size`, `sparse_shard_size`, `dense_chunk_size`, and `dense_shard_size` parameters of {func}`annbatch.write_sharded` have been replaced by `n_obs_per_chunk` (number of observations per chunk, automatically converted to element counts for sparse arrays) and `shard_size` (number of observations per shard or a size string). The corresponding parameters in {meth}`annbatch.DatasetCollection.add_adatas` are `n_obs_per_chunk` and `shard_size`.

### Fixed

- Formatted progress bar descriptions to be more readable.
- {class}`annbatch.DatasetCollection` now accepts a `rng` argument to the {meth}`annbatch.DatasetCollection.add_adatas` method.

### Features

- `shard_size` in {meth}`annbatch.DatasetCollection.add_adatas` and `shard_size` in {func}`annbatch.write_sharded` now accept a human-readable size string (e.g. `'1GB'`, `'512MB'`) in addition to an integer number of observations. When a string is provided, the observation count is derived independently for each array element from its uncompressed bytes-per-row so that every shard stays close to the target size.
- `dataset_size` in {meth}`annbatch.DatasetCollection.add_adatas` now accepts a human-readable size string (e.g. `'20GB'`, `'512MB'`) in addition to an integer number of observations. When a string is provided, the per-row byte size is estimated from the on-disk metadata of the input datasets during validation and used to derive the observation count. The default has changed from `2_097_152` to `'20GB'`.

## [0.0.8]

- {class}`~annbatch.Loader` accepts an `rng` argument now

## [0.0.7]

- Make the in-memory concatenation strategy configurable for {meth}`annbatch.Loader.__iter__` via a `concat_strategy` argument to `__init__` - sparse on-disk will concatenated then shuffled/yielded (faster, higher memory usage) but dense will be shuffled and then concated/yielded (lower memory usage).
- Downcast `indices` of sparse matrices if possible when writing to disk via {attr}`anndata.settings.write_csr_csc_indices_with_min_possible_dtype`

## [0.0.6]

- Don't concatenate all i/o-ed chunks in-memory, instead yielding from individual chunks as though they were concatenated (i.e., not abreaking hcange with the {class}`annbatch.abc.Sampler` API). Should improve memory performance especially for dense data

## [0.0.5]

- Fix bug with bringing the nullable/categorical columns into memory by default

### Breaking

- Now {class}`annbatch.Loader` expects `preload_nchunks * chunk_size % batch_size == 0` for simplification and efficiency.

### Added

- Introduced an {class}`annbatch.abc.Sampler` abstract base class. Users can implement and pass any class instance that is a subclass to the `batch_sampler` argument of {class}`annbatch.Loader`.
- Exposed the older default sampling scheme as `annbatch.ChunkSampler`, which is used internally to match older behavior when `batch_sampler` isn't provided to {class}`annbatch.Loader`.

## [0.0.4]

- Load into memory nullables/categoricals from `obs` by default when shuffling (i.e., no custom `load_adata` argument to `annbatch.DatasetCollection.add_adatas`)

## [0.0.3]

### Breaking

- Revert `h5ad` shuffling into one big store (i.e., go back to sharding into individual files) and add warning that `h5ad` is not fully supported by `annbatch`. `is_collection_h5ad` argument to initialization of {class}`annbatch.DatasetCollection` must be passed when initializing into to use a preshuffled collection of `h5ad` files, reading or writing.
- Renamed {class}`annbatch.types.LoaderOutput` `["labels"]` and `["data"]` to `["obs"]` and `["X"]` respectively.

## [0.0.2]

### Breaking

- `ZarrSparseDataset` and `ZarrDenseDataset` have been conslidated into {class}`annbatch.Loader`
- `create_anndata_collection` and `add_to_collection` have been moved into the `annbatch.DatasetCollection.add_adatas` method
- Default reading of input data is now fully lazy in `annbatch.DatasetCollection.add_adatas`, and therefore the shuffle process may now be slower although have better memory properties. Use `load_adata` argument in `annbatch.DatasetCollection.add_adatas` to customize this behavior.
- Files shuffled under the old `create_anndata_collection` will not be recognized by {class}`annbatch.DatasetCollection` and therefore are not usable with the new {class}`annbatch.Loader.use_collection` API. At the moment, the file metadata we maintain is only for internal purposes - however, if you wish to migrate to be able to use {class}`annbatch.DatasetCollection` in conjunction with {class}`annbatch.Loader.use_collection`, the root folder of the old collection must have attrs `{"encoding-type": "annbatch-preshuffled", "encoding-version": "0.1.0"}` and be a {class}`zarr.Group`. The subfolders (i.e., datasets) must be called `dataset_([0-9]*)`. Otherwise you can use the `annbatch.DatasetCollection.add_adatas` as before.

### Changed

- `preload_to_gpu` now depends on whether `cupy` is installed instead of defaulting to `True`

## [0.0.1]

### Added

- First release
