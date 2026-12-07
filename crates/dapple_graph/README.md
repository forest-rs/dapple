# dapple_graph

Incremental material and package graphs for [dapple](../../docs/design.md), on
`execution_graph`.

## Field and raster graphs (`MaterialGraph`)

- **Field nodes** add one `dapple_field` op to their inputs' programs,
  importing shared subgraphs once.
- **Realize nodes** turn a periodic field into a raster of its type.
- **Raster nodes** apply a `dapple_raster` operation.
- **Normals nodes** realize a scalar field's normals from its gradient.
- **Mip nodes** filter a scalar raster down one level, bit for bit as
  `dapple_encode::data_mips`; chains of them build whole mip chains.
- **Reduce nodes** reduce a raster of any type one mip level under an
  explicit, type-checked reduction policy.
- **Sample nodes** read a raster of any type and its mips back as a field
  under an explicit sampling policy (nearest for identifiers), so realized,
  blurred or eroded rasters feed further field ops; their change regions
  come from the sampled rasters' changed tiles.

Every node's type is known when it is added (`MaterialGraph::port`): a node
that would refuse its inputs (a blur of identifiers, an average of normals,
linear sampling of identifiers) is refused then, and so is an edit that would
make any node's inputs invalid.

Each node's parameters are one of its inputs, so editing them re-runs exactly
that node and its dependents; a node whose output does not change cuts its
dependents off. Realize, raster, normals and mip nodes recompute only the
tiles an edit reaches. A node nothing reads can be removed. Values on edges
are reference-counted programs and rasters with fingerprints.

## Portable material packages (`package`)

- **Source** (`package::Package`): versioned, canonical JSON defining a
  module interface, required capabilities and pinned module dependencies,
  presets, and a step graph with `logic` expressions, guards
  (`when`/`unless`, normalized by parsed AST), `select`s and `otherwise`
  pass-throughs.
- **Execution artifact** (`package::CompiledPackage`): compiled against a
  `Registry` and executed on `execution_graph`, both as a `dapple_material`
  `Module` and through incremental `PackageSession`s with per-expression and
  per-step early cutoff, dynamic conditional reads (skipped steps never run),
  host resource invalidation, and first-class inspection of steps, wiring
  edges, intermediate outputs, resolved `Args`, logic values, guards and
  orthogonal step state.

## Package logic (`logic`)

Typed scalar (`f32`), integer (`u32`) and flag (`bool`) expressions over named
inputs, compiled into one immutable `Send + Sync` verified `execution_tape`
`Program` and evaluated on caller-owned `Scratch` with per-op trap spans, bit
for bit as Rust's `f32` arithmetic and `libm`. Self-contained on
`execution_tape` alone.

## Observability

Runs report to [`footfall`](https://crates.io/crates/footfall):
`dapple_graph.run` / `dapple_graph.node` plus the eight `TileReport` counters
for `MaterialGraph`, and `dapple_graph.package_run` /
`dapple_graph.package_logic` / `dapple_graph.package_step` for packages.
With no backend installed this costs a level check per emission; nothing is
read back, so results, fingerprints and reports are identical either way.

`#![no_std]` with `alloc`.
