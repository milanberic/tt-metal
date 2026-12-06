# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""topk_large_indices two-level selection (block_select=32).

A two-level program picks the top 2048 of the 32-key block maxima, then the exact top 2048 among those blocks' keys,
and decides at run time from the search length whether to run that way or single-level. Results are checked with the
value oracle of topk_two_level_reference: the value multiset must equal the exact top-k; which of several tied keys
comes back may differ from single-level selection.
"""

import pytest
import torch
import ttnn

from tests.ttnn.nightly.unit_tests.operations.experimental.topk_two_level_reference import (
    BLOCK,
    GENERATORS,
    K,
    assert_topk_exact,
    block_maxima,
    generate,
    normalize,
)

pytestmark = [
    pytest.mark.use_module_device,
    pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="topk_large_indices is Blackhole-only"),
]

FORCE_TWO_LEVEL = 0
FORCE_SINGLE_LEVEL = 0xFFFFFFFF


def _dev(tensor: torch.Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    return ttnn.from_torch(
        tensor, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _scalar_host(value: int) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1)


def _scalar(device, value: int) -> ttnn.Tensor:
    return _dev(_scalar_host(value), device, ttnn.uint32)


def _write_scalar(tensor: ttnn.Tensor, value: int) -> None:
    """Overwrite a device scalar in place, keeping its buffer (for trace replays)."""
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(_scalar_host(value), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), tensor
    )


def _indices(tt_out: ttnn.Tensor, rows: int, k: int = K) -> torch.Tensor:
    return ttnn.to_torch(tt_out, dtype=torch.uint32).reshape(rows, k).to(torch.int64)


def _mode_tensor(device) -> ttnn.Tensor:
    """A mode output poisoned with 7, so a mode the op did not write fails either expectation."""
    return _scalar(device, 7)


def _mode(mode_tensor: ttnn.Tensor) -> int:
    return int(ttnn.to_torch(mode_tensor, dtype=torch.uint32).reshape(-1)[0])


GRID_ROWS = 9  # worker rows 1-9: the top-k grids


def _grid(device, columns: int | None, rows: int = GRID_ROWS):
    """`columns` x `rows` cores from worker row 1, or None for the default grid."""
    if columns is None:
        return None
    grid = device.compute_with_storage_grid_size()
    if grid.x < columns or grid.y < rows + 1:
        pytest.skip(f"needs a {columns}x{rows + 1} worker grid, got {grid}")
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(columns - 1, rows))])


def _edge_rows(rows: int, columns: int | None, grid_rows: int = GRID_ROWS):
    """Rows to check: the first and last two, and on a `columns` x `grid_rows` grid the rows at its last core and the
    first row past it."""
    edges = {0, 1, rows - 2, rows - 1}
    cores = columns * grid_rows if columns is not None else rows
    if cores < rows:
        edges |= {cores - 1, cores}
    return sorted(r for r in edges if 0 <= r < rows)


def _check_rows(torch_input: torch.Tensor, indices: torch.Tensor, n: int, rows, k: int = K) -> None:
    for row in rows:
        assert_topk_exact(torch_input[row], indices[row], n, k)


def _check_maxima(maxima: ttnn.Tensor, torch_input: torch.Tensor, n: int, rows) -> None:
    """The block maxima the op wrote for `rows` match the host's over the valid prefix."""
    rows = list(rows)
    got = ttnn.to_torch(maxima).reshape(torch_input.shape[0], -1)[rows].float()
    nb = (n + BLOCK - 1) // BLOCK
    assert torch.equal(normalize(got[:, :nb]), block_maxima(torch_input[rows], n)), f"n={n} maxima"


# (valid length, physical width, rows, core-grid columns): lengths across both sides of the block and chunk
# boundaries (65,536 = 2048 blocks), the narrowest two-level width (2049 blocks), the 1M capacity, and row counts with
# and without split rows. The production rows are in test_two_level_default_long_rows.
SHAPES = [
    (1, 65_568, 2, None),
    (K - 1, 65_568, 2, None),
    (5_000, 65_568, 3, None),
    (65_535, 65_568, 2, None),
    (65_536, 131_072, 2, None),
    (65_537, 131_072, 2, None),
    (70_000, 70_016, 2, None),
    (131_072, 131_072, 161, 12),
    (1_048_575, 1_049_600, 2, None),
]


@pytest.mark.parametrize("n,width,rows,columns", SHAPES)
def test_two_level_matches_oracle(device, n, width, rows, columns):
    torch_input = generate("iid", rows, width, 11, n=n)
    mode = _mode_tensor(device)
    blocks = (width + BLOCK - 1) // BLOCK
    maxima = _dev(torch.zeros(1, 1, rows, blocks, dtype=torch.bfloat16), device)
    out = ttnn.experimental.topk_large_indices_with_test_outputs(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=n,
        sub_core_grids=_grid(device, columns),
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
        block_max_output=maxima,
        mode_output=mode,
    )
    assert _mode(mode) == 1
    indices = _indices(out, rows)
    check = range(rows) if rows <= 4 else _edge_rows(rows, columns)
    _check_rows(torch_input, indices, n, check)
    _check_maxima(maxima, torch_input, n, check)


@pytest.mark.parametrize("kind", GENERATORS)
def test_two_level_generators(device, kind):
    rows, width, n = 8, 131_104, 131_090
    torch_input = generate(kind, rows, width, 5, n=n)
    blocks = width // BLOCK
    maxima = _dev(torch.zeros(1, 1, rows, blocks, dtype=torch.bfloat16), device)
    out = ttnn.experimental.topk_large_indices_with_test_outputs(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=n,
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
        block_max_output=maxima,
    )
    _check_rows(torch_input, _indices(out, rows), n, range(rows))
    _check_maxima(maxima, torch_input, n, range(rows))


# Stage 3 stages the selected blocks that share an aligned span (2 KB for rows of at most 8 x 2048 blocks, 1 KB for
# longer ones) and copies them to their slots. These inputs pin the 2048 winning blocks so every chunk is staged:
# - n = 524,272 (16 past a block boundary, 16,384 blocks, 2 KB spans): blocks 0, 10-13, 20, 21 and 31 of the last 256
#   spans, so each staged range is a whole span holding runs of 4 and 2 consecutive members (one local copy each);
#   the partial last block is a member of a staged group, and the keys past n in it are larger than every valid key;
# - n = 1,048,576 (32,768 blocks, 1 KB spans): blocks 0 and 15 of the first 1024 spans, 32 staged pairs per chunk.
# In both the last valid key is the row's maximum, next to stale keys larger still.
@pytest.mark.parametrize(
    "n,members,first_span", [(524_272, (0, 10, 11, 12, 13, 20, 21, 31), 256), (1_048_576, (0, 15), 0)]
)
def test_two_level_staged_gather_patterns(device, n, members, first_span):
    rows, width = 2, (n + BLOCK - 1) // BLOCK * BLOCK + BLOCK
    span_blocks = 32 if n <= 8 * 2048 * BLOCK else 16
    g = torch.Generator().manual_seed(21)
    x = torch.randn(rows, width, generator=g) * 0.1 - 5.0
    spans = range(first_span, first_span + 2048 // len(members))
    blocks = torch.tensor([s * span_blocks + m for s in spans for m in members])
    assert int(blocks.max()) < (n + BLOCK - 1) // BLOCK
    hot = 1.0 + torch.rand(rows, blocks.numel(), generator=g)
    for row in range(rows):
        # Each winning block's maximum sits at its own lane (below 16, inside the last block's valid prefix), so a
        # block copied to the wrong slot, or a slot left with an earlier chunk's data, maps to a background key.
        x[row, blocks * BLOCK + (blocks * 7) % 16] = hot[row]
    x[:, n:] = 100.0
    x[:, n - 1] = 50.0
    torch_input = x.to(torch.bfloat16)
    out = ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=n,
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
    )
    indices = _indices(out, rows)
    _check_rows(torch_input, indices, n, range(rows))
    assert (indices[:, 0] == n - 1).all()


@pytest.mark.parametrize("pattern", ["ties8", "exact_ties", "half_boundary"])
def test_two_level_split_row_ties_order_as_a_whole_row(device, pattern):
    """A row halved across a core pair returns the same ordered indices, ties included, as on one core. In
    exact_ties, exactly 2048 keys, one per block, tie for the top, so each candidate half holds 1024 of the winners
    and a join that kept one half would miss the other's. In half_boundary the row has 1025 live blocks: the partner's
    first table page holds one block, then sentinels."""
    width, n = 262_144, 262_144
    if pattern == "half_boundary":
        n = 1025 * BLOCK
        row = generate("iid", 1, width, 23, n=n)
        # The partner's only live block holds the row's maximum.
        top = 1024 * BLOCK + 5
        row[0, top] = 100.0
    elif pattern == "ties8":
        row = generate("ties8", 1, width, 22, n=n)
    else:
        g = torch.Generator().manual_seed(22)
        x = torch.rand(1, width, generator=g) - 2.0
        blocks = torch.randperm(n // BLOCK, generator=g)[:K]
        x[0, blocks * BLOCK + torch.randint(0, BLOCK, (K,), generator=g)] = 2.0
        row = x.to(torch.bfloat16)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(1, 1))])
    results = []
    for rows in (1, 2):  # one row on two cores is a split row; two rows on two cores are whole rows
        mode = _mode_tensor(device)
        out = ttnn.experimental.topk_large_indices_with_test_outputs(
            _dev(row.repeat(rows, 1).reshape(1, 1, rows, width), device),
            k=K,
            valid_length=n,
            block_select=32,
            two_level_cutover=FORCE_TWO_LEVEL,
            mode_output=mode,
            sub_core_grids=grid,
        )
        assert _mode(mode) == 1
        results.append(_indices(out, rows)[0])
    _check_rows(row, results[0].reshape(1, -1), n, range(1))
    assert torch.equal(results[0], results[1])
    if pattern == "half_boundary":
        assert int(results[0][0]) == top


@pytest.mark.parametrize("cutover,expected_mode", [(FORCE_TWO_LEVEL, 1), (FORCE_SINGLE_LEVEL, 0)])
def test_two_level_supplied_block_maxima(device, cutover, expected_mode):
    """The caller's maxima, with 33 rows on one core in both modes: a core's rows are not limited to the four phase 1
    allows, nor to a 32-row mask. Entries past the valid blocks are larger than every real maximum, so reading past
    the bound picks wrong blocks. The second call hits the cache with new input and maxima tensors, which the program
    must take up."""
    rows, width, n = 33, 70_016, 69_000
    blocks = width // BLOCK
    kept = []
    entries = []
    for seed, kind in ((9, "sinks"), (19, "iid")):
        torch_input = generate(kind, rows, width, seed, n=n)
        maxima = torch.full((rows, blocks), 1e30)
        maxima[:, : (n + BLOCK - 1) // BLOCK] = block_maxima(torch_input, n)
        # Both calls' tensors stay allocated, so the second call's addresses differ from the first's.
        tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
        tt_maxima = _dev(maxima.to(torch.bfloat16).reshape(1, 1, rows, blocks), device)
        kept += [tt_input, tt_maxima]
        mode = _mode_tensor(device)
        out = ttnn.experimental.topk_large_indices_with_test_outputs(
            tt_input,
            k=K,
            valid_length=n,
            block_select=32,
            two_level_cutover=cutover,
            block_max_tensor=tt_maxima,
            sub_core_grids=_grid(device, 1, rows=1),
            mode_output=mode,
        )
        entries.append(device.num_program_cache_entries())
        assert _mode(mode) == expected_mode
        _check_rows(torch_input, _indices(out, rows), n, range(rows))
    assert entries[1] == entries[0], "the second call must reuse the cached program"


def test_two_level_supplied_maxima_partial_last_block(device):
    """The caller's maxima are of whole blocks. With 65,537 valid keys the last block holds one, below the 2048 winners
    (one per block), and a stale key above them: its supplied maximum must not select it over a winner's block."""
    rows, width, n = 2, 65_568, 65_537
    torch_input = torch.full((rows, width), -1.0, dtype=torch.bfloat16)
    torch_input[:, 3 : 2048 * BLOCK : BLOCK] = 2.0
    torch_input[:, n] = 5.0
    maxima = block_maxima(torch_input, width)
    out = ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=n,
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
        block_max_tensor=_dev(maxima.to(torch.bfloat16).reshape(1, 1, rows, -1), device),
    )
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


@pytest.mark.parametrize("columns", [2, 4])
def test_two_level_empty_row_is_sentinels(device, columns):
    """A real-token end of 0 searches nothing: every index is the sentinel. Two rows on two cores are whole rows, on
    four split rows, which phase 1 (with no units) leaves to their pairs."""
    rows, width = 2, 65_568
    torch_input = generate("iid", rows, width, 1)
    out = ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length_tensor=_scalar(device, 1000),
        valid_end_tensor=_scalar(device, 0),
        block_select=32,
        sub_core_grids=_grid(device, columns, rows=1),
    )
    assert (_indices(out, rows) == 0xFFFFFFFF).all()


def test_two_level_trace_crosses_cutover(device):
    """One captured program serves lengths on both sides of the cutover, in both directions, with both metadata
    words changing between replays; the mode output says which way each replay ran. One row on two cores: a split
    row."""
    rows, width, cutover = 1, 70_016, 67_000
    torch_input = generate("iid", rows, width, 6)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    length = _scalar(device, 5_000)
    valid_end = _scalar(device, 5_000)
    mode = _mode_tensor(device)

    def run():
        return ttnn.experimental.topk_large_indices_with_test_outputs(
            tt_input,
            k=K,
            valid_length_tensor=length,
            valid_end_tensor=valid_end,
            block_select=32,
            two_level_cutover=cutover,
            mode_output=mode,
            sub_core_grids=_grid(device, 2, rows=1),
        )

    run()
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output = run()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for n, end in (
            (5_000, 5_000),
            (70_016, 70_016),
            (69_000, 66_000),
            (66_999, 66_999),
            (69_000, 68_000),
            (5_000, 5_000),
        ):
            _write_scalar(length, n)
            _write_scalar(valid_end, end)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            bound = min(n, (end + 31) // 32 * 32)
            assert _mode(mode) == (1 if bound >= cutover else 0), f"replay n={n} end={end}"
            _check_rows(torch_input, _indices(output, rows), bound, range(rows))
    finally:
        ttnn.release_trace(device, trace_id)


def test_two_level_trace_remaps_rows_on_99_cores(device):
    """On 99 cores (no split rows) the cores with a second row change at 393,216, where phase 1 turns long: one
    captured program replayed across it both ways gives exact rows, including rows that change owner."""
    rows, width = 160, 524_288
    torch_input = generate("ties64", rows, width, 24)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    length = _scalar(device, 393_215)

    def run():
        return ttnn.experimental.topk_large_indices(
            tt_input,
            k=K,
            valid_length_tensor=length,
            block_select=32,
            two_level_cutover=FORCE_TWO_LEVEL,
            sub_core_grids=_grid(device, 11),
        )

    run()
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output = run()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for n in (393_215, 393_216, 393_215, 393_216):
            _write_scalar(length, n)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            _check_rows(torch_input, _indices(output, rows), n, (0, 60, 61, 98, 99, 121, 122, 159))
    finally:
        ttnn.release_trace(device, trace_id)


def test_two_level_and_single_level_programs_are_cached_apart(device):
    device.clear_program_cache()
    rows, width = 4, 131_072
    torch_input = generate("iid", rows, width, 2)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    ttnn.experimental.topk_large_indices(tt_input, k=K)
    single = device.num_program_cache_entries()
    ttnn.experimental.topk_large_indices(tt_input, k=K, block_select=32)
    assert device.num_program_cache_entries() == single + 1
    ttnn.experimental.topk_large_indices(tt_input, k=K, block_select=32, two_level_cutover=FORCE_TWO_LEVEL)
    assert device.num_program_cache_entries() == single + 1, "the cutover is a runtime argument"
    # A cache hit takes the new cutover: the mode flips with it on one cached program.
    modes = []
    for cutover in (FORCE_TWO_LEVEL, FORCE_SINGLE_LEVEL, FORCE_TWO_LEVEL):
        mode = _mode_tensor(device)
        out = ttnn.experimental.topk_large_indices_with_test_outputs(
            tt_input, k=K, block_select=32, two_level_cutover=cutover, mode_output=mode
        )
        modes.append(_mode(mode))
        _check_rows(torch_input, _indices(out, rows), width, range(rows))
    assert device.num_program_cache_entries() == single + 2
    assert modes == [1, 0, 1]


def _zeros(device, rows: int, width: int) -> ttnn.Tensor:
    return _dev(torch.zeros(1, 1, rows, width, dtype=torch.bfloat16), device)


def _block_size_16_after_single_level(device):
    narrow = _zeros(device, 1, 4096)
    ttnn.experimental.topk_large_indices(narrow, k=K)
    ttnn.experimental.topk_large_indices(narrow, k=K, block_select=16)


def _mode_output_shares_an_input(device):
    shared = _scalar(device, 70_000)
    ttnn.experimental.topk_large_indices_with_test_outputs(
        _zeros(device, 2, 131_072), k=K, block_select=32, valid_length_tensor=shared, mode_output=shared
    )


# id: (error, message, call)
REJECTED = {
    "public_api_block_max_output": (
        TypeError,
        "incompatible function arguments",
        lambda d: ttnn.experimental.topk_large_indices(
            _zeros(d, 2, 131_072), k=K, block_select=32, block_max_output=_scalar(d, 0)
        ),
    ),
    "block_size_16": (
        RuntimeError,
        "supports 32 only",
        lambda d: ttnn.experimental.topk_large_indices(_zeros(d, 1, 131_072), k=K, block_select=16),
    ),
    # Also when the single-level program for the shape is already cached.
    "block_size_16_cached": (RuntimeError, "supports 32 only", _block_size_16_after_single_level),
    "maxima_input_and_output": (
        RuntimeError,
        "with block_max_tensor none are computed",
        lambda d: ttnn.experimental.topk_large_indices_with_test_outputs(
            _zeros(d, 2, 131_072),
            k=K,
            block_select=32,
            block_max_tensor=_zeros(d, 2, 4096),
            block_max_output=_zeros(d, 2, 4096),
        ),
    ),
    "more_than_four_rows_per_core": (
        RuntimeError,
        "at most 4 rows",
        lambda d: ttnn.experimental.topk_large_indices(
            _zeros(d, 120, 65_568), k=K, block_select=32, sub_core_grids=_grid(d, 3)
        ),
    ),
    "block_max_tensor_shape": (
        RuntimeError,
        "block_max_tensor has shape",
        lambda d: ttnn.experimental.topk_large_indices(
            _zeros(d, 2, 131_072), k=K, block_select=32, block_max_tensor=_zeros(d, 2, 4096 - 32)
        ),
    ),
    "mode_output_shares_an_input": (RuntimeError, "mode_output must not share a buffer", _mode_output_shares_an_input),
}


@pytest.mark.parametrize("case", REJECTED)
def test_two_level_rejects(device, expect_error, case):
    error, message, call = REJECTED[case]
    with expect_error(error, message):
        call(device)


@pytest.mark.parametrize("k,width", [(1024, 131_072), (K, 131_088), (K, 65_536), (K, 2_097_184)])
def test_two_level_falls_back_outside_its_range(device, expect_error, k, width):
    """block_select on an input the two-level program does not cover runs the single-level program, cache entry
    included; the two-level test outputs need a two-level program."""
    rows = 2
    torch_input = generate("iid", rows, width, 4)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    check_cache = (k, width) == (K, 131_088)
    if check_cache:
        ttnn.experimental.topk_large_indices(tt_input, k=k)
        entries = device.num_program_cache_entries()
    out = ttnn.experimental.topk_large_indices(tt_input, k=k, block_select=32)
    if check_cache:
        assert device.num_program_cache_entries() == entries, "the fallback must reuse the single-level program"
    indices = ttnn.to_torch(out, dtype=torch.uint32).reshape(rows, k).to(torch.int64)
    for row in range(rows):
        assert_topk_exact(torch_input[row], indices[row], width, k)
    with expect_error(RuntimeError, "need a two-level program"):
        ttnn.experimental.topk_large_indices_with_test_outputs(
            tt_input, k=k, block_select=32, mode_output=_scalar(device, 0)
        )


def test_two_level_k_below_2048(device):
    """k in (1024, 2048) runs the two-level program, which keeps 2048 blocks and returns the first k ranks."""
    rows, width, n, k = 2, 131_072, 100_000, 1536
    torch_input = generate("iid", rows, width, 8, n=n)
    mode = _mode_tensor(device)
    out = ttnn.experimental.topk_large_indices_with_test_outputs(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=k,
        valid_length=n,
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
        mode_output=mode,
    )
    assert _mode(mode) == 1
    _check_rows(torch_input, _indices(out, rows, k), n, range(rows), k)


@pytest.mark.parametrize("rows", [100, 90])
def test_two_level_cores_with_several_rows(device, rows):
    """Up to four rows per core on 27 cores, each tracked by its own done words on the owner. 100 rows: 19 left over
    after three rounds, too many to pair, so four whole rows on some cores. 90 rows: 9 split rows on 9 pairs, whose
    first cores wait on local row 3's done words."""
    width, n = 131_072, 120_000
    torch_input = generate("iid", rows, width, 17, n=n)
    mode = _mode_tensor(device)
    out = ttnn.experimental.topk_large_indices_with_test_outputs(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=n,
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
        sub_core_grids=_grid(device, 3),
        mode_output=mode,
    )
    assert _mode(mode) == 1
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


def test_two_level_program_cache_keys_and_rebinding(device):
    """Widths sharing everything else get their own programs (bitmap, scratch and maxima pitch follow the width),
    and so do row counts (the program's own maxima tensor is sized by them). On a hit the program takes up
    the new input, output, maxima and mode buffers: every call's tensors stay allocated, so a hit's addresses differ
    from those of the call that created its program. The last call hits a program created with a maxima output and
    computes into its own maxima tensor instead."""
    device.clear_program_cache()
    kept = []
    for rows, width, n, maxima_output in (
        (2, 70_016, 70_000, True),
        (2, 131_072, 131_072, True),
        (2, 70_016, 65_000, True),
        (2, 131_072, 100_000, True),
        (3, 70_016, 70_000, False),
        (2, 70_016, 69_000, False),
    ):
        torch_input = generate("iid", rows, width, n % 997, n=n)
        maxima = _dev(torch.zeros(1, 1, rows, width // BLOCK, dtype=torch.bfloat16), device) if maxima_output else None
        mode = _mode_tensor(device)
        tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
        out = ttnn.experimental.topk_large_indices_with_test_outputs(
            tt_input,
            k=K,
            valid_length=n,
            block_select=32,
            two_level_cutover=FORCE_TWO_LEVEL,
            block_max_output=maxima,
            mode_output=mode,
            sub_core_grids=_grid(device, 6, rows=1),
        )
        kept.append((tt_input, maxima, mode, out))
        assert _mode(mode) == 1
        _check_rows(torch_input, _indices(out, rows), n, range(rows))
        if maxima_output:
            _check_maxima(maxima, torch_input, n, range(rows))
    assert device.num_program_cache_entries() == 3
    for created, hit in ((kept[0], kept[2]), (kept[1], kept[3])):
        for a, b in zip(created, hit):
            assert a.buffer_address() != b.buffer_address()


def test_two_level_largest_width(device):
    """The largest width, 2,097,152, searched whole: 32 maxima chunks, the largest scratch and bitmap, and a winner in
    the last key."""
    rows, width = 2, 2_097_152
    n = width
    torch_input = generate("iid", rows, width, 12, n=n)
    torch_input[:, width - 1] = 100.0
    out = ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=n,
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
    )
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


@pytest.mark.parametrize("winning_blocks", [2047, 2049, 8192])
def test_two_level_winning_block_count_at_the_limit(device, winning_blocks):
    """The top value sits in exactly `winning_blocks` blocks: one fewer and one more than the 2048 blocks selected,
    and every block of the row."""
    rows, width = 2, 262_144
    torch_input = torch.full((rows, width), -2.0, dtype=torch.bfloat16)
    blocks = torch.randperm(width // BLOCK, generator=torch.Generator().manual_seed(winning_blocks))[:winning_blocks]
    torch_input[:, blocks * BLOCK + 7] = 3.0
    torch_input[:, 1::64] = torch.maximum(torch_input[:, 1::64], torch.tensor(1.0, dtype=torch.bfloat16))
    out = ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=width,
        block_select=32,
        two_level_cutover=FORCE_TWO_LEVEL,
    )
    _check_rows(torch_input, _indices(out, rows), width, range(rows))


# The default cutover (two_level_default_cutover), the same on both top-k grids.
DEFAULT_CUTOVER = 98_304


@pytest.mark.parametrize("offset", [-1, 0])
def test_two_level_default_cutover(device, offset):
    """The default cutover: rows run two-level from exactly the cutover. A scalar bound and a
    metadata bound (an offset length capped by a valid end) choose the same mode and the same ordered indices, run
    after run."""
    rows, width, meta_offset, columns = 160, 262_144, 160, 12
    n = DEFAULT_CUTOVER + offset
    torch_input = generate("ties64", rows, width, 14, n=n)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    results = []
    for bound in (
        {"valid_length": n},
        {
            "valid_length_tensor": _scalar(device, n - meta_offset),
            "valid_length_offset": meta_offset,
            "valid_end_tensor": _scalar(device, n),
        },
        {"valid_length": n},
    ):
        mode = _mode_tensor(device)
        out = ttnn.experimental.topk_large_indices_with_test_outputs(
            tt_input, k=K, **bound, block_select=32, sub_core_grids=_grid(device, columns), mode_output=mode
        )
        assert _mode(mode) == (1 if offset >= 0 else 0)
        results.append(_indices(out, rows))
    assert torch.equal(results[0], results[1]), "scalar and metadata bounds returned different ordered indices"
    assert torch.equal(results[0], results[2]), "a repeated call returned different ordered indices"
    _check_rows(torch_input, results[0], n, _edge_rows(rows, columns))


@pytest.mark.parametrize(
    "n,columns,noc",
    [(1_048_576, 12, ttnn.NOC.NOC_0), (524_304, 12, ttnn.NOC.NOC_1)],
    ids=["1M-108", "524304-108-noc1"],
)
def test_two_level_default_long_rows(device, n, columns, noc):
    """The production long rows under the default cutover (test_two_level_trace_remaps_rows_on_99_cores runs long
    rows on the 99-core grid), and a length 16 past a block boundary read over NoC 1."""
    rows, width = 160, 1_049_600
    torch_input = generate("iid", rows, width, 16, n=n)
    mode = _mode_tensor(device)
    maxima = _dev(torch.zeros(1, 1, rows, (width + BLOCK - 1) // BLOCK, dtype=torch.bfloat16), device)
    out = ttnn.experimental.topk_large_indices_with_test_outputs(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length_tensor=_scalar(device, n),
        block_select=32,
        sub_core_grids=_grid(device, columns),
        dram_read_noc=noc,
        block_max_output=maxima,
        mode_output=mode,
    )
    assert _mode(mode) == 1, "the default cutover runs these lengths two-level"
    # 51/52 and 143/144: rows either side of a split pair on both grids.
    check = sorted({51, 52, 143, 144, *_edge_rows(rows, columns)})
    _check_rows(torch_input, _indices(out, rows), n, check)
    _check_maxima(maxima, torch_input, n, check)


@pytest.mark.parametrize("n", [1_500, 3_000])
def test_two_level_program_short_single_level_rows(device, n):
    """A two-level program running single-level on rows of one or two chunks, with split pairs, in scalar mode."""
    rows, width = 3, 131_072
    torch_input = generate("iid", rows, width, 15, n=n)
    out = ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=K,
        valid_length=n,
        block_select=32,
        two_level_cutover=FORCE_SINGLE_LEVEL,
    )
    _check_rows(torch_input, _indices(out, rows), n, range(rows))
