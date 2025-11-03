#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
THRML 3×3 Latin-square "Sudoku" with givens (clamped), terminal only.

What this does
--------------
• Builds a 3×3 Latin-square model with categorical variables (digits 1..3).
• Generates a solvable puzzle by hiding cells from a valid solution.
• Clamps the given cells so the sampler cannot change them.
• Runs THRML categorical Gibbs to propose full grids.
• After each proposal, reports:
    - does it RESPECT the givens?
    - is the grid VALID (all rows/cols are permutations)?
• Loops until a correct solution is discovered (or you quit).

Requirements
------------
pip install thrml jax jaxlib  # CPU JAX is fine
"""

from __future__ import annotations
import sys
from typing import List, Tuple

import numpy as np
import jax
import jax.numpy as jnp

# THRML imports
from thrml import CategoricalNode, Block, FactorSamplingProgram
from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
from thrml.models.discrete_ebm import (
    SquareCategoricalEBMFactor,
    CategoricalGibbsConditional,
)

# ----- Config -----
N = 3                      # grid is N×N
K = 3                      # digits are 0..K-1 internally (shown as 1..K)
GIVENS = 4                 # how many cells to reveal in the initial puzzle
LAMBDA_EQUAL = 3.0         # penalty for equal digits in a constrained pair
WARMUP = 150               # Gibbs warmup (burn-in)
STEPS_PER_SAMPLE = 150     # steps between recorded samples
SEED = 4242                # RNG seed
MAX_TRIES = 200            # just so the loop can't run forever

rng_np = np.random.default_rng(SEED)


# ----- Utility: rendering & checks -----
def render_puzzle(puz: np.ndarray) -> None:
    """Pretty-print a puzzle where -1 means blank, otherwise 0..K-1 (displayed as +1)."""
    n = puz.shape[0]
    line = "+" + "---+" * n
    print(line)
    for r in range(n):
        cells = []
        for x in list(puz[r]):
            if int(x) == -1:
                cells.append(".")
            else:
                cells.append(str(int(x) + 1))
        print("| " + " | ".join(cells) + " |")
        print(line)


def render_grid(grid: jnp.ndarray) -> None:
    """Pretty-print a full grid 0..K-1 (displayed as +1)."""
    n = grid.shape[0]
    line = "+" + "---+" * n
    print(line)
    for r in range(n):
        row = " | ".join(str(int(x) + 1) for x in list(grid[r]))
        print("| " + row + " |")
        print(line)


def is_partial_valid(puz: np.ndarray) -> bool:
    """Check that each row/col has no duplicates among the filled cells (-1 are ignored)."""
    n = puz.shape[0]
    for r in range(n):
        vals = [int(x) for x in list(puz[r]) if int(x) != -1]
        if len(vals) != len(set(vals)):
            return False
        if any((v < 0 or v >= K) for v in vals):
            return False
    for c in range(n):
        col = [int(x) for x in list(puz[:, c]) if int(x) != -1]
        if len(col) != len(set(col)):
            return False
        if any((v < 0 or v >= K) for v in col):
            return False
    return True


def is_valid_full(grid: jnp.ndarray) -> bool:
    """Full Latin-square validity: every row/col equals {0,1,2}."""
    n = grid.shape[0]
    target = set(range(K))
    for r in range(n):
        if set(map(int, list(grid[r]))) != target:
            return False
    for c in range(n):
        if set(map(int, list(grid[:, c]))) != target:
            return False
    return True


def respects_givens(grid: jnp.ndarray, puz: np.ndarray) -> bool:
    """True if grid matches all revealed cells in the puzzle."""
    return np.all((puz == -1) | (puz == np.array(grid)))


# ----- Build a solvable puzzle -----
def random_latin_solution(n: int = N) -> np.ndarray:
    """Create a random Latin square solution using base (r+c) mod K with random row/col/symbol perms."""
    base = np.fromfunction(lambda r, c: (r + c) % K, (n, n), dtype=int)
    rows = rng_np.permutation(n)
    cols = rng_np.permutation(n)
    syms = rng_np.permutation(K)
    sol = base[rows][:, cols]
    sol = syms[sol]  # remap symbols
    return sol.astype(int)


def make_puzzle_from_solution(sol: np.ndarray, givens: int = GIVENS) -> np.ndarray:
    """Hide all but `givens` cells from a valid solution."""
    n = sol.shape[0]
    puz = np.full_like(sol, -1)
    positions = [(r, c) for r in range(n) for c in range(n)]
    reveal = rng_np.choice(len(positions), size=min(givens, len(positions)), replace=False)
    for idx in reveal:
        r, c = positions[idx]
        puz[r, c] = int(sol[r, c])
    assert is_partial_valid(puz), "Generated puzzle should be consistent by construction."
    return puz


# ----- THRML model -----
def make_pairs_for_rows_and_cols(n: int) -> List[Tuple[int, int]]:
    """All unordered index pairs that share a row or a column in an n×n grid (row-major indexing)."""
    pairs = []
    for r in range(n):
        row = [r * n + c for c in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((row[i], row[j]))
    for c in range(n):
        col = [r * n + c for r in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((col[i], col[j]))
    return pairs


def build_thrml_program(given_mask: np.ndarray):
    """Build program with free vs clamped blocks based on the given-mask."""
    # 1) Nodes: one categorical variable per cell
    nodes = [CategoricalNode() for _ in range(N * N)]

    # 2) Partition nodes into free vs clamped
    flat_mask = given_mask.reshape(-1)
    free_idx = [i for i, g in enumerate(flat_mask) if not g]
    clmp_idx = [i for i, g in enumerate(flat_mask) if g]

    free_blocks = [Block([nodes[i]]) for i in free_idx]
    clamped_blocks = [Block([nodes[i] for i in clmp_idx])] if clmp_idx else []

    gibbs_spec = BlockGibbsSpec(free_blocks, clamped_blocks)

    # 3) Samplers for free blocks (categorical Gibbs)
    samplers = [CategoricalGibbsConditional(n_categories=K) for _ in free_blocks]

    # 4) Pairwise equality penalties for same row/col
    pairs = make_pairs_for_rows_and_cols(N)
    left_nodes = [nodes[i] for (i, _) in pairs]
    right_nodes = [nodes[j] for (_, j) in pairs]
    block_left = Block(left_nodes)
    block_right = Block(right_nodes)

    b = len(pairs)
    weights = jnp.zeros((b, K, K), dtype=jnp.float32)
    diag = jnp.arange(K)
    # penalize equal digits → negative diagonal
    weights = weights.at[:, diag, diag].set(-float(LAMBDA_EQUAL))

    factors = [
        SquareCategoricalEBMFactor(
            node_groups=[block_left, block_right],
            weights=weights,
        )
    ]

    program = FactorSamplingProgram(
        gibbs_spec=gibbs_spec,
        samplers=samplers,
        factors=factors,
        other_interaction_groups=[],
    )

    return nodes, free_idx, clmp_idx, program


def build_initial_states(puzzle: np.ndarray, free_idx: List[int], clmp_idx: List[int], key):
    """Create init_state_free (random) and state_clamp (fixed from puzzle)."""
    # Random init for each singleton free block: shape (1,)
    if free_idx:
        keys = list(jax.random.split(key, len(free_idx)))
        init_state_free = [jax.random.randint(k, shape=(1,), minval=0, maxval=K).astype(jnp.uint8) for k in keys]
    else:
        init_state_free = []

    # Clamp values pulled from puzzle in the SAME order as clmp_idx, shape (n_clamped,)
    if clmp_idx:
        clamped_vals = jnp.array([int(puzzle[i // N, i % N]) for i in clmp_idx], dtype=jnp.uint8)
        state_clamp = [clamped_vals]
    else:
        state_clamp = []

    return init_state_free, state_clamp


# ----- Main loop -----
def main():
    print("\n=== THRML 3×3 Sudoku (Latin-square) — with givens ===\n")

    # 1) Build a solvable puzzle
    solution = random_latin_solution(N)
    puzzle = make_puzzle_from_solution(solution, GIVENS)
    given_mask = (puzzle != -1)

    print("Here's the initial puzzle ('.' = blank):\n")
    render_puzzle(puzzle)
    print(f"\nPartial puzzle valid? {is_partial_valid(puzzle)}")
    input("\n(press Enter to run the THRML solver) ")

    # 2) Construct THRML program with clamped givens
    nodes, free_idx, clmp_idx, program = build_thrml_program(given_mask)

    # 3) RNG & init states
    key = jax.random.key(SEED)
    key, key_init = jax.random.split(key, 2)
    init_state_free, state_clamp = build_initial_states(puzzle, free_idx, clmp_idx, key_init)

    # 4) Sampling schedule
    schedule = SamplingSchedule(
        n_warmup=WARMUP,
        n_samples=1,
        steps_per_sample=STEPS_PER_SAMPLE,
    )

    # 5) Repeated proposals until solved
    tries = 0
    while True:
        tries += 1
        key, k_try = jax.random.split(key)

        # Collect a sample of the WHOLE grid (free+clamped)
        whole_block = Block(nodes)
        samples = sample_states(
            key=k_try,
            program=program,
            schedule=schedule,
            init_state_free=init_state_free,
            state_clamp=state_clamp,
            nodes_to_sample=[whole_block],
        )

        vec = jnp.asarray(samples[0][0], dtype=jnp.uint8)  # (N*N,)
        grid = vec.reshape(N, N)

        print(f"\nProposed solution #{tries}:\n")
        render_grid(grid)
        input("\n(press Enter to test this proposal) ")

        ok_givens = respects_givens(grid, puzzle)
        ok_full = is_valid_full(grid)
        print(f"\nRespects givens? {ok_givens}")
        print(f"Valid full grid? {ok_full}")

        if ok_givens and ok_full:
            print("\n✅ Success — found a valid solution that respects all givens.")
            break

        # Not solved yet → options
        print("\nOptions: [Enter] try again  •  [q] quit  •  [r] re-randomize free init  •  [m] more steps  •  [g] new puzzle")
        choice = input("> ").strip().lower()

        if choice == "q":
            print("\nGoodbye!")
            sys.exit(0)
        elif choice == "r":
            key, sub = jax.random.split(key)
            init_state_free, _ = build_initial_states(puzzle, free_idx, clmp_idx, sub)
            print("\n(Re-randomized the starting free-state.)")
        elif choice == "m":
            steps = int(schedule.steps_per_sample * 2)
            schedule = SamplingSchedule(n_warmup=schedule.n_warmup, n_samples=1, steps_per_sample=steps)
            print(f"\n(Increased steps_per_sample to {steps}.)")
        elif choice == "g":
            # Fresh solvable puzzle
            solution[:] = random_latin_solution(N)
            puzzle[:] = make_puzzle_from_solution(solution, GIVENS)
            given_mask[:] = (puzzle != -1)
            print("\nNew puzzle:\n")
            render_puzzle(puzzle)
            print(f"\nPartial puzzle valid? {is_partial_valid(puzzle)}")

            # Rebuild program (free/clamped sets changed)
            nodes, free_idx, clmp_idx, program = build_thrml_program(given_mask)
            key, sub = jax.random.split(key)
            init_state_free, state_clamp = build_initial_states(puzzle, free_idx, clmp_idx, sub)
        else:
            pass

        if tries >= MAX_TRIES:
            print("\nReached MAX_TRIES without solving. Try [r] or [m], or press 'g' for a new puzzle.")
            break


if __name__ == "__main__":
    main()
