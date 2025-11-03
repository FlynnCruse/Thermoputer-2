#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
THRML 3×3 Sudoku (Latin-square) toy solver — terminal only.

What it does
------------
- Builds a 3×3 Latin-square model (digits 1..3) as a categorical EBM.
- Penalizes equal digits for any pair of cells that share a row or column.
- Runs categorical Gibbs sampling with THRML to propose solutions.
- Prints an initial random grid, then each proposed grid, pausing for Enter.
- Stops when a valid grid (no duplicates in any row/column) is found.

Requirements
------------
pip install thrml jax jaxlib  # (CPU JAX is fine)
"""

from __future__ import annotations
import sys
from itertools import combinations
from typing import List, Tuple

import jax
import jax.numpy as jnp

# THRML imports (API names per docs)
# - Nodes/blocks/schedule/sampling:
from thrml import CategoricalNode, Block, FactorSamplingProgram
from thrml.models import SquareCategoricalEBMFactor, CategoricalGibbsConditional

from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
# - Discrete EBM utilities:
from thrml.models.discrete_ebm import (
    SquareCategoricalEBMFactor,
    CategoricalGibbsConditional,
)


# ----- Config -----
N = 3                      # grid is N×N
K = 3                      # digits 1..K
LAMBDA_EQUAL = 3.0         # penalty (negative on diagonal in weights)
WARMUP = 150               # Gibbs warmup steps (burn-in)
STEPS_PER_SAMPLE = 150     # steps between recorded samples
SEED = 4242                # RNG seed for reproducibility
MAX_TRIES = 200            # hard cap so you can bail gracefully


# ----- Helpers -----
def make_pairs_for_rows_and_cols(n: int) -> List[Tuple[int, int]]:
    """Return all (i, j) index pairs that share a row or column in an n×n grid.
    Indexing is row-major: idx = r*n + c.
    """
    pairs = []
    # rows
    for r in range(n):
        row = [r * n + c for c in range(n)]
        pairs.extend(list(combinations(row, 2)))
    # cols
    for c in range(n):
        col = [r * n + c for r in range(n)]
        pairs.extend(list(combinations(col, 2)))
    return pairs


#def render_grid(grid: jnp.ndarray) -> None:
#    """Pretty-print a tiny grid (3×3 here) to the console."""
#    n = grid.shape[0]
#    line = "+" + "---+" * n
#    print(line)
#    for r in range(n):
#        row = " | ".join(str(int(x)) for x in list(grid[r]))
#        print("| " + row + " |")
#        print(line)


def render_grid(grid: jnp.ndarray) -> None:
    n = grid.shape[0]
    line = "+" + "---+" * n
    print(line)
    for r in range(n):
        row = " | ".join(str(int(x) + 1) for x in list(grid[r]))  # +1 here
        print("| " + row + " |")
        print(line)



#def is_valid_grid(grid: jnp.ndarray) -> bool:
#    """Check Latin-square constraints: each row/col contains digits 1..K exactly once."""
#    n = grid.shape[0]
#    target = set(range(1, K + 1))
#    # rows
#    for r in range(n):
#        if set(map(int, list(grid[r]))) != target:
#           return False
#   # cols
#   for c in range(n):
#        if set(map(int, list(grid[:, c]))) != target:
#            return False
#    return True


def is_valid_grid(grid: jnp.ndarray) -> bool:
    n = grid.shape[0]
    target = set(range(K))  # {0,1,2}
    for r in range(n):
        if set(map(int, list(grid[r]))) != target:
            return False
    for c in range(n):
        if set(map(int, list(grid[:, c]))) != target:
            return False
    return True




def random_categorical_init_keys(key, n_blocks: int) -> List[jax.random.KeyArray]:
    """Split a key into per-block keys."""
    return list(jax.random.split(key, n_blocks))


#def random_categorical_block_state(key, block_len: int) -> jnp.ndarray:
#    """One block state (uint8) with values in 1..K, shape (block_len,)."""
#    x = jax.random.randint(key, shape=(block_len,), minval=1, maxval=K + 1)
#    return x.astype(jnp.uint8)


def random_categorical_block_state(key, block_len: int) -> jnp.ndarray:
    x = jax.random.randint(key, shape=(block_len,), minval=0, maxval=K)  # 0..K-1
    return x.astype(jnp.uint8)



def build_thrml_program():
    """Construct the THRML FactorSamplingProgram for the 3×3 Latin-square."""
    # 1) Nodes: one categorical variable per cell, row-major
    nodes = [CategoricalNode() for _ in range(N * N)]

    # 2) Free blocks: simplest is singleton blocks (one node per block)
    free_blocks = [Block([node]) for node in nodes]
    gibbs_spec = BlockGibbsSpec(free_blocks, clamped_blocks=[])

    # 3) Categorical Gibbs sampler per free block
    samplers = [CategoricalGibbsConditional(n_categories=K) for _ in free_blocks]

    # 4) Build pairwise categorical factors that penalize equality in rows/cols
    pairs = make_pairs_for_rows_and_cols(N)
    left_nodes = [nodes[i] for (i, _) in pairs]
    right_nodes = [nodes[j] for (_, j) in pairs]
    block_left = Block(left_nodes)
    block_right = Block(right_nodes)

    # Weights: shape [b, K, K]; set negative diagonal to penalize equal digits.
    b = len(pairs)
    weights = jnp.zeros((b, K, K), dtype=jnp.float32)
    diag_idx = jnp.arange(K)
    # For every pair in the batch, apply the same diagonal penalty
    weights = weights.at[:, diag_idx, diag_idx].set(-float(LAMBDA_EQUAL))

    factors = [
        SquareCategoricalEBMFactor(
            node_groups=[block_left, block_right],
            weights=weights,
        )
    ]

    # 5) THRML program: compile factors to interactions and wire samplers
    program = FactorSamplingProgram(
        gibbs_spec=gibbs_spec,
        samplers=samplers,
        factors=factors,
        other_interaction_groups=[],
    )

    return nodes, free_blocks, program


def flatten_block_state(state_blocks: List[jnp.ndarray]) -> jnp.ndarray:
    """Concatenate singleton-block states into a (N*N,) vector (uint8)."""
    return jnp.concatenate([jnp.asarray(s, dtype=jnp.uint8).reshape(-1) for s in state_blocks], axis=0)


def main():
    print("\n=== THRML 3×3 Sudoku (Latin-square) — terminal only ===\n")

    # Build program
    nodes, free_blocks, program = build_thrml_program()

    # RNG & init
    key = jax.random.key(SEED)
    key_init, key_run = jax.random.split(key, 2)

    # Random initial block state (values in 1..K, dtype uint8)
    init_keys = random_categorical_init_keys(key_init, len(free_blocks))
    init_state = [random_categorical_block_state(k, block_len=len(b.nodes)) for k, b in zip(init_keys, free_blocks)]

    # Show initial random grid
    init_vec = flatten_block_state(init_state)
    init_grid = init_vec.reshape(N, N)
    print("Here's the initial random grid:\n")
    render_grid(init_grid)
    input("\n(press Enter to run the THRML solver) ")

    # Define sampling schedule (tune as you wish)
    schedule = SamplingSchedule(
        n_warmup=WARMUP,
        n_samples=1,            # record one sample per try
        steps_per_sample=STEPS_PER_SAMPLE,
    )

    tries = 0
    while True:
        tries += 1

        # Fresh sample each try (advance RNG)
        key_run, k_try = jax.random.split(key_run)

        # Ask THRML for one sample of the whole grid (global Block(nodes))
        whole_block = Block(nodes)  # tells sample_states which nodes to collect
        samples = sample_states(
            key=k_try,
            program=program,
            schedule=schedule,
            init_state_free=init_state,
            state_clamp=[],
            nodes_to_sample=[whole_block],
        )

        # samples[0] has shape (n_samples, N*N). We asked for n_samples=1.
        vec = jnp.asarray(samples[0][0], dtype=jnp.uint8)
        grid = vec.reshape(N, N)

        print(f"\nProposed solution #{tries}:\n")
        render_grid(grid)
        input("\n(press Enter to test this proposal) ")

        if is_valid_grid(grid):
            print("\n✅ Success — that grid satisfies all row/column constraints.")
            break

        # Not valid: give user the option to continue or quit
        print("\nNot yet (duplicates remain in some row/column).")
        print("Options: [Enter] try again  •  [q] quit  •  [r] re-randomize start  •  [m] more steps")
        choice = input("> ").strip().lower()

        if choice == "q":
            print("\nGoodbye!")
            sys.exit(0)
        elif choice == "r":
            # New random starting state can help mixing
            key_init, sub = jax.random.split(key_init)
            init_keys = random_categorical_init_keys(sub, len(free_blocks))
            init_state = [random_categorical_block_state(k, block_len=len(b.nodes)) for k, b in zip(init_keys, free_blocks)]
            print("\n(Re-randomized the starting grid.)")
        elif choice == "m":
            # Increase mixing between samples
            new_steps = int(schedule.steps_per_sample * 2)
            schedule = SamplingSchedule(n_warmup=schedule.n_warmup, n_samples=1, steps_per_sample=new_steps)
            print(f"\n(Increased steps_per_sample to {new_steps}.)")
        else:
            # Default: keep going with the same schedule and start state
            pass

        if tries >= MAX_TRIES:
            print("\nReached MAX_TRIES without finding a valid grid. Try [r] or [m] next time.")
            break


if __name__ == "__main__":
    main()
