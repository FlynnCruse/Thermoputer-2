#!/usr/bin/env python3
"""
Enumerate all 92 8-Queens solutions by THRML sampling (console-only).

Model:
  - Variables: 8 rows → one categorical node each with 8 states (columns 0..7).
  - Pairwise factors between every pair of rows i<j:
        * penalty_col  on same column: col_i == col_j
        * penalty_diag on diagonals:   |col_i - col_j| == |i - j|
  - No clamping (blank board).
  - BlockGibbsSpec: graph is complete (K8), so blocks are singletons (one row at a time).

Behavior:
  - Repeats: sample until one valid 8-Queens placement is found; record it; print it.
  - Stops when all 92 unique placements (standard count, symmetries included) are collected.
  - Only waits for user input at the very end.

Usage:
  python thrml_8queens_enumerator.py [--ascii|--unicode]

Notes:
  - This demo intentionally re-randomizes the sampler for each discovered solution
    to probe the stochasticity/noise of the sampling process.
"""

import sys
import os
import time
import random
from typing import List, Tuple, Set

# ---- Soft dependency check ---------------------------------------------------
try:
    import jax
    import jax.numpy as jnp
    from thrml.block_management import Block
    from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
    from thrml.pgm import CategoricalNode
    from thrml.models.discrete_ebm import CategoricalEBMFactor, CategoricalGibbsConditional
    from thrml.factor import FactorSamplingProgram
except Exception as e:
    print("This script requires the THRML library (and JAX).")
    print("Install with:  pip install thrml")
    print("Original import error:", repr(e))
    sys.exit(1)

# ----------------------------- CLI & console ---------------------------------
def guess_ascii_mode() -> bool:
    if "--ascii" in sys.argv:
        return True
    if "--unicode" in sys.argv:
        return False
    # Classic Windows console tends to be safer with ASCII
    if os.name == "nt" and not os.environ.get("WT_SESSION"):
        return True
    return False

ASCII_MODE = guess_ascii_mode()

def make_charset(ascii_mode: bool):
    if ascii_mode:
        return {"TH": "=", "TV": "|", "TL": "+", "TR": "+", "BL": "+", "BR": "+", "V": "|"}
    else:
        return {"TH": "═", "TV": "║", "TL": "╔", "TR": "╗", "BL": "╚", "BR": "╝", "V": "║"}

CS = make_charset(ASCII_MODE)

def print_board(solution: Tuple[int, ...], title: str = "", footer: str = ""):
    """Pretty print an 8x8 board; solution[r] = column index of queen in row r."""
    if title:
        print(title)
    # inside width: " " + " ".join(8 symbols) + " " = 1 + 15 + 1 = 17
    w = 17
    print(CS["TL"] + CS["TH"] * w + CS["TR"])
    for r in range(8):
        row = []
        qc = solution[r]
        for c in range(8):
            row.append("Q" if c == qc else ".")
        print(CS["TV"] + " " + " ".join(row) + " " + CS["TV"])
    print(CS["BL"] + CS["TH"] * w + CS["BR"])
    if footer:
        print(footer)

# ------------------------- 8-Queens utilities --------------------------------
N = 8

def is_valid_solution(sol: Tuple[int, ...]) -> bool:
    """Check: one queen per row; all columns distinct; no diagonal attacks."""
    if len(sol) != N:
        return False
    if not all(0 <= c < N for c in sol):
        return False
    if len(set(sol)) != N:  # duplicate columns
        return False
    # diagonals
    for i in range(N):
        for j in range(i + 1, N):
            if abs(sol[i] - sol[j]) == abs(i - j):
                return False
    return True

# --------------------------- THRML model build --------------------------------
def prng_key(seed: int):
    """Compatibility for different JAX versions."""
    return jax.random.key(seed) if hasattr(jax.random, "key") else jax.random.PRNGKey(seed)

def build_8q_thrml(penalty_col: float = -4.2, penalty_diag: float = -4.2):
    """
    Build a THRML FactorSamplingProgram for 8-Queens using pairwise categorical EBMs.

    Variables:
      x_r ∈ {0..7}, r=0..7 (column index of the queen in row r)

    For each pair (i, j), i<j:
      W_ij[c_i, c_j] += penalty_col  if c_i == c_j          (same column)
      W_ij[c_i, c_j] += penalty_diag if c_j == c_i + |i-j|  (down-right diagonal)
      W_ij[c_i, c_j] += penalty_diag if c_j == c_i - |i-j|  (down-left diagonal)

    Negative penalties prefer non-attacking assignments.
    """
    nodes = [CategoricalNode() for _ in range(N)]
    edges = [(i, j) for i in range(N) for j in range(i + 1, N)]
    u_nodes = [nodes[i] for (i, j) in edges]
    v_nodes = [nodes[j] for (i, j) in edges]

    # Build weight tensor: (E, 8, 8)
    import numpy as np
    E = len(edges)
    W = np.zeros((E, N, N), dtype=np.float32)
    for e_idx, (i, j) in enumerate(edges):
        d = j - i  # >0
        # same-column penalty (diagonal of the matrix)
        for c in range(N):
            W[e_idx, c, c] += penalty_col
        # diagonal attack penalties
        for c in range(N):
            c_plus = c + d
            c_minus = c - d
            if 0 <= c_plus < N:
                W[e_idx, c, c_plus] += penalty_diag
            if 0 <= c_minus < N:
                W[e_idx, c, c_minus] += penalty_diag

    weights = jnp.array(W, dtype=jnp.float32)
    pairwise = CategoricalEBMFactor([Block(u_nodes), Block(v_nodes)], weights)

    # Complete graph ⇒ no two rows are independent ⇒ blocks are singletons.
    free_blocks = [Block([n]) for n in nodes]
    clamped_blocks = []

    gibbs_spec = BlockGibbsSpec(free_blocks, clamped_blocks)
    sampler = CategoricalGibbsConditional(N)
    samplers = [sampler for _ in free_blocks]

    program = FactorSamplingProgram(
        gibbs_spec,
        samplers,
        [pairwise],
        []
    )

    # We'll request readout of all row variables together for scoring.
    nodes_to_sample = [Block(nodes)]
    return program, nodes_to_sample

def sample_one_solution(program, nodes_to_sample,
                        steps_per_sample: int = 12,
                        samples_per_iter: int = 1024,
                        max_tries: int = 1000):
    """
    Keep sampling until we find ONE valid 8-Queens placement.
    Returns (solution_tuple, attempts_taken, batches_taken).
    """
    attempts = 0
    batches = 0
    schedule = SamplingSchedule(n_warmup=0, n_samples=samples_per_iter, steps_per_sample=steps_per_sample)

    while True:
        batches += 1
        # fresh random init for each row to promote variety
        init_state_free = [jnp.array([random.randint(0, N-1)], dtype=jnp.uint8) for _ in range(N)]
        key = prng_key(random.randint(0, 10**9))

        samples_list = sample_states(
            key,
            program,
            schedule,
            init_state_free,
            [],               # no clamped blocks
            nodes_to_sample
        )
        samples = samples_list[0]  # (samples_per_iter, 8)

        for i in range(samples.shape[0]):
            attempts += 1
            sol = tuple(int(x) for x in samples[i].tolist())
            if is_valid_solution(sol):
                return sol, attempts, batches

        if attempts >= max_tries * samples_per_iter:
            # Escalate a little by continuing; caller can also raise steps/samples if desired.
            attempts = 0  # reset and keep going

# --------------------------------- Main --------------------------------------
def main():
    random.seed(int(time.time()))
    print("THRML 8-Queens Enumerator (console)")
    print("Mode:", "ASCII" if ASCII_MODE else "Unicode")

    # Build the THRML model once.
    penalty_col = -4.2
    penalty_diag = -4.2
    program, nodes_to_sample = build_8q_thrml(penalty_col=penalty_col, penalty_diag=penalty_diag)

    unique: Set[Tuple[int, ...]] = set()
    duplicates = 0
    iterations = 0  # solutions found (unique or duplicate)
    start = time.time()

    TARGET = 92
    print(f"\nSearching until all {TARGET} unique solutions are found...\n")

    try:
        while len(unique) < TARGET:
            iterations += 1

            # Sample a single valid solution (fresh random init each time).
            sol, attempts, batches = sample_one_solution(
                program,
                nodes_to_sample,
                steps_per_sample=12,
                samples_per_iter=1024,
            )

            # Record & report
            is_new = sol not in unique
            if is_new:
                unique.add(sol)

            # Display
            header = (f"Iteration {iterations} | "
                      f"{'UNIQUE' if is_new else 'duplicate'} "
                      f"| unique={len(unique)}/{TARGET} "
                      f"| attempts={attempts} samples | batches={batches}")
            print_board(sol, title=header)

            if not is_valid_solution(sol):
                print("Validation: FAIL (this should not happen).")
            else:
                print("Validation: PASS")

            if not is_new:
                duplicates += 1

        # Done!
        elapsed = time.time() - start
        print("\n🎉 All 92 unique solutions have been discovered.")
        print(f"Summary: iterations={iterations} (solutions produced), duplicates={duplicates}, time={elapsed:.2f}s")
        print("Press Enter to exit.")
        input()

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        if unique:
            print(f"Collected {len(unique)} unique solutions before interrupt.")
        return

if __name__ == "__main__":
    main()
