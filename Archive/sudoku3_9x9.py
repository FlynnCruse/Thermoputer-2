#!/usr/bin/env python3
"""
THRML Sudoku (console/terminal, no GUI)

Steps:
1) Generate a random Sudoku puzzle (9x9 with 3x3 boxes).
2) Show puzzle and wait for Enter.
3) Main loop:
   3a) Use THRML to sample candidate solutions.
   3b) Validate the best candidate.
   3c) Show progress and await feedback (Enter to continue; q to quit).
   3d) If solved, declare success and await input; then exit.
4) After success, print the final solution and await input.

Dependencies:
    pip install thrml
(THRML requires Python 3.10+ and JAX; pip will handle CPU JAX by default.)

References:
- THRML GitHub README (install, quick example)
- THRML docs (CategoricalEBMFactor, CategoricalGibbsConditional, BlockGibbsSpec, sample_states)
"""

import sys
import random
import time
from typing import List, Tuple

# ---- Soft dependency check and friendly hint --------------------------------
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
    print("Install with:")
    print("    pip install thrml")
    print("Then run again. Original import error:")
    print("   ", repr(e))
    sys.exit(1)

# -------------------------- Sudoku utilities ---------------------------------

N = 9
DIGITS = list(range(1, N+1))

def pattern(r, c):
    """Base Latin Sudoku pattern that yields a complete valid grid."""
    return (3*(r % 3) + r // 3 + c) % N

def shuffled(s):
    s = list(s)
    random.shuffle(s)
    return s

def generate_full_solution() -> List[List[int]]:
    """Generate a full valid Sudoku solution using a structured shuffle."""
    # Shuffle rows, cols, and digits by bands/stacks
    r_base = range(3)
    rows  = [g*3 + r for g in shuffled(r_base) for r in shuffled(r_base)]
    cols  = [g*3 + c for g in shuffled(r_base) for c in shuffled(r_base)]
    nums  = shuffled(DIGITS)
    # Build board via pattern
    board = [[nums[pattern(r, c)] for c in cols] for r in rows]
    return board

def remove_cells(board: List[List[int]], holes: int = 50) -> List[List[int]]:
    """Create a puzzle by removing 'holes' cells from a full solution."""
    puzzle = [row[:] for row in board]
    coords = [(r, c) for r in range(N) for c in range(N)]
    random.shuffle(coords)
    for k in range(min(holes, N*N)):
        r, c = coords[k]
        puzzle[r][c] = 0
    return puzzle

def row_vals(board, r):
    return [board[r][c] for c in range(N) if board[r][c] != 0]

def col_vals(board, c):
    return [board[r][c] for r in range(N) if board[r][c] != 0]

def box_vals(board, br, bc):
    vals = []
    for r in range(br*3, br*3+3):
        for c in range(bc*3, bc*3+3):
            if board[r][c] != 0:
                vals.append(board[r][c])
    return vals

def count_conflicts(board: List[List[int]]) -> int:
    """Count duplicates across rows, cols, and boxes (0 means solved)."""
    conflicts = 0
    # rows
    for r in range(N):
        vals = [v for v in board[r] if v != 0]
        conflicts += sum(max(0, vals.count(d)-1) for d in set(vals))
    # cols
    for c in range(N):
        vals = [board[r][c] for r in range(N) if board[r][c] != 0]
        conflicts += sum(max(0, vals.count(d)-1) for d in set(vals))
    # boxes
    for br in range(3):
        for bc in range(3):
            vals = box_vals(board, br, bc)
            conflicts += sum(max(0, vals.count(d)-1) for d in set(vals))
    return conflicts

def is_complete_and_valid(board: List[List[int]]) -> bool:
    """Check full Sudoku validity (each row/col/box contains 1..9 exactly once)."""
    # completeness
    if any(0 in row for row in board):
        return False
    # rows/cols
    for r in range(N):
        if sorted(board[r]) != DIGITS:
            return False
    for c in range(N):
        if sorted([board[r][c] for r in range(N)]) != DIGITS:
            return False
    # boxes
    for br in range(3):
        for bc in range(3):
            vals = [board[r][c]
                    for r in range(br*3, br*3+3)
                    for c in range(bc*3, bc*3+3)]
            if sorted(vals) != DIGITS:
                return False
    return True

# --------------------------- Pretty printing ---------------------------------

HLINE_THIN  = "─"
VLINE_THIN  = "│"
CROSS_THIN  = "┼"
HLINE_THICK = "═"
VLINE_THICK = "║"
TL_THICK    = "╔"; TR_THICK = "╗"; BL_THICK = "╚"; BR_THICK = "╝"
T_THICK     = "╦"; B_THICK  = "╩"; L_THICK  = "╠"; R_THICK = "╣"

def print_board(board: List[List[int]], title: str = "", footer: str = ""):
    def cell_str(v):
        return str(v) if v != 0 else "."
    if title:
        print(title)
    # top border
    print(TL_THICK + (HLINE_THICK*11 + T_THICK)*2 + HLINE_THICK*11 + TR_THICK)
    for r in range(N):
        row_chunks = []
        for c in range(N):
            row_chunks.append(cell_str(board[r][c]))
        # group into 3 blocks
        line = (
            VLINE_THICK + " " + " ".join(row_chunks[0:3]) + " " +
            VLINE_THIN  + " " + " ".join(row_chunks[3:6]) + " " +
            VLINE_THIN  + " " + " ".join(row_chunks[6:9]) + " " +
            VLINE_THICK
        )
        print(line)
        if r in (2,5):
            # mid thick separator
            print(L_THICK + (HLINE_THICK*11 + CROSS_THIN)*2 + HLINE_THICK*11 + R_THICK)
    # bottom border
    print(BL_THICK + (HLINE_THICK*11 + B_THICK)*2 + HLINE_THICK*11 + BR_THICK)
    if footer:
        print(footer)

# ------------------------------ THRML model ----------------------------------

def build_sudoku_thrml_program(puzzle: List[List[int]],
                               same_value_penalty: float = -3.5):
    """
    Build a THRML FactorSamplingProgram for Sudoku.
    - Each cell is a CategoricalNode with 9 categories (0..8 internally).
    - Pairwise factors penalize equality for any cells sharing row/col/box.
    - Given clues are clamped in a clamped block.
    Returns:
        program, free_nodes, clamped_nodes, free_indices, clamp_state, init_state_free
    """
    # 1) Nodes
    nodes = [CategoricalNode() for _ in range(N*N)]

    def idx(r, c): return r*N + c

    # 2) Identify givens and free positions
    clamped_nodes = []
    clamped_values = []
    free_nodes = []
    free_indices = []  # index (0..80) for each free node

    for r in range(N):
        for c in range(N):
            v = puzzle[r][c]
            node = nodes[idx(r,c)]
            if v != 0:
                clamped_nodes.append(node)
                clamped_values.append(v - 1)  # internal 0..8
            else:
                free_nodes.append(node)
                free_indices.append(idx(r,c))

    # 3) Build all edges (unordered pairs) for row/col/box constraints
    edges = set()
    # rows
    for r in range(N):
        for c1 in range(N):
            for c2 in range(c1+1, N):
                edges.add((idx(r,c1), idx(r,c2)))
    # cols
    for c in range(N):
        for r1 in range(N):
            for r2 in range(r1+1, N):
                edges.add((idx(r1,c), idx(r2,c)))
    # boxes
    for br in range(3):
        for bc in range(3):
            cells = [(r, c)
                     for r in range(br*3, br*3+3)
                     for c in range(bc*3, bc*3+3)]
            for i in range(len(cells)):
                for j in range(i+1, len(cells)):
                    r1,c1 = cells[i]; r2,c2 = cells[j]
                    edges.add((idx(r1,c1), idx(r2,c2)))

    edges = sorted(edges)
    # 4) Batch factor over all edges using two node groups (u, v)
    u_nodes = [nodes[i] for (i, j) in edges]
    v_nodes = [nodes[j] for (i, j) in edges]

    # Weight matrix: negative diagonal (penalize equal), zero off-diagonal
    # The conditional sampler uses Softmax(theta), adding W[:, neighbor_state].
    # Negative diag discourages matching states.
    identity = jnp.eye(N, dtype=jnp.float32)
    weights = (same_value_penalty) * jnp.broadcast_to(identity, (len(u_nodes), N, N))

    pairwise_factor = CategoricalEBMFactor([Block(u_nodes), Block(v_nodes)], weights)

    # 5) Gibbs spec: one free node per block (safe even though graph not bipartite)
    free_blocks = [Block([n]) for n in free_nodes]
    clamped_blocks = [Block(clamped_nodes)] if clamped_nodes else []

    gibbs_spec = BlockGibbsSpec(free_blocks, clamped_blocks)

    # 6) One categorical Gibbs conditional per free block
    sampler = CategoricalGibbsConditional(N)
    samplers = [sampler for _ in free_blocks]

    # 7) Compile factor program
    program = FactorSamplingProgram(
        gibbs_spec,
        samplers,
        [pairwise_factor],  # factors
        []                  # other interactions
    )

    # 8) Initial states
    #    Free blocks: random 0..8; Clamped: fixed given digits.
    init_state_free = [
        jnp.array([random.randint(0, N-1)], dtype=jnp.uint8)
        for _ in free_blocks
    ]
    state_clamp = []
    if clamped_blocks:
        state_clamp = [jnp.array(clamped_values, dtype=jnp.uint8)]

    return program, free_nodes, clamped_nodes, free_indices, state_clamp, init_state_free

def compose_board_from_free(puzzle: List[List[int]],
                            free_indices: List[int],
                            free_values_0to8: jnp.ndarray) -> List[List[int]]:
    """Fill a copy of puzzle with sampled free values (+1 mapped) in free_indices order."""
    out = [row[:] for row in puzzle]
    # free_values_0to8 is shape (n_free,)
    for pos, grid_index in enumerate(free_indices):
        r = grid_index // N
        c = grid_index %  N
        out[r][c] = int(free_values_0to8[pos]) + 1
    return out

# ----------------------------- Main loop -------------------------------------

def main():
    random.seed(int(time.time()))
    print("THRML Sudoku (console)")
    print("Generating a random Sudoku puzzle...")

    # 1) Build a random puzzle (holes ~ 50 by default)
    solution = generate_full_solution()
    holes = random.randint(46, 56)
    puzzle = remove_cells(solution, holes=holes)

    print_board(puzzle, title="\nGenerated puzzle ('.' are blanks):")
    input("Press Enter to start THRML sampling...")

    # 2) Build THRML program
    same_val_penalty = -3.5  # more negative -> stronger push to differ
    program, free_nodes, clamped_nodes, free_indices, state_clamp, init_state_free = \
        build_sudoku_thrml_program(puzzle, same_value_penalty=same_val_penalty)

    # 3) Sampling schedule (tuneable)
    #    We'll collect multiple samples per iteration, then keep the best.
    steps_per_sample = 6
    samples_per_iter = 200
    warmup = 0
    schedule = SamplingSchedule(n_warmup=warmup, n_samples=samples_per_iter, steps_per_sample=steps_per_sample)

    # We'll request states for one big block containing all free nodes (for convenience of evaluation).
    nodes_to_sample = [Block(free_nodes)]

    iter_count = 0
    best_overall_conflicts = None

    while True:
        iter_count += 1
        # 3a) Use THRML to attempt to find a solution
        key = jax.random.key(random.randint(0, 10**9))
        # Returns a list parallel to nodes_to_sample; we asked for one block.
        samples_list = sample_states(
            key,
            program,
            schedule,
            init_state_free,
            state_clamp,
            nodes_to_sample
        )
        # samples: shape (samples_per_iter, n_free)
        samples = samples_list[0]

        # 3b) Evaluate each sample, keep the best
        best_idx = None
        best_conflicts = None
        best_board = None
        for i in range(samples.shape[0]):
            candidate = compose_board_from_free(puzzle, free_indices, samples[i])
            conf = count_conflicts(candidate)
            if (best_conflicts is None) or (conf < best_conflicts):
                best_conflicts = conf
                best_idx = i
                best_board = candidate
                if conf == 0:
                    break  # can't beat zero

        # Prepare next init state from the best sample to keep improving
        best_free_vals = samples[best_idx]
        init_state_free = [jnp.array([int(best_free_vals[k])], dtype=jnp.uint8) for k in range(len(free_nodes))]

        if (best_overall_conflicts is None) or (best_conflicts < best_overall_conflicts):
            best_overall_conflicts = best_conflicts

        # 3c) Show the user (await feedback)
        hdr = f"\nIteration {iter_count}  |  best conflicts this round: {best_conflicts}  |  overall best: {best_overall_conflicts}"
        ftr = "Enter=continue,  q=quit,  r=restart puzzle,  s=stats"
        print_board(best_board, title=hdr, footer=ftr)
        if best_conflicts == 0 and is_complete_and_valid(best_board):
            # 3d) Succeeded
            print("\n✅ Success: a valid Sudoku solution was found!")
            input("Press Enter to show the final solution...")
            print_board(best_board, title="Final solution:")
            input("Press Enter to exit.")
            return

        cmd = input("> ").strip().lower()
        if cmd == "q":
            print("Exiting. Goodbye.")
            return
        elif cmd == "r":
            # restart with a fresh puzzle
            print("Restarting with a new random puzzle...")
            solution = generate_full_solution()
            holes = random.randint(46, 56)
            puzzle = remove_cells(solution, holes=holes)
            print_board(puzzle, title="\nGenerated puzzle ('.' are blanks):")
            input("Press Enter to start THRML sampling...")

            program, free_nodes, clamped_nodes, free_indices, state_clamp, init_state_free = \
                build_sudoku_thrml_program(puzzle, same_value_penalty=same_val_penalty)
            iter_count = 0
            best_overall_conflicts = None
            continue
        elif cmd == "s":
            print(f"Stats: free cells={len(free_nodes)}, clamped={len(clamped_nodes)}, "
                  f"samples/iter={samples_per_iter}, steps/sample={steps_per_sample}, penalty(diag)={same_val_penalty}")
            input("Press Enter to continue...")
        else:
            # continue
            pass

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Bye.")
