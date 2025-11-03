#!/usr/bin/env python3
"""
THRML Sudoku (console/terminal, no GUI)

What’s new vs previous version:
- Fixed box-drawing widths (no stray bars on the right).
- ASCII fallback (auto on classic Windows; override with --ascii/--unicode).
- Deterministic validator + (optional) exact solver for proof/uniqueness.

Usage:
  python thrml_sudoku.py [--ascii|--unicode] [--prove] [--unique]

Dependencies:
  pip install thrml
"""

import sys
import os
import random
import time
from typing import List, Tuple, Optional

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

# -------------------------- CLI switches -------------------------------------

PROVE = ("--prove" in sys.argv)     # run exact solver on success
UNIQ  = ("--unique" in sys.argv)    # also check uniqueness (implies --prove)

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
if UNIQ:
    PROVE = True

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
    r_base = range(3)
    rows  = [g*3 + r for g in shuffled(r_base) for r in shuffled(r_base)]
    cols  = [g*3 + c for g in shuffled(r_base) for c in shuffled(r_base)]
    nums  = shuffled(DIGITS)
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
            vals = [board[r][c]
                    for r in range(br*3, br*3+3)
                    for c in range(bc*3, bc*3+3)
                    if board[r][c] != 0]
            conflicts += sum(max(0, vals.count(d)-1) for d in set(vals))
    return conflicts

def is_complete_and_valid(board: List[List[int]]) -> bool:
    """Check full Sudoku validity (each row/col/box contains 1..9 exactly once)."""
    if any(0 in row for row in board):
        return False
    for r in range(N):
        if sorted(board[r]) != DIGITS:
            return False
    for c in range(N):
        if sorted([board[r][c] for r in range(N)]) != DIGITS:
            return False
    for br in range(3):
        for bc in range(3):
            vals = [board[r][c]
                    for r in range(br*3, br*3+3)
                    for c in range(bc*3, bc*3+3)]
            if sorted(vals) != DIGITS:
                return False
    return True

# -------- Deterministic validator + exact solver (for proof / uniqueness) ----

def validate_solution(puzzle: List[List[int]], cand: List[List[int]],
                      prove: bool = False, unique: bool = False,
                      max_solutions: int = 2) -> dict:
    """
    Validates 'cand' against 'puzzle':
      - All givens are preserved
      - Rows/cols/boxes contain 1..9 exactly once (no zeros)
      - (optional) Prove: run exact backtracking on the puzzle, ensure solvable
      - (optional) Uniqueness: count up to max_solutions to detect >1
    Returns a dict with booleans and counts.
    """
    out = {
        "clues_preserved": True,
        "structure_ok": True,
        "complete_1to9": True,
        "is_valid": True,
        "proved_solvable": None,
        "num_solutions": None,
        "unique": None,
        "errors": [],
    }

    # Check shape / values
    if len(cand) != 9 or any(len(row) != 9 for row in cand):
        out["is_valid"] = False
        out["structure_ok"] = False
        out["errors"].append("Grid is not 9x9.")
        return out
    for r in range(9):
        for c in range(9):
            v = cand[r][c]
            if not (1 <= v <= 9):
                out["complete_1to9"] = False
                out["is_valid"] = False
                out["errors"].append(f"Cell ({r+1},{c+1}) has non-digit {v}.")

    # Givens preserved
    for r in range(9):
        for c in range(9):
            if puzzle[r][c] != 0 and cand[r][c] != puzzle[r][c]:
                out["clues_preserved"] = False
                out["is_valid"] = False
                out["errors"].append(
                    f"Given at ({r+1},{c+1}) was {puzzle[r][c]}, candidate has {cand[r][c]}"
                )

    # Row/Col/Box checks
    if out["is_valid"]:
        for r in range(9):
            if sorted(cand[r]) != DIGITS:
                out["structure_ok"] = False
                out["is_valid"] = False
                out["errors"].append(f"Row {r+1} is not 1..9 exactly once.")
        for c in range(9):
            if sorted([cand[r][c] for r in range(9)]) != DIGITS:
                out["structure_ok"] = False
                out["is_valid"] = False
                out["errors"].append(f"Column {c+1} is not 1..9 exactly once.")
        for br in range(3):
            for bc in range(3):
                vals = [cand[r][c]
                        for r in range(br*3, br*3+3)
                        for c in range(bc*3, bc*3+3)]
                if sorted(vals) != DIGITS:
                    out["structure_ok"] = False
                    out["is_valid"] = False
                    out["errors"].append(f"Box ({br+1},{bc+1}) is not 1..9 exactly once.")

    if not prove and not unique:
        return out

    # ---- Exact solver for proof / uniqueness
    base = [row[:] for row in puzzle]  # start from puzzle, not candidate

    rows = [set() for _ in range(9)]
    cols = [set() for _ in range(9)]
    boxs = [set() for _ in range(9)]

    empties = []
    for r in range(9):
        for c in range(9):
            v = base[r][c]
            if v:
                rows[r].add(v); cols[c].add(v); boxs[(r//3)*3 + (c//3)].add(v)
            else:
                empties.append((r, c))

    def candidates(r, c):
        b = (r//3)*3 + (c//3)
        used = rows[r] | cols[c] | boxs[b]
        return [d for d in DIGITS if d not in used]

    # Heuristic: always pick the empty with the fewest candidates
    def pick_min_index(spaces):
        best_i, best_len = None, 10
        for i, (r, c) in enumerate(spaces):
            k = len(candidates(r, c))
            if k < best_len:
                best_i, best_len = i, k
                if k == 0:
                    return i, 0
        return best_i, best_len

    solutions = []
    max_to_find = (2 if unique else 1)

    def backtrack(spaces):
        if not spaces:
            solutions.append([row[:] for row in base])
            return len(solutions) >= max_to_find
        i, k = pick_min_index(spaces)
        if k == 0:
            return False
        r, c = spaces.pop(i)
        b = (r//3)*3 + (c//3)
        for d in candidates(r, c):
            base[r][c] = d
            rows[r].add(d); cols[c].add(d); boxs[b].add(d)
            if backtrack(spaces):
                return True
            rows[r].remove(d); cols[c].remove(d); boxs[b].remove(d)
            base[r][c] = 0
        spaces.insert(i, (r, c))
        return False

    backtrack(empties)
    out["proved_solvable"] = len(solutions) >= 1
    out["num_solutions"] = len(solutions)
    out["unique"] = (len(solutions) == 1) if unique else None

    # If we proved solvable and our candidate is valid, optionally compare
    if out["is_valid"] and out["proved_solvable"]:
        # If a solution exists, it's OK if it's not identical, but check givens:
        pass

    return out

# --------------------------- Pretty printing ---------------------------------

def make_charset(ascii_mode: bool):
    if ascii_mode:
        return {
            "H": "-", "V": "|", "C": "+",
            "TH": "=", "TV": "|",
            "TL": "+", "TR": "+", "BL": "+", "BR": "+",
            "T":  "+", "B":  "+", "L":  "+", "R":  "+",
            "M":  "+",  # middle cross
        }
    else:
        return {
            "H": "─", "V": "│", "C": "┼",
            "TH": "═", "TV": "║",
            "TL": "╔", "TR": "╗", "BL": "╚", "BR": "╝",
            "T":  "╦", "B":  "╩", "L":  "╠", "R":  "╣",
            "M":  "╬",
        }

CS = make_charset(ASCII_MODE)

# Each 3-cell group prints as: " d d d " -> width = 7
GROUP_W = 7

def print_board(board: List[List[int]], title: str = "", footer: str = ""):
    def cell_str(v): return str(v) if v != 0 else "."
    if title:
        print(title)

    # Top border: TL + (TH*7 + T)*2 + TH*7 + TR
    print(
        CS["TL"]
        + CS["TH"]*GROUP_W + CS["T"] + CS["TH"]*GROUP_W + CS["T"] + CS["TH"]*GROUP_W
        + CS["TR"]
    )

    for r in range(9):
        # One row: TV + " " + g1 + " " + V + " " + g2 + " " + V + " " + g3 + " " + TV
        g1 = " ".join(cell_str(board[r][c]) for c in range(0, 3))
        g2 = " ".join(cell_str(board[r][c]) for c in range(3, 6))
        g3 = " ".join(cell_str(board[r][c]) for c in range(6, 9))
        line = (
            CS["TV"] + " " + g1 + " " + CS["V"] + " " + g2 + " " + CS["V"] + " " + g3 + " " + CS["TV"]
        )
        print(line)

        if r in (2, 5):
            # Middle thick separator: L + TH*7 + M + TH*7 + M + TH*7 + R
            print(
                CS["L"]
                + CS["TH"]*GROUP_W + CS["M"] + CS["TH"]*GROUP_W + CS["M"] + CS["TH"]*GROUP_W
                + CS["R"]
            )

    # Bottom border
    print(
        CS["BL"]
        + CS["TH"]*GROUP_W + CS["B"] + CS["TH"]*GROUP_W + CS["B"] + CS["TH"]*GROUP_W
        + CS["BR"]
    )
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
    nodes = [CategoricalNode() for _ in range(81)]

    def idx(r, c): return r*9 + c

    clamped_nodes = []
    clamped_values = []
    free_nodes = []
    free_indices = []

    for r in range(9):
        for c in range(9):
            v = puzzle[r][c]
            node = nodes[idx(r,c)]
            if v != 0:
                clamped_nodes.append(node)
                clamped_values.append(v - 1)  # internal 0..8
            else:
                free_nodes.append(node)
                free_indices.append(idx(r,c))

    edges = set()
    # rows
    for r in range(9):
        for c1 in range(9):
            for c2 in range(c1+1, 9):
                edges.add((idx(r,c1), idx(r,c2)))
    # cols
    for c in range(9):
        for r1 in range(9):
            for r2 in range(r1+1, 9):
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
    u_nodes = [nodes[i] for (i, j) in edges]
    v_nodes = [nodes[j] for (i, j) in edges]

    identity = jnp.eye(9, dtype=jnp.float32)
    weights = (same_value_penalty) * jnp.broadcast_to(identity, (len(u_nodes), 9, 9))
    pairwise_factor = CategoricalEBMFactor([Block(u_nodes), Block(v_nodes)], weights)

    free_blocks = [Block([n]) for n in free_nodes]
    clamped_blocks = [Block(clamped_nodes)] if clamped_nodes else []
    gibbs_spec = BlockGibbsSpec(free_blocks, clamped_blocks)

    sampler = CategoricalGibbsConditional(9)
    samplers = [sampler for _ in free_blocks]

    program = FactorSamplingProgram(
        gibbs_spec,
        samplers,
        [pairwise_factor],
        []
    )

    init_state_free = [
        jnp.array([random.randint(0, 8)], dtype=jnp.uint8)
        for _ in free_blocks
    ]
    state_clamp = []
    if clamped_blocks:
        state_clamp = [jnp.array(clamped_values, dtype=jnp.uint8)]

    return program, free_nodes, clamped_nodes, free_indices, state_clamp, init_state_free

def compose_board_from_free(puzzle: List[List[int]],
                            free_indices: List[int],
                            free_values_0to8: jnp.ndarray) -> List[List[int]]:
    out = [row[:] for row in puzzle]
    for pos, grid_index in enumerate(free_indices):
        r = grid_index // 9
        c = grid_index %  9
        out[r][c] = int(free_values_0to8[pos]) + 1
    return out

# ----------------------------- Main loop -------------------------------------

def print_validation_report(report: dict):
    print("\nValidation report:")
    def yesno(x): return "PASS" if x else "FAIL"
    print(f"  Clues preserved:     {yesno(report['clues_preserved'])}")
    print(f"  Rows/Cols/Boxes OK:  {yesno(report['structure_ok'] and report['complete_1to9'])}")
    print(f"  Overall grid valid:  {yesno(report['is_valid'])}")
    if report.get("proved_solvable") is not None:
        print(f"  Proven solvable:     {yesno(report['proved_solvable'])}")
    if report.get("num_solutions") is not None:
        ns = report['num_solutions']
        if ns is not None:
            print(f"  # of solutions (<= limit): {ns}")
    if report.get("unique") is not None:
        u = report['unique']
        if u is not None:
            print(f"  Unique:              {'YES' if u else 'NO'}")
    if report["errors"]:
        print("  Details:")
        for e in report["errors"]:
            print("   -", e)

def main():
    random.seed(int(time.time()))
    print("THRML Sudoku (console)")
    print("Mode:", "ASCII" if ASCII_MODE else "Unicode")
    print("Generating a random Sudoku puzzle...")

    # 1) Build a random puzzle (holes ~ 50 by default)
    solution = generate_full_solution()
    holes = random.randint(46, 56)
    puzzle = remove_cells(solution, holes=holes)

    print_board(puzzle, title="\nGenerated puzzle ('.' are blanks):")
    input("Press Enter to start THRML sampling...")

    # 2) Build THRML program
    same_val_penalty = -3.5
    program, free_nodes, clamped_nodes, free_indices, state_clamp, init_state_free = \
        build_sudoku_thrml_program(puzzle, same_value_penalty=same_val_penalty)

    # 3) Sampling schedule
    steps_per_sample = 6
    samples_per_iter = 200
    schedule = SamplingSchedule(n_warmup=0, n_samples=samples_per_iter, steps_per_sample=steps_per_sample)
    nodes_to_sample = [Block(free_nodes)]

    iter_count = 0
    best_overall_conflicts = None

    while True:
        iter_count += 1
        print(iter_count)
        key = jax.random.key(random.randint(0, 10**9))
        samples_list = sample_states(
            key,
            program,
            schedule,
            init_state_free,
            state_clamp,
            nodes_to_sample
        )
        samples = samples_list[0]

        # Evaluate each sample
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
                    break

        # Continue sampling from the current best
        best_free_vals = samples[best_idx]
        init_state_free = [jnp.array([int(best_free_vals[k])], dtype=jnp.uint8) for k in range(len(free_nodes))]

        if (best_overall_conflicts is None) or (best_conflicts < best_overall_conflicts):
            best_overall_conflicts = best_conflicts

        hdr = f"\nIteration {iter_count}  |  best conflicts this round: {best_conflicts}  |  overall best: {best_overall_conflicts}"
        ftr = "Enter=continue,  q=quit,  r=restart puzzle,  s=stats"
        print_board(best_board, title=hdr, footer=ftr)

        if best_conflicts == 0 and is_complete_and_valid(best_board):
            # Extra validation (always), + optional proof/uniqueness
            report = validate_solution(puzzle, best_board, prove=PROVE, unique=UNIQ)
            print_validation_report(report)

            print("\n✅ Success: a valid Sudoku solution was found!")
            input("Press Enter to show the final solution...")
            print_board(best_board, title="Final solution:")
            print_validation_report(report)
            input("Press Enter to exit.")
            return

        cmd = input("> ").strip().lower()
        if cmd == "q":
            print("Exiting. Goodbye.")
            return
        elif cmd == "r":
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
            pass

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Bye.")
