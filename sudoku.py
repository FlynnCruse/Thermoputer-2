#!/usr/bin/env python3
"""
THRML Sudoku (hardware-leaning version)
- 9-color block Gibbs schedule (max parallelism under row/col/box constraints)
- Clamped givens
- Annealing-friendly penalty scaling (+ auto-anneal on stagnation)
- Console-only (Unicode/ASCII), validator + optional proof/uniqueness

Usage:
  python thrml_sudoku_hw.py [--ascii|--unicode] [--prove] [--unique]

Hotkeys:
  Enter=continue   a=raise β (more negative penalty)   v=validate now
  s=stats          r=restart puzzle                    q=quit

Dependencies:
  pip install thrml
"""

import sys
import os
import random
import time
from typing import List, Tuple, Optional

# ---------------------- THRML / JAX imports (soft-checked) -------------------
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

# ------------------------------- CLI switches --------------------------------
PROVE = ("--prove" in sys.argv)     # run exact solver to prove solvable
UNIQ  = ("--unique" in sys.argv)    # also check uniqueness (implies prove)
if UNIQ:
    PROVE = True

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

# ------------------------------- Utilities -----------------------------------

def prng_key(seed: int):
    """JAX changed API over time; support both .key and .PRNGKey."""
    if hasattr(jax.random, "key"):
        return jax.random.key(seed)
    return jax.random.PRNGKey(seed)

# ------------------------------ Sudoku basics --------------------------------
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

    # shape / values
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

    # givens preserved
    for r in range(9):
        for c in range(9):
            if puzzle[r][c] != 0 and cand[r][c] != puzzle[r][c]:
                out["clues_preserved"] = False
                out["is_valid"] = False
                out["errors"].append(
                    f"Given at ({r+1},{c+1}) was {puzzle[r][c]}, candidate has {cand[r][c]}"
                )

    # row/col/box structure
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

    # exact solver for proof / uniqueness
    base = [row[:] for row in puzzle]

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
    max_to_find = 2 if unique else 1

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
    return out

# -------------------------- Pretty console printing --------------------------

def make_charset(ascii_mode: bool):
    if ascii_mode:
        return {
            "H": "-", "V": "|", "C": "+",
            "TH": "=", "TV": "|",
            "TL": "+", "TR": "+", "BL": "+", "BR": "+",
            "T":  "+", "B":  "+", "L":  "+", "R":  "+",
            "M":  "+",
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
GROUP_W = 7  # " d d d " => 7

def print_board(board: List[List[int]], title: str = "", footer: str = ""):
    def cell_str(v): return str(v) if v != 0 else "."
    if title:
        print(title)

    print(
        CS["TL"]
        + CS["TH"]*GROUP_W + CS["T"] + CS["TH"]*GROUP_W + CS["T"] + CS["TH"]*GROUP_W
        + CS["TR"]
    )

    for r in range(9):
        g1 = " ".join(cell_str(board[r][c]) for c in range(0, 3))
        g2 = " ".join(cell_str(board[r][c]) for c in range(3, 6))
        g3 = " ".join(cell_str(board[r][c]) for c in range(6, 9))
        line = CS["TV"] + " " + g1 + " " + CS["V"] + " " + g2 + " " + CS["V"] + " " + g3 + " " + CS["TV"]
        print(line)

        if r in (2, 5):
            print(
                CS["L"]
                + CS["TH"]*GROUP_W + CS["M"] + CS["TH"]*GROUP_W + CS["M"] + CS["TH"]*GROUP_W
                + CS["R"]
            )

    print(
        CS["BL"]
        + CS["TH"]*GROUP_W + CS["B"] + CS["TH"]*GROUP_W + CS["B"] + CS["TH"]*GROUP_W
        + CS["BR"]
    )
    if footer:
        print(footer)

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

# -------------------------- Graph edges & 9-coloring -------------------------

def compute_sudoku_edges() -> List[Tuple[int,int]]:
    """All unordered pairs that share row, column, or 3x3 box."""
    edges = set()
    # rows
    for r in range(9):
        base = r * 9
        for c1 in range(9):
            for c2 in range(c1+1, 9):
                edges.add((base + c1, base + c2))
    # cols
    for c in range(9):
        for r1 in range(9):
            for r2 in range(r1+1, 9):
                edges.add((r1*9 + c, r2*9 + c))
    # boxes
    for br in range(3):
        for bc in range(3):
            cells = [(r, c)
                     for r in range(br*3, br*3+3)
                     for c in range(bc*3, bc*3+3)]
            for i in range(len(cells)):
                for j in range(i+1, len(cells)):
                    r1,c1 = cells[i]; r2,c2 = cells[j]
                    edges.add((r1*9 + c1, r2*9 + c2))
    return sorted(edges)

EDGES = compute_sudoku_edges()

def make_9coloring_from_solution(sol: List[List[int]]) -> List[List[int]]:
    """
    Any full valid Sudoku solution is a proper 9-coloring:
    color(r,c) = sol[r][c] in {1..9}; cells in same row/col/box have distinct colors.
    """
    return [row[:] for row in sol]

# ------------------------------ THRML program --------------------------------

class THRMLProgram:
    """
    Small container to keep program artifacts together.
    """
    def __init__(self, program, free_blocks, clamped_blocks,
                 free_nodes_flat, free_indices_flat,
                 block_sizes, block_slices,
                 init_state_free, state_clamp, nodes_to_sample):
        self.program = program
        self.free_blocks = free_blocks
        self.clamped_blocks = clamped_blocks
        self.free_nodes_flat = free_nodes_flat
        self.free_indices_flat = free_indices_flat
        self.block_sizes = block_sizes
        self.block_slices = block_slices
        self.init_state_free = init_state_free
        self.state_clamp = state_clamp
        self.nodes_to_sample = nodes_to_sample

def build_thrml_program_colored(puzzle: List[List[int]],
                                coloring: List[List[int]],
                                same_value_penalty: float) -> THRMLProgram:
    """
    Build a THRML FactorSamplingProgram with:
      - pairwise not-equal factors (negative diagonal weight)
      - 9-color BlockGibbs schedule (large, independent blocks)
      - clamped givens
    """
    nodes = [CategoricalNode() for _ in range(81)]

    # map edges to nodes
    u_nodes = [nodes[i] for (i, j) in EDGES]
    v_nodes = [nodes[j] for (i, j) in EDGES]

    identity = jnp.eye(9, dtype=jnp.float32)
    weights = (same_value_penalty) * jnp.broadcast_to(identity, (len(u_nodes), 9, 9))
    pairwise_factor = CategoricalEBMFactor([Block(u_nodes), Block(v_nodes)], weights)

    # partition free nodes into 9 color blocks (exclude clamped cells)
    color_to_nodes = [[] for _ in range(9)]
    color_to_indices = [[] for _ in range(9)]
    clamped_nodes = []
    clamped_values = []

    for idx in range(81):
        r = idx // 9
        c = idx %  9
        if puzzle[r][c] != 0:
            clamped_nodes.append(nodes[idx])
            clamped_values.append(puzzle[r][c] - 1)
        else:
            color = (coloring[r][c] - 1)  # 0..8
            color_to_nodes[color].append(nodes[idx])
            color_to_indices[color].append(idx)

    free_blocks = []
    free_nodes_flat = []
    free_indices_flat = []
    block_sizes = []
    block_slices = []
    offset = 0

    for color in range(9):
        if color_to_nodes[color]:
            block_nodes = color_to_nodes[color]
            free_blocks.append(Block(block_nodes))
            free_nodes_flat.extend(block_nodes)
            free_indices_flat.extend(color_to_indices[color])
            block_sizes.append(len(block_nodes))
            block_slices.append(slice(offset, offset + len(block_nodes)))
            offset += len(block_nodes)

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

    # initial states for each free block (vector per block)
    init_state_free = [
        jnp.array([random.randint(0, 8) for _ in range(sz)], dtype=jnp.uint8)
        for sz in block_sizes
    ]
    state_clamp = [jnp.array(clamped_values, dtype=jnp.uint8)] if clamped_blocks else []

    # We’ll request samples for all free nodes in a single flattened block for convenience
    nodes_to_sample = [Block(free_nodes_flat)]

    return THRMLProgram(program, free_blocks, clamped_blocks,
                        free_nodes_flat, free_indices_flat,
                        block_sizes, block_slices,
                        init_state_free, state_clamp, nodes_to_sample)

def compose_board_from_free(puzzle: List[List[int]],
                            free_indices_flat: List[int],
                            free_values_0to8_flat: jnp.ndarray) -> List[List[int]]:
    out = [row[:] for row in puzzle]
    for pos, grid_index in enumerate(free_indices_flat):
        r = grid_index // 9
        c = grid_index %  9
        out[r][c] = int(free_values_0to8_flat[pos]) + 1
    return out

# --------------------------------- Main loop ---------------------------------

def main():
    random.seed(int(time.time()))
    print("THRML Sudoku (hardware-leaning / block Gibbs)")
    print("Mode:", "ASCII" if ASCII_MODE else "Unicode")
    print("Generating a random Sudoku puzzle...")

    # 1) Build a random puzzle and a separate coloring (9 colors)
    #    We can re-use the full solution used to create the puzzle as the coloring.
    base_solution = generate_full_solution()
    holes = random.randint(46, 56)
    puzzle = remove_cells(base_solution, holes=holes)
    coloring = make_9coloring_from_solution(base_solution)

    print_board(puzzle, title="\nGenerated puzzle ('.' are blanks):")
    input("Press Enter to start THRML sampling...")

    # 2) Program + schedule parameters
    #    Start with a moderate penalty; more negative => colder (stronger not-equal).
    penalty_schedule = [-2.0, -2.6, -3.2, -3.8, -4.4, -5.0]
    penalty_index = 2  # start in the middle
    same_val_penalty = penalty_schedule[penalty_index]

    program = build_thrml_program_colored(puzzle, coloring, same_val_penalty)

    steps_per_sample = 6        # Gibbs sweeps per sample
    samples_per_iter = 256      # number of candidate samples taken per outer iteration
    schedule = SamplingSchedule(n_warmup=0, n_samples=samples_per_iter, steps_per_sample=steps_per_sample)

    # We'll collect all free nodes as a flat readout for easy scoring
    nodes_to_sample = program.nodes_to_sample

    iter_count = 0
    best_overall_conflicts = None
    no_improve = 0
    auto_anneal_patience = 5  # if no improvement for this many iterations, increase β

    while True:
        iter_count += 1
        key = prng_key(random.randint(0, 10**9))

        samples_list = sample_states(
            key,
            program.program,
            schedule,
            program.init_state_free,
            program.state_clamp,
            nodes_to_sample
        )
        # one readout block: shape (samples_per_iter, n_free)
        samples_flat = samples_list[0]

        # score candidates, keep best
        best_idx = None
        best_conflicts = None
        best_board = None
        for i in range(samples_flat.shape[0]):
            candidate = compose_board_from_free(puzzle, program.free_indices_flat, samples_flat[i])
            conf = count_conflicts(candidate)
            if (best_conflicts is None) or (conf < best_conflicts):
                best_conflicts = conf
                best_idx = i
                best_board = candidate
                if conf == 0:
                    break

        # seed next iteration from best (split back into block-wise vectors)
        best_free_vals = samples_flat[best_idx]
        new_inits = []
        for s in program.block_slices:
            # slice may be empty if an entire color was clamped away
            if s.stop - s.start > 0:
                new_inits.append(jnp.array(best_free_vals[s], dtype=jnp.uint8))
        program.init_state_free = new_inits

        improved = (best_overall_conflicts is None) or (best_conflicts < best_overall_conflicts)
        if improved:
            best_overall_conflicts = best_conflicts
            no_improve = 0
        else:
            no_improve += 1

        # auto-anneal if stagnating
        if no_improve >= auto_anneal_patience and penalty_index < len(penalty_schedule) - 1:
            penalty_index += 1
            same_val_penalty = penalty_schedule[penalty_index]
            program = build_thrml_program_colored(puzzle, coloring, same_val_penalty)
            nodes_to_sample = program.nodes_to_sample
            no_improve = 0

        hdr = (f"\nIter {iter_count} | penalty(diag)={same_val_penalty:.2f} "
               f"| best this round: {best_conflicts} | overall best: {best_overall_conflicts}")
        ftr = "Enter=continue  a=raise β  v=validate  s=stats  r=restart  q=quit"
        print_board(best_board, title=hdr, footer=ftr)

        if best_conflicts == 0 and is_complete_and_valid(best_board):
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
            # restart with a fresh puzzle and coloring
            print("Restarting with a new random puzzle...")
            base_solution = generate_full_solution()
            holes = random.randint(46, 56)
            puzzle = remove_cells(base_solution, holes=holes)
            coloring = make_9coloring_from_solution(base_solution)

            print_board(puzzle, title="\nGenerated puzzle ('.' are blanks):")
            input("Press Enter to start THRML sampling...")

            penalty_index = 2
            same_val_penalty = penalty_schedule[penalty_index]
            program = build_thrml_program_colored(puzzle, coloring, same_val_penalty)
            nodes_to_sample = program.nodes_to_sample
            iter_count = 0
            best_overall_conflicts = None
            no_improve = 0
            continue
        elif cmd == "s":
            n_free = len(program.free_indices_flat)
            print(f"Stats: free cells={n_free}, clamped={81 - n_free}, "
                  f"blocks={len(program.free_blocks)} (~9 colors), "
                  f"samples/iter={samples_per_iter}, steps/sample={steps_per_sample}, "
                  f"penalty(diag)={same_val_penalty:.2f}")
            input("Press Enter to continue...")
        elif cmd == "a":
            if penalty_index < len(penalty_schedule) - 1:
                penalty_index += 1
                same_val_penalty = penalty_schedule[penalty_index]
                program = build_thrml_program_colored(puzzle, coloring, same_val_penalty)
                nodes_to_sample = program.nodes_to_sample
                print(f"Raised β: penalty now {same_val_penalty:.2f}")
            else:
                print("Already at the coldest setting.")
        elif cmd == "v":
            # Validate current best right away (no proof by default)
            report = validate_solution(puzzle, best_board, prove=False, unique=False)
            print_validation_report(report)
            input("Press Enter to continue...")
        else:
            # continue
            pass

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Bye.")
