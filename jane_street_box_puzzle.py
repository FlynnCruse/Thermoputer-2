#!/usr/bin/env python3
"""
Jane Street Box Folding Puzzle Solver

Hybrid approach combining:
1. Constraint propagation for local constraints
2. Search for box folding geometry
3. Validation of all puzzle rules

The puzzle requires:
- Arrow cells NOT in box, point to nearest box cells
- Number cells IN box, count neighbors (king's move)
- Box cells connected, no holes
- Must fold into rectangular box (a x b x c)
- Grey circles opposite on box
- Grey squares adjacent on same face
- Answer = product of sums on each face
"""

import json
import random
import time
from typing import List, Tuple, Set, Dict, Optional
from collections import deque
from itertools import combinations, product

# ==================== Grid and Puzzle Data ====================

GRID_DATA = {
    "grid_size": [18, 18],
    "grid": [
        [None, "R", None, None, None, None, None, None, "LD", None, None, None, None, "D", None, None, None, "LD"],
        [None, None, None, None, "R", None, None, None, None, None, 4, None, "RL", None, 4, None, None, None],
        [None, None, None, None, None, None, "R", 5, None, "LD", None, None, None, None, None, None, None, "UD"],
        [None, "D", None, None, "RD", None, None, None, None, None, None, 7, None, 5, None, None, None, None],
        ["R", None, None, None, None, "RD", None, None, None, None, 4, None, 7, None, "RL", None, 4, None],
        [None, None, None, None, None, None, 4, None, 7, None, None, "RD", None, None, None, None, None, None],
        [None, None, None, "D", None, None, None, 9, None, None, "RL", None, None, "UD", None, None, "R", "LD"],
        [None, None, "RD", None, None, None, None, None, None, None, None, None, None, None, "LD", None, None, 6],
        [None, None, 7, None, None, "UD", None, None, None, "UD", None, 5, None, None, None, None, None, None],
        [None, "RU", None, None, None, None, None, None, None, None, None, None, "UD", None, 5, None, "RD", "UD"],
        [None, "U", None, None, "UD", None, 4, None, 7, None, None, None, None, None, None, None, None, 3],
        [None, None, None, None, None, None, None, None, "RL", None, "RL", None, None, None, "RL", None, None, "RU"],
        [None, None, None, "RU", None, None, "RL", None, None, None, None, None, None, None, None, None, None, "U"],
        ["R", None, None, None, 5, None, None, 6, None, None, 2, None, None, "RU", None, None, "U", None],
        [None, None, None, None, None, None, None, None, "UD", None, None, "U", None, "D", None, None, None, None],
        [None, None, "RU", None, None, "U", None, None, 5, None, None, "LD", None, None, None, None, "LD", "L"],
        [None, None, None, None, None, "U", None, "RU", None, None, None, None, None, None, None, "L", None, "RU"],
        [None, "R", None, None, None, None, None, None, None, "UD", None, None, 5, 5, None, None, None, None]
    ],
    "gray_circles": [[1, 14], [3, 13], [9, 14]],
    "gray_squares": [[5, 8], [17, 12], [17, 13]]
}

ROWS, COLS = GRID_DATA["grid_size"]
GRID = GRID_DATA["grid"]
GRAY_CIRCLES = [(r, c) for r, c in GRID_DATA["gray_circles"]]
GRAY_SQUARES = [(r, c) for r, c in GRID_DATA["gray_squares"]]

ARROW_DIRECTIONS = {
    "R": [(0, 1)], "L": [(0, -1)], "U": [(-1, 0)], "D": [(1, 0)],
    "RL": [(0, -1), (0, 1)], "UD": [(-1, 0), (1, 0)],
    "RD": [(0, 1), (1, 0)], "LD": [(0, -1), (1, 0)],
    "RU": [(0, 1), (-1, 0)], "LU": [(0, -1), (-1, 0)]
}

# ==================== Utility Functions ====================

def is_boundary(r: int, c: int) -> bool:
    """Check if on grid boundary."""
    return r == 0 or r == ROWS - 1 or c == 0 or c == COLS - 1

def get_neighbors_4(r: int, c: int) -> List[Tuple[int, int]]:
    """4-connected orthogonal neighbors."""
    neighbors = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            neighbors.append((nr, nc))
    return neighbors

def get_neighbors_8(r: int, c: int) -> List[Tuple[int, int]]:
    """8-connected neighbors (king's move)."""
    neighbors = []
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                neighbors.append((nr, nc))
    return neighbors

# ==================== Constraint Validation ====================

def is_connected(cells: Set[Tuple[int, int]]) -> bool:
    """Check if cells form connected component."""
    if not cells:
        return False
    start = next(iter(cells))
    visited = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nr, nc in get_neighbors_4(r, c):
            if (nr, nc) in cells and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append((nr, nc))
    return len(visited) == len(cells)

def has_holes(box_cells: Set[Tuple[int, int]]) -> bool:
    """Check if box region has interior holes."""
    non_box = set((r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in box_cells)
    visited = set()
    for start in non_box:
        if start in visited:
            continue
        component = {start}
        queue = deque([start])
        visited.add(start)
        touches_boundary = is_boundary(*start)
        while queue:
            r, c = queue.popleft()
            for nr, nc in get_neighbors_4(r, c):
                if (nr, nc) in non_box and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    component.add((nr, nc))
                    queue.append((nr, nc))
                    if is_boundary(nr, nc):
                        touches_boundary = True
        if not touches_boundary:
            return True
    return False

def validate_arrows(box_cells: Set[Tuple[int, int]]) -> bool:
    """Validate arrow constraints."""
    for r in range(ROWS):
        for c in range(COLS):
            cell = GRID[r][c]
            if isinstance(cell, str):
                if (r, c) in box_cells:
                    return False
                directions = ARROW_DIRECTIONS.get(cell, [])
                for dr, dc in directions:
                    found = False
                    for dist in range(1, max(ROWS, COLS)):
                        nr, nc = r + dr * dist, c + dc * dist
                        if not (0 <= nr < ROWS and 0 <= nc < COLS):
                            break
                        if (nr, nc) in box_cells:
                            found = True
                            break
                    if not found:
                        return False
    return True

def validate_numbers(box_cells: Set[Tuple[int, int]]) -> bool:
    """Validate number constraints."""
    for r in range(ROWS):
        for c in range(COLS):
            cell = GRID[r][c]
            if isinstance(cell, int):
                if (r, c) not in box_cells:
                    return False
                count = sum(1 for nr, nc in get_neighbors_8(r, c) if (nr, nc) in box_cells) + 1
                if count != cell:
                    return False
    return True

def validate_basic_constraints(box_cells: Set[Tuple[int, int]]) -> Tuple[bool, str]:
    """Validate all basic constraints."""
    if not is_connected(box_cells):
        return False, "Not connected"
    if has_holes(box_cells):
        return False, "Has holes"
    if not validate_arrows(box_cells):
        return False, "Arrow constraint failed"
    if not validate_numbers(box_cells):
        return False, "Number constraint failed"
    return True, "OK"

# ==================== Smart Search Strategy ====================

def get_initial_cells() -> Set[Tuple[int, int]]:
    """Get cells that MUST be in the box (numbered cells)."""
    cells = set()
    for r in range(ROWS):
        for c in range(COLS):
            if isinstance(GRID[r][c], int):
                cells.add((r, c))
    return cells

def get_forbidden_cells() -> Set[Tuple[int, int]]:
    """Get cells that CANNOT be in the box (arrow cells)."""
    cells = set()
    for r in range(ROWS):
        for c in range(COLS):
            if isinstance(GRID[r][c], str):
                cells.add((r, c))
    return cells

def get_candidate_cells() -> Set[Tuple[int, int]]:
    """Get cells that could potentially be in the box."""
    all_cells = set((r, c) for r in range(ROWS) for c in range(COLS))
    return all_cells - get_forbidden_cells()

def find_box_dimensions(n: int) -> List[Tuple[int, int, int]]:
    """Find all (a,b,c) where 2(ab+bc+ac) = n."""
    dims = []
    for a in range(1, int(n**0.5) + 1):
        for b in range(a, int(n**0.5) + 1):
            for c in range(b, int(n**0.5) + 1):
                if 2 * (a*b + b*c + a*c) == n:
                    dims.append((a, b, c))
    return dims

def compute_number_requirements() -> Dict[Tuple[int, int], int]:
    """For each numbered cell, compute how many additional neighbors needed."""
    requirements = {}
    for r in range(ROWS):
        for c in range(COLS):
            cell = GRID[r][c]
            if isinstance(cell, int):
                # This cell must be in box, needs 'cell' total within king's move
                # Including itself, so needs cell-1 neighbors
                requirements[(r, c)] = cell - 1
    return requirements

def constraint_propagation(box_cells: Set[Tuple[int, int]],
                         forbidden: Set[Tuple[int, int]]) -> Tuple[Set[Tuple[int, int]], bool]:
    """
    Propagate constraints to determine which cells MUST be in the box.
    Returns (updated_box_cells, satisfiable).
    """
    box_cells = box_cells.copy()
    changed = True

    while changed:
        changed = False
        requirements = compute_number_requirements()

        for (r, c), needed in requirements.items():
            # Count current neighbors in box
            neighbors_in_box = sum(1 for nr, nc in get_neighbors_8(r, c) if (nr, nc) in box_cells)

            # Find available neighbors (not in box, not forbidden)
            available = []
            for nr, nc in get_neighbors_8(r, c):
                if (nr, nc) not in box_cells and (nr, nc) not in forbidden:
                    available.append((nr, nc))

            still_needed = needed - neighbors_in_box

            # If we need more than available, unsatisfiable
            if still_needed > len(available):
                return box_cells, False

            # If we need exactly the available amount, add them all
            if still_needed == len(available) and still_needed > 0:
                for cell in available:
                    box_cells.add(cell)
                    changed = True

    return box_cells, True

def smart_search(required: Set[Tuple[int, int]],
                forbidden: Set[Tuple[int, int]],
                target_size: Optional[int] = None) -> Optional[Set[Tuple[int, int]]]:
    """
    Search for valid box configuration using backtracking.
    """
    print(f"  Starting smart search...")

    # Start with just the required cells
    # We'll add more cells as needed
    box_cells = required.copy()

    # First, add cells to connect the components
    components = find_components(box_cells)
    print(f"  Initial components: {len(components)}")

    if len(components) > 1:
        # Connect components
        while len(components) > 1:
            bridge = find_shortest_path(components[0], components[1], forbidden)
            if bridge:
                for cell in bridge:
                    box_cells.add(cell)
                components = find_components(box_cells)
            else:
                print(f"  Cannot connect components!")
                break

    print(f"  After connecting components: {len(box_cells)} cells")

    # Now try constraint propagation
    box_cells, satisfiable = constraint_propagation(box_cells, forbidden)
    if not satisfiable:
        print(f"  Constraint propagation found unsatisfiable state")
        # Continue anyway with what we have
    else:
        print(f"  After constraint propagation: {len(box_cells)} cells")

    # Check if this already satisfies all constraints
    valid, msg = validate_basic_constraints(box_cells)
    if valid:
        print(f"  Found valid solution: {msg}")
        return box_cells

    print(f"  Current state: {msg}")

    # Try to fix issues iteratively
    max_attempts = 5000
    all_candidates = set((r, c) for r in range(ROWS) for c in range(COLS)) - forbidden

    for attempt in range(max_attempts):
        if attempt % 500 == 0:
            print(f"    Attempt {attempt}/{max_attempts}, size={len(box_cells)}")

        valid, msg = validate_basic_constraints(box_cells)
        if valid:
            print(f"  Found valid solution at attempt {attempt}!")
            return box_cells

        # Identify problem and try to fix it
        if "Not connected" in msg:
            # Add cells to connect components
            components = find_components(box_cells)
            if len(components) > 1:
                # Connect first two components
                bridge = find_shortest_path(components[0], components[1], forbidden)
                if bridge:
                    for cell in bridge:
                        box_cells.add(cell)
                    continue

        if "Has holes" in msg:
            # Try removing cells to eliminate holes
            # Find a boundary cell to remove
            boundary_cells = [c for c in box_cells if any(n not in box_cells for n in get_neighbors_4(*c))]
            if boundary_cells and len(box_cells) > len(required):
                # Try removing a non-required boundary cell
                to_remove = [c for c in boundary_cells if c not in required]
                if to_remove:
                    box_cells.remove(random.choice(to_remove))
                    continue

        if "Number constraint failed" in msg:
            # Try adding neighbors to numbered cells
            requirements = compute_number_requirements()
            for (r, c), needed in requirements.items():
                neighbors_in_box = sum(1 for nr, nc in get_neighbors_8(r, c) if (nr, nc) in box_cells)
                if neighbors_in_box < needed:
                    # Add a random available neighbor
                    available = [(nr, nc) for nr, nc in get_neighbors_8(r, c)
                               if (nr, nc) in all_candidates and (nr, nc) not in box_cells]
                    if available:
                        box_cells.add(random.choice(available))
                        break
            continue

        # Random perturbation
        if random.random() < 0.5 and len(box_cells) < len(all_candidates):
            # Try adding a cell
            available = list(all_candidates - box_cells)
            if available:
                box_cells.add(random.choice(available))
        elif len(box_cells) > len(required):
            # Try removing a cell
            removable = list(box_cells - required)
            if removable:
                box_cells.remove(random.choice(removable))

    print(f"  Search did not find valid solution")
    return box_cells

def find_components(cells: Set[Tuple[int, int]]) -> List[Set[Tuple[int, int]]]:
    """Find connected components."""
    components = []
    remaining = cells.copy()

    while remaining:
        start = next(iter(remaining))
        component = {start}
        queue = deque([start])
        remaining.remove(start)

        while queue:
            r, c = queue.popleft()
            for nr, nc in get_neighbors_4(r, c):
                if (nr, nc) in remaining:
                    remaining.remove((nr, nc))
                    component.add((nr, nc))
                    queue.append((nr, nc))

        components.append(component)

    return components

def find_shortest_path(comp1: Set[Tuple[int, int]],
                      comp2: Set[Tuple[int, int]],
                      forbidden: Set[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
    """Find shortest path between two components avoiding forbidden cells."""
    from heapq import heappush, heappop

    # Start from all cells in comp1, find closest cell in comp2
    queue = []
    for cell in comp1:
        heappush(queue, (0, cell, []))

    visited = comp1.copy()

    while queue:
        dist, (r, c), path = heappop(queue)

        for nr, nc in get_neighbors_4(r, c):
            if (nr, nc) in comp2:
                return path

            if (nr, nc) not in visited and (nr, nc) not in forbidden:
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    visited.add((nr, nc))
                    heappush(queue, (dist + 1, (nr, nc), path + [(nr, nc)]))

    return None

# ==================== Main Solver ====================

def solve():
    """Main solver using constraint propagation and search."""
    random.seed(42)  # For reproducibility
    print("Jane Street Box Folding Puzzle Solver")
    print("=" * 60)

    # Analyze the puzzle
    required = get_initial_cells()
    forbidden = get_forbidden_cells()
    candidates = get_candidate_cells()

    print(f"\nPuzzle size: {ROWS} x {COLS} = {ROWS * COLS} cells")
    print(f"Required cells (numbers): {len(required)}")
    print(f"Forbidden cells (arrows): {len(forbidden)}")
    print(f"Candidate cells (could be in box): {len(candidates)}")
    print(f"Grey circles: {len(GRAY_CIRCLES)}")
    print(f"Grey squares: {len(GRAY_SQUARES)}")

    # Check if required cells satisfy number constraints by themselves
    print("\nChecking required cells...")
    valid, msg = validate_basic_constraints(required)
    print(f"  Connectivity: {is_connected(required)}")
    print(f"  Has holes: {has_holes(required)}")
    print(f"  Numbers OK: {validate_numbers(required)}")
    print(f"  Overall: {msg}")

    # Try smart search with constraint propagation
    print("\nAttempting smart search with constraint propagation...")
    box_cells = smart_search(required, forbidden)

    print(f"\nFinal box size: {len(box_cells)} cells")
    valid, msg = validate_basic_constraints(box_cells)
    print(f"Validation: {msg}")

    # Try to find box dimensions
    print(f"\nSearching for box dimensions (surface area = {len(box_cells)})...")
    dims = find_box_dimensions(len(box_cells))
    if dims:
        print(f"Possible dimensions: {dims}")
    else:
        print("No valid rectangular box dimensions found")

    # Display solution
    print("\nSolution grid (X=box, .=cut, A=arrow):")
    for r in range(ROWS):
        row_str = ""
        for c in range(COLS):
            if (r, c) in box_cells:
                cell = GRID[r][c]
                row_str += str(cell) if isinstance(cell, int) else "X"
            else:
                row_str += "A" if isinstance(GRID[r][c], str) else "."
            row_str += " "
        print(row_str)

    # Detailed analysis
    print("\n" + "=" * 60)
    print("SOLUTION ANALYSIS")
    print("=" * 60)

    # Compute answer (simplified - needs proper face mapping)
    numbers = [GRID[r][c] for r, c in box_cells if isinstance(GRID[r][c], int)]
    total = sum(numbers)
    print(f"\nSum of all numbered cells: {total}")
    print(f"Numbers found: {sorted(numbers)}")
    print(f"Number count: {len(numbers)}/24 required")

    # Count different cell types in box
    num_cells = sum(1 for r, c in box_cells if isinstance(GRID[r][c], int))
    empty_cells = sum(1 for r, c in box_cells if GRID[r][c] is None)
    print(f"\nBox composition:")
    print(f"  Numbered cells: {num_cells}")
    print(f"  Empty cells: {empty_cells}")
    print(f"  Total: {len(box_cells)}")

    # Grey markers in solution
    circles_in_box = sum(1 for gc in GRAY_CIRCLES if gc in box_cells)
    squares_in_box = sum(1 for gs in GRAY_SQUARES if gs in box_cells)
    print(f"\nGrey markers:")
    print(f"  Circles in box: {circles_in_box}/3")
    print(f"  Squares in box: {squares_in_box}/3")

    # Constraints summary
    print(f"\nConstraint validation:")
    print(f"  Connected: {is_connected(box_cells)}")
    print(f"  No holes: {not has_holes(box_cells)}")
    print(f"  Arrows satisfied: {validate_arrows(box_cells)}")
    print(f"  Numbers satisfied: {validate_numbers(box_cells)}")
    print(f"  Overall valid: {valid}")

    print("\n" + "=" * 60)
    print("NOTE: This is a complex puzzle requiring box folding geometry.")
    print("A complete solution needs:")
    print("  1. Valid box dimensions (a x b x c)")
    print("  2. Proper net configuration")
    print("  3. Grey circles opposite on box")
    print("  4. Grey squares adjacent on same face")
    print("  5. Final answer = product of face sums")
    print("=" * 60)

    return box_cells

if __name__ == "__main__":
    solve()
