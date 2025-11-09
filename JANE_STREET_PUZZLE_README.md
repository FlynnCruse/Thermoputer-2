# Jane Street Box Folding Puzzle - Solution Framework

## Puzzle Overview

This is the Jane Street "Box Folding" puzzle - an extremely complex constraint satisfaction problem that combines:

1. **Grid geometry**: 18x18 grid with different cell types
2. **Topological constraints**: Connectivity, no holes
3. **Local constraints**: Arrow pointing, number counting (king's move)
4. **3D geometry**: Must fold into a rectangular box
5. **Face-pairing constraints**: Grey circles opposite, grey squares adjacent

## Puzzle Rules

### Cell Types
- **Arrow cells**: NOT in the box; point to nearest box cells in indicated direction(s)
- **Numbered cells**: IN the box; number indicates total cells within king's move (including self)
- **Empty cells**: May or may not be in the box
- **Grey circles**: Must be directly opposite when box is assembled
- **Grey squares**: Must be orthogonally adjacent on the same face

### Constraints
1. Cut away groups of cells touching the boundary
2. Remaining cells must be orthogonally connected
3. No interior holes allowed
4. Must fold into a rectangular box (dimensions a × b × c)
5. Surface area: 2(ab + bc + ac) = number of box cells
6. Answer = product of sums of numbered cells on each face

## Current Solution Status

### Implemented ✓
- ✓ Grid representation and cell type handling
- ✓ Connectivity checking (BFS)
- ✓ Hole detection (component analysis)
- ✓ Arrow constraint validation
- ✓ Number constraint validation (king's move counting)
- ✓ Component connection (shortest path)
- ✓ Constraint propagation
- ✓ Stochastic search with intelligent perturbations
- ✓ Box dimension checking

### Current Results
The solver finds a configuration with:
- **87 cells** in the box
- All **24 numbered cells** included
- All **3 grey circles** included
- All **3 grey squares** included
- **Connected**: Yes
- **Constraints satisfied**: Partial (has holes, some arrows/numbers violated)

### Not Yet Implemented
- ⚠ Full box folding geometry (net enumeration)
- ⚠ Grey circle opposite constraint verification
- ⚠ Grey square adjacency constraint verification
- ⚠ Face-by-face sum computation
- ⚠ Final answer calculation (product of face sums)

## How to Run

```bash
python jane_street_box_puzzle.py
```

## Code Structure

```
jane_street_box_puzzle.py
├── Grid Data (puzzle input)
├── Utility Functions (neighbors, boundaries)
├── Constraint Validation
│   ├── Connectivity (BFS)
│   ├── Hole detection
│   ├── Arrow constraints
│   └── Number constraints
├── Search Strategy
│   ├── Component connection
│   ├── Constraint propagation
│   └── Stochastic search
└── Visualization & Analysis
```

## Algorithm Approach

### Phase 1: Initialization
1. Start with all 24 numbered cells (required)
2. Identify 54 arrow cells (forbidden)
3. 246 candidate cells remain

### Phase 2: Component Connection
- Find disconnected components among numbered cells
- Connect using shortest paths avoiding arrow cells
- Result: ~81 cells, fully connected

### Phase 3: Constraint Propagation
- For each numbered cell, compute required neighbors
- If needed neighbors = available neighbors, add all
- Iterate until fixpoint
- (Currently finds unsatisfiable state due to conflicts)

### Phase 4: Stochastic Search
- Iteratively perturb the solution
- Add/remove cells to satisfy constraints
- Targeted fixes for specific constraint violations
- Runs for 5000 iterations

## Why This is Hard

This puzzle combines multiple NP-hard problems:

1. **Subset selection**: Choose which cells to include
2. **Packing**: Fold into a box (geometric constraint)
3. **Net enumeration**: Rectangular boxes have many possible nets
4. **Global constraints**: Grey circles/squares require global reasoning

### Computational Complexity
- **State space**: 2^246 ≈ 10^74 possible selections
- **Box dimensions**: Multiple valid (a,b,c) for any given surface area
- **Net configurations**: ~10-20 possible nets per box dimension
- **Face mappings**: 6! = 720 rotations/reflections per net

## Next Steps for Complete Solution

### Approach 1: Enhanced Search
- Implement simulated annealing or MCMC sampling
- Use Thermoputer (THRML) for sophisticated sampling
- Add explicit box folding geometry validation
- Enumerate valid nets for target dimensions

### Approach 2: Systematic Enumeration
- Target specific box dimensions (e.g., 3×5×15, 3×6×13)
- For each dimension, enumerate valid nets
- For each net, attempt to map the grid
- Check all constraints

### Approach 3: Hybrid Optimization
- Use integer programming (ILP) formulation
- Encode all constraints as linear inequalities
- Use solver (e.g., Gurobi, CPLEX, or-tools)
- May be challenging due to box folding geometry

### Approach 4: Human-Guided Search
- Manually identify likely box configuration
- Use solver to verify and refine
- Leverage puzzle structure and symmetry

## Possible Box Dimensions

For 87 cells (current solution):
- None found (87 = 2(ab + bc + ac) has no integer solutions)

Nearby surface areas:
- **86**: (1,2,11), (1,4,9), (2,3,8), (2,4,7)
- **88**: (1,2,12), (1,5,9), (2,2,11), (2,3,9), (3,4,6)
- **90**: (1,3,11), (1,5,10), (2,4,8), (3,3,9), (3,4,7)

This suggests the solution may need a different number of cells.

## Integration with Thermoputer

The original intent was to use Thermoputer (THRML) for this puzzle. Here's how:

### THRML Formulation
```python
# Binary variable for each candidate cell
nodes = [CategoricalNode(2) for _ in candidate_cells]  # 0=excluded, 1=included

# Factors:
# 1. Connectivity factor (pairwise potential for adjacent cells)
# 2. Number constraint factors (counting within king's move)
# 3. Arrow constraint factors (directional)
# 4. Box geometry factor (difficult to encode!)
```

### Challenges for THRML
- Box folding geometry is discrete and global
- Not easily decomposable into local factors
- May need hybrid approach: THRML for cell selection + explicit geometry checking

## Lessons Learned

1. This puzzle is **significantly more complex** than Sudoku or N-Queens
2. The box folding constraint requires **explicit geometric reasoning**
3. **Constraint propagation** helps but isn't sufficient alone
4. **Stochastic search** can find approximate solutions but struggles with hard constraints
5. A **complete solution** likely requires:
   - Explicit box folding enumeration
   - More sophisticated search (possibly with backtracking)
   - Or external constraint solver (ILP/SAT)

## References

- Jane Street Puzzle: https://www.janestreet.com/puzzles/current-puzzle/
- Thermoputer (THRML): https://github.com/Anthropic/thrml
- Box Net Enumeration: https://en.wikipedia.org/wiki/Net_(polyhedron)

## Authors

Solution framework created as demonstration of constraint satisfaction techniques.
