import jax
import jax.numpy as jnp

# 1. IMPORT THE "PRIMITIVES" (LEGO BRICKS)
from thrml import SpinNode, Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

# 2. DEFINE THE VARIABLES (THE 5 MAGNETS)
# A SpinNode is the simplest variable: it can be +1 or -1.
nodes = [SpinNode() for _ in range(5)]

# 3. DEFINE THE EBM (THE "ENERGY LANDSCAPE")
# Define the connections (edges): node 0 connects to 1, 1 to 2, etc.
edges = [(nodes[i], nodes[i+1]) for i in range(4)]

# Define the "physics" (the parameters)
# We set all 'biases' to 0 (no magnet prefers up or down)
biases = jnp.zeros((5,))
# We set all 'weights' to 0.5 (neighbors *want* to be the same)
weights = jnp.ones((4,)) * 0.5 

# Create the EBM object
model = IsingEBM(nodes, edges, biases, weights, beta=1.0)

# 4. DEFINE THE SAMPLING STRATEGY (THE "BLOCKS")
# We can't update neighbors at the same time.
# So, we create two blocks:
# Block 1: All the "even" nodes (0, 2, 4)
# Block 2: All the "odd" nodes (1, 3)
free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]

# 5. DEFINE THE PROGRAM
# This object bundles the model (what) with the strategy (how).
program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

# 6. RUN THE SAMPLER
# We tell it to "warm up" (jiggle the magnets randomly)
# and then take 1000 samples.
key = jax.random.key(0)

# This runs the Block Gibbs sampling and finds the low-energy states.
# The `samples` will be a list of states,
# most of which will be [1, 1, 1, 1, 1] or [-1, -1, -1, -1, -1].
#init_state = {n: jnp.int8(1) for n in nodes}  # or use hinton_init(key, nodes) if it returns spins
#init_state = [jnp.ones(len(block.nodes), dtype=jnp.int8) for block in program.gibbs_spec.free_blocks]

# right before creating schedule / samples
k_init, key = jax.random.split(key, 2)
init_state = hinton_init(k_init, model, free_blocks, ())


schedule = SamplingSchedule(n_warmup=100, n_samples=1000, steps_per_sample=2)
samples = sample_states(key, program, schedule, init_state, [], [Block(nodes)])

print(samples)