"""Run the rod and articulated examples with the JAX extra."""

import jax
import jax.numpy as jnp
from mechanisms import articulated, bending_rod, simulate

if __name__ == "__main__":
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        for build in (bending_rod, articulated):
            print(build.__name__, simulate(build(), "jax", jnp.asarray).state.q[:, -1])
