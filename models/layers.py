import jax
import jax.numpy as jnp


def dropout(keep_probability: float):
    """Create a dropout layer that can be disabled for deterministic evaluation."""
    if not 0.0 < keep_probability <= 1.0:
        raise ValueError("dropout keep probability must be in (0, 1].")

    def init_fun(rng, input_shape):
        return input_shape, ()

    def apply_fun(params, inputs, rng=None, deterministic: bool = False, **kwargs):
        if deterministic or keep_probability == 1.0:
            return inputs
        if rng is None:
            raise ValueError("dropout requires an RNG key during training.")
        keep = jax.random.bernoulli(rng, keep_probability, inputs.shape)
        return jnp.where(keep, inputs / keep_probability, 0)

    return init_fun, apply_fun
