import jax
import jax.numpy as jnp
from jax.example_libraries import stax

from models.efficientnet import _depthwise_conv
from models.layers import dropout
from models.lenet import lenet5
from models.resnet import resnet18


def test_lenet5_forward_shape():
    init_fn, apply_fn = lenet5(num_classes=10)
    input_shape = (1, 32, 32, 1)
    output_shape, params = init_fn(jax.random.PRNGKey(0), input_shape)
    output = apply_fn(params, jnp.ones(input_shape, dtype=jnp.float32))

    assert output_shape == (1, 10)
    assert output.shape == (1, 10)


def test_resnet18_forward_shape_at_cifar_resolution():
    init_fn, apply_fn = resnet18(num_classes=10)
    input_shape = (1, 32, 32, 3)
    output_shape, params = init_fn(jax.random.PRNGKey(0), input_shape)
    output = apply_fn(params, jnp.ones(input_shape, dtype=jnp.float32))

    assert output_shape == (1, 10)
    assert output.shape == (1, 10)


def test_efficientnet_depthwise_conv_forward_shape():
    layer_init, layer_apply = _depthwise_conv()
    input_shape = (1, 8, 8, 3)
    output_shape, params = layer_init(jax.random.PRNGKey(0), input_shape)
    output = layer_apply(params, jnp.ones(input_shape, dtype=jnp.float32))

    assert params[0].shape == (3, 3, 1, 3)
    assert output_shape == input_shape
    assert output.shape == input_shape


def test_dropout_is_disabled_during_deterministic_evaluation():
    init_fn, apply_fn = stax.serial(dropout(0.5))
    input_value = jnp.ones((2, 4), dtype=jnp.float32)
    _, params = init_fn(jax.random.PRNGKey(0), input_value.shape)

    output = apply_fn(params, input_value, deterministic=True)

    assert jnp.array_equal(output, input_value)
