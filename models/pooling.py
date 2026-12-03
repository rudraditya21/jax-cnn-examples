from jax.example_libraries import stax


def global_avg_pool():
    """Average each feature map over its full spatial dimensions."""

    def layer(input_shape):
        _, height, width, _ = input_shape
        return stax.AvgPool((height, width), strides=(1, 1), padding="VALID")

    return stax.shape_dependent(layer)
