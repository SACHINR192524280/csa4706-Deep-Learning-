import numpy as np

def run(method, steps=100, lr=0.1):
    """
    Runs a simple optimization to minimize f(x) = (x - 3)^2
    using different optimization methods.
    """
    x = 0.0          # Initial position
    velocity = 0.0   # For Momentum
    m = 0.0          # First moment for Adam
    v = 0.0          # Second moment for Adam

    for t in range(1, steps + 1):
        # Gradient of f(x) = (x - 3)^2 is g = 2*(x - 3)
        g = 2 * (x - 3)

        if method == "Momentum":
            velocity = 0.9 * velocity + g
            x -= lr * velocity

        elif method == "Adam":
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            # Bias correction
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            x -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        else:  # GD or SGD (same here since no stochasticity)
            x -= lr * g

    return x, (x - 3) ** 2


# Run all methods and print results
for name in ["GD", "SGD", "Momentum", "Adam"]:
    x, loss = run(name)
    print(f"{name} -> x: {round(x, 4)}, loss: {round(loss, 8)}")
