"""Test the computation of the reachable sets."""
import numpy as np
import pytest
import toppra
import toppra.algorithm as algo
import toppra.constraint as constraint


@pytest.mark.parametrize("gridpoints", [
    np.linspace(0, 1, 5),
    np.array([0, 0.1, 0.4, 1.0]),
], ids=["uniform", "non-uniform"])
def test_constant_acceleration(gridpoints):
    """From rest, with |sdd| <= 2, the reachable squared velocities are [0, 2 * 2 * s]."""
    path = toppra.SplineInterpolator([0, 1], [[0], [1]])
    pc_vel = constraint.JointVelocityConstraint([[-100, 100]])
    pc_acc = constraint.JointAccelerationConstraint([[-2, 2]])
    instance = algo.TOPPRA(
        [pc_vel, pc_acc], path, gridpoints=gridpoints, solver_wrapper="seidel")

    reachable_sets = instance.compute_reachable_sets(0, 0)

    np.testing.assert_allclose(reachable_sets[:, 0], 0, atol=1e-6)
    np.testing.assert_allclose(reachable_sets[:, 1], 4 * gridpoints, atol=1e-6)
