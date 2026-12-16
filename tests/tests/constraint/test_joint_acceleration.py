import pytest
import numpy as np
import numpy.testing as npt
import toppra as ta
import toppra.constraint as constraint
from toppra.constants import JACC_MAXU


@pytest.fixture(params=[1, 2, 6, '6d'], name='accel_constraint_setup')
def create_acceleration_pc_fixtures(request):
    """ Parameterized Acceleration path constraint.

    Return:
    -------
      data: A tuple. Contains path, ss, alim.
      pc: A `PathConstraint`.
    """
    dof = request.param
    if dof == 1:  # Scalar
        pi = ta.PolynomialPath([1, 2, 3])  # 1 + 2s + 3s^2
        ss = np.linspace(0, 1, 3)
        alim = (np.r_[-1., 1]).reshape(1, 2)  # Scalar case
        accel_const = constraint.JointAccelerationConstraint(alim, constraint.DiscretizationType.Collocation)
        data = (pi, ss, alim)
        return data, accel_const

    if dof == 2:
        coeff = [[1., 2, 3, 0.0], [-2., -3., 4., 5.]]
        pi = ta.PolynomialPath(coeff)
        ss = np.linspace(0, 0.75, 4)
        alim = np.array([[-1., 2], [-2., 2]])
        accel_const = constraint.JointAccelerationConstraint(alim, constraint.DiscretizationType.Collocation)
        data = (pi, ss, alim)
        return data, accel_const

    if dof == 6:
        np.random.seed(10)
        N = 20
        way_pts = np.random.randn(10, 6)
        pi = ta.SplineInterpolator(np.linspace(0, 1, 10), way_pts)
        ss = np.linspace(0, 1, N + 1)
        vlim_ = np.random.rand(6)
        alim = np.vstack((-vlim_, vlim_)).T
        accel_const = constraint.JointAccelerationConstraint(alim, constraint.DiscretizationType.Collocation)
        data = (pi, ss, alim)
        return data, accel_const

    if dof == '6d':
        np.random.seed(10)
        N = 20
        way_pts = np.random.randn(10, 6)
        pi = ta.SplineInterpolator(np.linspace(0, 1, 10), way_pts)
        ss = np.linspace(0, 1, N + 1)
        alim_s = np.random.rand(6)
        alim = np.vstack((-alim_s, alim_s)).T
        accel_const = constraint.JointAccelerationConstraint(alim_s, constraint.DiscretizationType.Collocation)
        data = (pi, ss, alim)
        return data, accel_const


def test_constraint_type(accel_constraint_setup):
    """ Syntactic correct.
    """
    data, pc = accel_constraint_setup
    assert pc.get_constraint_type() == constraint.ConstraintType.CanonicalLinear


def test_constraint_params(accel_constraint_setup):
    """ Test constraint satisfaction with cvxpy.
    """
    (path, ss, alim), accel_const = accel_constraint_setup

    # An user of the class
    a, b, c, F, g, ubound, xbound = accel_const.compute_constraint_params(path, ss)
    assert xbound is None

    N = ss.shape[0] - 1
    dof = path.dof

    ps = path(ss, 1)
    pss = path(ss, 2)

    F_actual = np.vstack((np.eye(dof), - np.eye(dof)))
    g_actual = np.hstack((alim[:, 1], - alim[:, 0]))

    npt.assert_allclose(F, F_actual)
    npt.assert_allclose(g, g_actual)
    for i in range(0, N + 1):
        npt.assert_allclose(a[i], ps[i])
        npt.assert_allclose(b[i], pss[i])
        npt.assert_allclose(c[i], np.zeros_like(ps[i]))
        assert ubound is None
        assert xbound is None


def test_wrong_dimension(accel_constraint_setup):
    _, path_constraint = accel_constraint_setup
    path_wrongdim = ta.SplineInterpolator(np.linspace(0, 1, 5), np.random.randn(5, 10))
    with pytest.raises(ValueError) as e_info:
        path_constraint.compute_constraint_params(path_wrongdim, np.r_[0, 0.5, 1], 1.0)
    assert e_info.value.args[0] == "Wrong dimension: constraint dof ({:d}) not equal to path dof ({:d})".format(
        path_constraint.get_dof(), 10
    )




@pytest.fixture(name="varying_setup")
def create_varying_setup():
    np.random.seed(0)
    path = ta.SplineInterpolator(np.linspace(0, 1, 5), np.random.randn(5, 3))
    ss = np.linspace(0, 1, 21)
    alim = np.array([[-2.0, 2.0], [-3.0, 3.0], [-1.0, 1.5]])
    return path, ss, alim


@pytest.mark.parametrize("disc", [constraint.DiscretizationType.Collocation,
                                  constraint.DiscretizationType.Interpolation])
def test_varying_constant_limits_match_constant(varying_setup, disc):
    """Limits that do not vary give the same parameters as JointAccelerationConstraint."""
    path, ss, alim = varying_setup
    const = constraint.JointAccelerationConstraint(alim, disc)
    varying = constraint.JointAccelerationConstraintVarying(lambda s: alim, disc)
    assert not varying.identical
    p_const = const.compute_constraint_params(path, ss)
    p_vary = varying.compute_constraint_params(path, ss)
    for i in range(3):  # a, b, c
        npt.assert_allclose(p_vary[i], p_const[i])
    F, g = p_vary[3], p_vary[4]
    assert F.shape[0] == ss.shape[0] and g.shape[0] == ss.shape[0]
    for k in range(ss.shape[0]):
        npt.assert_allclose(F[k], p_const[3])
        npt.assert_allclose(g[k], p_const[4])
    assert p_vary[5] is None and p_vary[6] is None


def test_varying_limits_in_g(varying_setup):
    path, ss, alim = varying_setup
    dof = path.dof
    varying = constraint.JointAccelerationConstraintVarying(
        lambda s: alim * (1 + s), constraint.DiscretizationType.Collocation)
    _, _, _, F, g, _, _ = varying.compute_constraint_params(path, ss)
    for k, s in enumerate(ss):
        npt.assert_allclose(F[k], np.vstack((np.eye(dof), -np.eye(dof))))
        npt.assert_allclose(g[k, :dof], alim[:, 1] * (1 + s))
        npt.assert_allclose(g[k, dof:], -alim[:, 0] * (1 + s))


def test_varying_symmetric_limits(varying_setup):
    """A (dof,) array means symmetric limits, as for JointAccelerationConstraint."""
    path, ss, _ = varying_setup
    sym = np.array([1.0, 2.0, 3.0])
    a = constraint.JointAccelerationConstraintVarying(lambda s: sym)
    b = constraint.JointAccelerationConstraintVarying(lambda s: np.vstack((-sym, sym)).T)
    assert a.get_dof() == 3
    npt.assert_allclose(a.compute_constraint_params(path, ss)[4],
                        b.compute_constraint_params(path, ss)[4])


def test_varying_default_discretization():
    varying = constraint.JointAccelerationConstraintVarying(lambda s: np.ones(2))
    assert varying.get_discretization_type() == constraint.DiscretizationType.Interpolation


@pytest.mark.parametrize("bad", [
    lambda s: np.array([[1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0]]) if s > 0.5 else np.ones(3),
    lambda s: np.full((3, 2), np.nan) if s > 0.5 else np.ones(3),
    lambda s: np.ones((3, 3)) if s > 0.5 else np.ones(3),
    lambda s: np.ones(4) if s > 0.5 else np.ones(3),
])
def test_varying_bad_limits(varying_setup, bad):
    path, ss, _ = varying_setup
    varying = constraint.JointAccelerationConstraintVarying(bad)
    with pytest.raises(ValueError):
        varying.compute_constraint_params(path, ss)


def test_varying_wrong_dimension(varying_setup):
    _, _, alim = varying_setup
    varying = constraint.JointAccelerationConstraintVarying(lambda s: alim)
    path_wrongdim = ta.SplineInterpolator(np.linspace(0, 1, 5), np.random.randn(5, 10))
    with pytest.raises(ValueError):
        varying.compute_constraint_params(path_wrongdim, np.r_[0, 0.5, 1])


def test_varying_toppra_respects_limits(varying_setup):
    """The parametrization satisfies the varying limits at each gridpoint."""
    path, _, alim = varying_setup
    ss = np.linspace(0, 1, 101)
    scale = lambda s: 1 + 2 * s
    pc_vel = constraint.JointVelocityConstraint(np.ones(3) * 3)
    pc_acc = constraint.JointAccelerationConstraintVarying(
        lambda s: alim * scale(s), constraint.DiscretizationType.Collocation)
    instance = ta.algorithm.TOPPRA([pc_vel, pc_acc], path, gridpoints=ss, solver_wrapper="seidel")
    sdd, sd, _, _ = instance.compute_parameterization(0, 0, return_data=True)
    assert sd is not None
    qdd = path(ss[:-1], 1) * sdd[:, None] + path(ss[:-1], 2) * sd[:-1, None] ** 2
    lim = np.array([alim * scale(s) for s in ss[:-1]])
    assert np.all(qdd <= lim[:, :, 1] + 1e-6)
    assert np.all(qdd >= lim[:, :, 0] - 1e-6)

    # Limits that only grow along the path give a faster parametrization than
    # the constant limits they start from.
    pc_const = constraint.JointAccelerationConstraint(alim, constraint.DiscretizationType.Collocation)
    instance0 = ta.algorithm.TOPPRA([pc_vel, pc_const], path, gridpoints=ss, solver_wrapper="seidel")
    _, sd0, _, _ = instance0.compute_parameterization(0, 0, return_data=True)
    assert np.all(sd >= sd0 - 1e-8)
    assert sd.sum() > sd0.sum()
