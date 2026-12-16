#include "toppra/constraint.hpp"
#include <toppra/constraint/linear_joint_velocity.hpp>
#include <toppra/constraint/linear_joint_acceleration.hpp>
#include <toppra/algorithm/toppra.hpp>

#ifdef BUILD_WITH_PINOCCHIO
#include <toppra/constraint/joint_torque/pinocchio.hpp>
#include <toppra/constraint/cartesian_velocity_norm/pinocchio.hpp>
#include <pinocchio/multibody/sample-models.hpp>
#endif

#include <toppra/geometric_path.hpp>
#include <toppra/geometric_path/piecewise_poly_path.hpp>

#include "gtest/gtest.h"

class Constraint : public testing::Test {
public:
  Constraint() : path(constructPath()) {

    // path has the equation: 0 * x ^ 3 + 1 * x ^ 2 + 2 x ^ 1 + 3
  }

  toppra::PiecewisePolyPath constructPath() {
    toppra::Matrix coeff{4, 6};
    coeff.colwise() = toppra::Vector::LinSpaced(4, 0, 3);
    toppra::Matrices coefficents = {coeff, coeff};
    toppra::PiecewisePolyPath p =
        toppra::PiecewisePolyPath(coefficents, std::vector<double>{0, 1, 2});
    return p;
  }

  toppra::PiecewisePolyPath path;
};

TEST_F(Constraint, LinearJointVelocity) {
  using namespace toppra;
  int nDof = path.dof();
  Vector lb (-Vector::Ones(nDof)),
         ub ( Vector::Ones(nDof));
  constraint::LinearJointVelocity ljv (lb, ub);
  ljv.discretizationType(toppra::Collocation);

  EXPECT_TRUE(ljv.constantF());
  EXPECT_EQ(ljv.discretizationType(), Collocation);
  EXPECT_EQ(ljv.nbConstraints(), 0);
  EXPECT_EQ(ljv.nbVariables(), 0);

  int N = 10;
  Vector gridpoints;
  {
    Bound I (path.pathInterval());
    gridpoints = toppra::Vector::LinSpaced (N, I[0], I[1]);
  }
  {
    Vectors a, b, c, g;
    Matrices F;
    Bounds ub, xb;
    ljv.allocateParams(gridpoints.size(), a, b, c, F, g, ub, xb);
    EXPECT_EQ(a .size(), 0);
    EXPECT_EQ(b .size(), 0);
    EXPECT_EQ(c .size(), 0);
    EXPECT_EQ(F .size(), 0);
    EXPECT_EQ(g .size(), 0);
    EXPECT_EQ(ub.size(), 0);
    EXPECT_EQ(xb.size(), N);
    ljv.computeParams(path, gridpoints, a, b, c, F, g, ub, xb);
  }
}

namespace {
/// Acceleration limits scaled by (1 + k * s) along the path.
class LinearJointAccelerationVarying : public toppra::constraint::LinearJointAcceleration {
public:
  LinearJointAccelerationVarying(const toppra::Vector& lower, const toppra::Vector& upper,
      toppra::value_type k)
    : LinearJointAcceleration((int)lower.size()), m_lower0(lower), m_upper0(upper), m_k(k) {}

protected:
  void computeAccelerationLimits(toppra::value_type s) override
  {
    m_lower = m_lower0 * (1 + m_k * s);
    m_upper = m_upper0 * (1 + m_k * s);
  }

private:
  toppra::Vector m_lower0, m_upper0;
  toppra::value_type m_k;
};

/// Velocity limits scaled by (1 + s) along the path.
class LinearJointVelocityVarying : public toppra::constraint::LinearJointVelocity {
public:
  LinearJointVelocityVarying(const toppra::Vector& upper)
    : LinearJointVelocity((int)upper.size()), m_upper0(upper) {}

protected:
  void computeVelocityLimits(toppra::value_type s) override
  {
    m_upper = m_upper0 * (1 + s);
    m_lower = -m_upper;
  }

private:
  toppra::Vector m_upper0;
};
} // namespace

TEST(VaryingConstraint, ConstructorsDoNotThrow) {
  // The protected constructors used to check uninitialized limits.
  for (int nDof = 1; nDof < 10; ++nDof) {
    for (int r = 0; r < 50; ++r) {
      toppra::Vector ones (toppra::Vector::Ones(nDof));
      EXPECT_NO_THROW(LinearJointAccelerationVarying acc (-ones, ones, 1.));
      EXPECT_NO_THROW(LinearJointVelocityVarying vel {ones});
    }
  }
}

TEST_F(Constraint, LinearJointAccelerationVarying) {
  using namespace toppra;
  int nDof = path.dof();
  Vector lb (-2 * Vector::Ones(nDof)),
         ub ( 3 * Vector::Ones(nDof));
  constraint::LinearJointAcceleration constant (lb, ub);
  // Limits that do not vary must give the same parameters as the constant constraint.
  LinearJointAccelerationVarying varying (lb, ub, 0.);
  EXPECT_TRUE(constant.constantF());
  EXPECT_FALSE(varying.constantF());
  EXPECT_EQ(varying.nbConstraints(), 2 * nDof);
  EXPECT_EQ(varying.nbVariables(), nDof);

  int N = 10;
  Bound I (path.pathInterval());
  Vector gridpoints = Vector::LinSpaced (N, I[0], I[1]);

  for (DiscretizationType disc : { Collocation, Interpolation }) {
    constant.discretizationType(disc);
    varying.discretizationType(disc);
    Vectors a0, b0, c0, g0, a1, b1, c1, g1;
    Matrices F0, F1;
    Bounds ub0, xb0, ub1, xb1;
    constant.computeParams(path, gridpoints, a0, b0, c0, F0, g0, ub0, xb0);
    varying .computeParams(path, gridpoints, a1, b1, c1, F1, g1, ub1, xb1);
    ASSERT_EQ(F0.size(), 1);
    ASSERT_EQ(F1.size(), N);
    ASSERT_EQ(g1.size(), N);
    for (int i = 0; i < N; ++i) {
      EXPECT_TRUE(a1[i].isApprox(a0[i])) << "disc " << disc << ", i " << i;
      EXPECT_TRUE(b1[i].isApprox(b0[i])) << "disc " << disc << ", i " << i;
      EXPECT_TRUE(c1[i].isApprox(c0[i])) << "disc " << disc << ", i " << i;
      EXPECT_TRUE(F1[i].isApprox(F0[0])) << "disc " << disc << ", i " << i;
      EXPECT_TRUE(g1[i].isApprox(g0[0])) << "disc " << disc << ", i " << i;
    }
  }

  // Limits that vary must appear in g at each gridpoint.
  LinearJointAccelerationVarying varying2 (lb, ub, 1.);
  varying2.discretizationType(Collocation);
  Vectors a, b, c, g;
  Matrices F;
  Bounds ubs, xbs;
  varying2.computeParams(path, gridpoints, a, b, c, F, g, ubs, xbs);
  for (int i = 0; i < N; ++i) {
    value_type scale = 1 + gridpoints[i];
    EXPECT_TRUE(g[i].head(nDof).isApprox( ub * scale)) << i;
    EXPECT_TRUE(g[i].tail(nDof).isApprox(-lb * scale)) << i;
  }
}

TEST_F(Constraint, LinearJointAccelerationVaryingBadLimits) {
  using namespace toppra;
  int nDof = path.dof();
  // Lower limit becomes greater than the upper limit for s > 0.
  LinearJointAccelerationVarying varying (Vector::Ones(nDof), Vector::Ones(nDof), -1.);
  Vectors a, b, c, g;
  Matrices F;
  Bounds ubs, xbs;
  Bound I (path.pathInterval());
  Vector gridpoints = Vector::LinSpaced (10, I[0], I[1]);
  // (1 - s) * 1 for both, so lower == upper: valid.
  EXPECT_NO_THROW(varying.computeParams(path, gridpoints, a, b, c, F, g, ubs, xbs));

  class Inverted : public LinearJointAccelerationVarying {
  public:
    using LinearJointAccelerationVarying::LinearJointAccelerationVarying;
  protected:
    void computeAccelerationLimits(value_type s) override
    {
      LinearJointAccelerationVarying::computeAccelerationLimits(s);
      if (s > 0.5) std::swap(m_lower, m_upper);
    }
  } inverted (-Vector::Ones(nDof), Vector::Ones(nDof), 0.);
  EXPECT_THROW(inverted.computeParams(path, gridpoints, a, b, c, F, g, ubs, xbs),
      std::invalid_argument);
}

TEST_F(Constraint, LinearJointAccelerationVaryingTOPPRA) {
  using namespace toppra;
  int nDof = path.dof();
  Vector lb (-Vector::Ones(nDof)),
         ub ( Vector::Ones(nDof));
  value_type k = 2.;
  GeometricPathPtr pathPtr = std::make_shared<PiecewisePolyPath>(path);

  auto vel = std::make_shared<constraint::LinearJointVelocity>(-10 * ub, 10 * ub);
  auto varying = std::make_shared<LinearJointAccelerationVarying>(lb, ub, k);
  varying->discretizationType(Collocation);
  algorithm::TOPPRA problem ({ vel, varying }, pathPtr);
  problem.setN(50);
  ASSERT_EQ(problem.computePathParametrization(0, 0), ReturnCode::OK);
  const auto& data = problem.getParameterizationData();

  // The varying limits hold at each gridpoint.
  for (Eigen::Index i = 0; i + 1 < data.gridpoints.size(); ++i) {
    value_type s = data.gridpoints[i];
    value_type x = data.parametrization[i];
    value_type u = (data.parametrization[i + 1] - x)
      / (2 * (data.gridpoints[i + 1] - s));
    Vector qdd = path.eval_single(s, 1) * u + path.eval_single(s, 2) * x;
    EXPECT_TRUE((qdd.array() <= ub.array() * (1 + k * s) + 1e-8).all()) << "s = " << s;
    EXPECT_TRUE((qdd.array() >= lb.array() * (1 + k * s) - 1e-8).all()) << "s = " << s;
  }

  // Limits that only grow along the path give a faster parametrization than
  // the constant limits they start from.
  auto constant = std::make_shared<constraint::LinearJointAcceleration>(lb, ub);
  constant->discretizationType(Collocation);
  algorithm::TOPPRA problem0 ({ vel, constant }, pathPtr);
  problem0.setN(50);
  ASSERT_EQ(problem0.computePathParametrization(0, 0), ReturnCode::OK);
  const auto& data0 = problem0.getParameterizationData();
  for (Eigen::Index i = 0; i < data.parametrization.size(); ++i)
    EXPECT_GE(data.parametrization[i], data0.parametrization[i] - 1e-8) << i;
  EXPECT_GT(data.parametrization.sum(), data0.parametrization.sum());
}

#ifdef BUILD_WITH_PINOCCHIO
TEST_F(Constraint, jointTorquePinocchio) {
  using namespace toppra;
  typedef constraint::jointTorque::Pinocchio<> JointTorque;

  JointTorque::Model model;
  pinocchio::buildModels::manipulator(model);

  Vector frictions (Vector::Constant(model.nv, 0.001));
  JointTorque constraint (model, frictions);

  EXPECT_EQ(constraint.nbVariables(), model.nv);
  EXPECT_EQ(constraint.nbConstraints(), 2*model.nv);

  int N = 10;
  Vector gridpoints;
  {
    Bound I (path.pathInterval());
    gridpoints = toppra::Vector::LinSpaced (N, I[0], I[1]);
  }

  {
    Vectors a, b, c, g;
    Matrices F;
    Bounds ub, xb;
    constraint.computeParams(path, gridpoints, a, b, c, F, g, ub, xb);
  }
}

TEST_F(Constraint, cartesianVelocityNormPinocchio) {
  using namespace toppra;
  typedef constraint::cartesianVelocityNorm::Pinocchio<> CartesianVelocityNorm;

  CartesianVelocityNorm::Model model;
  pinocchio::buildModels::manipulator(model);

  toppra::Matrix S(6,6);
  S.setZero();
  S.diagonal().head<3>().setOnes();

  CartesianVelocityNorm constraint (model, S, 1., model.getFrameId("effector_body"));

  EXPECT_EQ(constraint.nbVariables(), 1);
  EXPECT_EQ(constraint.nbConstraints(), 1);

  int N = 10;
  Vector gridpoints;
  {
    Bound I (path.pathInterval());
    gridpoints = toppra::Vector::LinSpaced (N, I[0], I[1]);
  }

  {
    Vectors a, b, c, g;
    Matrices F;
    Bounds ub, xb;
    constraint.computeParams(path, gridpoints, a, b, c, F, g, ub, xb);
  }
}
#endif
