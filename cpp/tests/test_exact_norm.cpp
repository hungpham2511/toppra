#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <toppra/algorithm/toppra.hpp>
#include <toppra/constraint/cartesian_acceleration_norm.hpp>
#include <toppra/constraint/linear_joint_acceleration.hpp>
#include <toppra/geometric_path/piecewise_poly_path.hpp>
#include <toppra/parametrizer/const_accel.hpp>
#include <toppra/solver/seidel.hpp>
#include <toppra/toppra.hpp>

#include "gtest/gtest.h"

namespace {

const double kPi = std::acos(-1.0);

using toppra::Matrix;
using toppra::value_type;
using toppra::Vector;
using toppra::Vectors;

/// Frame velocity v and acceleration a for joint state (q, qd, qdd).
using Kinematics = std::function<void(const Vector& q, const Vector& qd,
                                      const Vector& qdd, Vector& v, Vector& a)>;

/// A point robot: the joints are the coordinates of the frame origin.
void pointRobot(const Vector&, const Vector& qd, const Vector& qdd, Vector& v,
                Vector& a) {
  v.setZero(6);
  a.setZero(6);
  v.head(qd.size()) = qd;
  a.head(qdd.size()) = qdd;
}

/// A one-joint arm of radius r turning about the z axis.
Kinematics arm(value_type r) {
  return
      [r](const Vector& q, const Vector& qd, const Vector& qdd, Vector& v, Vector& a) {
        const value_type c = std::cos(q[0]), s = std::sin(q[0]);
        v.setZero(6);
        a.setZero(6);
        v << -r * s * qd[0], r * c * qd[0], 0, 0, 0, qd[0];
        a << -r * c * qd[0] * qd[0] - r * s * qdd[0],
            -r * s * qd[0] * qd[0] + r * c * qdd[0], 0, 0, 0, qdd[0];
      };
}

class AccelerationNorm : public toppra::constraint::CartesianAccelerationNorm {
 public:
  AccelerationNorm(Kinematics kinematics, value_type limit, int sides)
      : CartesianAccelerationNorm(translational(), limit, sides),
        m_kinematics(std::move(kinematics)) {}

  static Matrix translational() {
    Matrix S = Matrix::Zero(6, 6);
    S.topLeftCorner(3, 3).setIdentity();
    return S;
  }

 protected:
  void computeVelocityAndAcceleration(const Vector& q, const Vector& qd,
                                      const Vector& qdd, Vector& v,
                                      Vector& a) override {
    m_kinematics(q, qd, qdd, v, a);
  }

 private:
  Kinematics m_kinematics;
};

/// The joint path q(s) = s on [0, angle].
toppra::GeometricPathPtr turn(value_type angle) {
  Matrix coeff(2, 1);
  coeff << 1, 0;
  return std::make_shared<toppra::PiecewisePolyPath>(toppra::Matrices{coeff},
                                                     std::vector<value_type>{0, angle});
}

/// A planar curve with mixed tangential and centripetal accelerations.
toppra::GeometricPathPtr curve() {
  Vector p0(2), p1(2), p2(2), v0(2), v1(2), v2(2);
  p0 << 0, 0;
  p1 << 1, 2;
  p2 << 2, 0;
  v0 << 0, 0;
  v1 << 1, 1;
  v2 << 0, 0;
  return std::make_shared<toppra::PiecewisePolyPath>(
      toppra::PiecewisePolyPath::CubicHermiteSpline({p0, p1, p2}, {v0, v1, v2},
                                                    {0, 1, 2}));
}

struct Result {
  toppra::ParametrizationData data;
  toppra::solver::Seidel::NormCutStats stats;
  value_type duration;
  double seconds;
};

Result solve(const toppra::GeometricPathPtr& path, const Kinematics& kinematics,
             value_type limit, int sides, bool exact, int intervals) {
  auto constraint = std::make_shared<AccelerationNorm>(kinematics, limit, sides);
  constraint->exactNorm(exact);
  auto solver = std::make_shared<toppra::solver::Seidel>();
  toppra::algorithm::TOPPRA algo({constraint}, path);
  algo.solver(solver);
  algo.setN(intervals);
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(algo.computePathParametrization(0, 0), toppra::ReturnCode::OK);
  const std::chrono::duration<double> elapsed =
      std::chrono::steady_clock::now() - start;
  Result result;
  result.data = algo.getParameterizationData();
  result.stats = solver->normCutStats();
  toppra::parametrizer::ConstAccel trajectory(path, result.data.gridpoints,
                                              result.data.parametrization);
  EXPECT_TRUE(trajectory.validate());
  result.duration = trajectory.pathInterval()[1];
  result.seconds = elapsed.count();
  return result;
}

/// The largest acceleration norm divided by the limit at the grid points, where
/// each interval is entered and left with its constant path acceleration.
value_type peakAtGridPoints(const Result& result, const toppra::GeometricPathPtr& path,
                            const Kinematics& kinematics, value_type limit) {
  const Vector& s = result.data.gridpoints;
  const Vector& x = result.data.parametrization;
  value_type peak = 0;
  Vector v, a;
  for (Eigen::Index i = 0; i + 1 < s.size(); ++i) {
    const value_type u = (x[i + 1] - x[i]) / (2 * (s[i + 1] - s[i]));
    for (Eigen::Index j : {i, i + 1}) {
      const Vector q = path->eval_single(s[j], 0), qs = path->eval_single(s[j], 1),
                   qss = path->eval_single(s[j], 2);
      kinematics(q, qs * std::sqrt(std::max(x[j], 0.)), qss * x[j] + qs * u, v, a);
      peak = std::max(peak, a.head<3>().norm() / limit);
    }
  }
  return peak;
}

/// Rest to rest along an arc of `angle` (at least pi / 2) of radius r, with the
/// acceleration limited to A: x = A sin(2 s) / r until the speed reaches
/// sqrt(A r), at s = pi / 4.
value_type circleDuration(value_type r, value_type A, value_type angle) {
  // integral of sin(t)^(-1/2) over [0, pi / 2], halved.
  const value_type ramp =
      std::tgamma(0.25) * std::tgamma(0.5) / (4 * std::tgamma(0.75));
  return std::sqrt(r / A) * (2 * ramp + angle - kPi / 2);
}

}  // namespace

TEST(ExactNorm, RequiresNormBound) {
  Vector lower(1), upper(1);
  lower << -1;
  upper << 1;
  toppra::constraint::LinearJointAcceleration joint(lower, upper);
  EXPECT_FALSE(joint.hasNormBound());
  EXPECT_THROW(joint.exactNorm(true), std::logic_error);
  EXPECT_NO_THROW(joint.exactNorm(false));

  AccelerationNorm cartesian(pointRobot, 1., 16);
  EXPECT_TRUE(cartesian.hasNormBound());
  EXPECT_FALSE(cartesian.exactNorm());
  cartesian.exactNorm(true);
  EXPECT_TRUE(cartesian.exactNorm());
}

TEST(ExactNorm, CircleIndependentOfSides) {
  // Rest to rest around a circle at the acceleration limit, where every
  // polygon loses time: with the exact norm, the duration does not depend on
  // the polygon, the limit holds at the grid points to the cut tolerance, and
  // the cuts are few.
  const value_type r = 0.5, limit = 2.;
  const toppra::GeometricPathPtr path = turn(2 * kPi);
  const Kinematics kinematics = arm(r);
  const value_type tolerance = toppra::solver::Seidel().normTolerance();
  value_type reference = 0;
  for (int sides : {4, 8, 16, 32, 64}) {
    const Result polygon = solve(path, kinematics, limit, sides, false, 200);
    const Result exact = solve(path, kinematics, limit, sides, true, 200);
    if (sides == 4) reference = exact.duration;
    EXPECT_NEAR(exact.duration, reference, 1e-9 * reference) << "sides " << sides;
    EXPECT_LT(exact.duration, polygon.duration) << "sides " << sides;
    EXPECT_LE(peakAtGridPoints(exact, path, kinematics, limit), 1 + tolerance + 1e-12)
        << "sides " << sides;
    EXPECT_EQ(polygon.stats.solves, 0u);
    EXPECT_EQ(exact.stats.unconverged, 0u) << "sides " << sides;
    EXPECT_LE(exact.stats.maxCuts, 4u) << "sides " << sides;
    EXPECT_LE(exact.stats.cuts, 3 * exact.stats.solves) << "sides " << sides;
  }
}

TEST(ExactNorm, CircleClosedForm) {
  // The discretization errs by c / n + d / n^1.5 + ..., n the number of
  // intervals, the second term from the start at rest where the speed grows as
  // the square root of s. Extrapolated from three grids, the duration meets the
  // closed form.
  const value_type r = 0.5, limit = 2.;
  const toppra::GeometricPathPtr path = turn(2 * kPi);
  const value_type expected = circleDuration(r, limit, 2 * kPi);
  for (int sides : {4, 16, 64}) {
    value_type T[3];
    for (int k = 0; k < 3; ++k)
      T[k] = solve(path, arm(r), limit, sides, true, 1000 << k).duration;
    EXPECT_NEAR(T[0], expected, 5e-4 * expected) << "sides " << sides;
    // Eliminate c, then d.
    const value_type T01 = 2 * T[1] - T[0], T12 = 2 * T[2] - T[1],
                     q = 2 * std::sqrt(2.);
    const value_type extrapolated = (q * T12 - T01) / (q - 1);
    EXPECT_NEAR(extrapolated, expected, 1e-6 * expected) << "sides " << sides;
  }
}

TEST(ExactNorm, MixedAccelerations) {
  // Along a curve with mixed tangential and centripetal accelerations, the
  // exact norm is never more conservative than a fine inner polygon, and holds
  // at the grid points.
  const value_type limit = 2.;
  const toppra::GeometricPathPtr path = curve();
  const value_type tolerance = toppra::solver::Seidel().normTolerance();
  const Result polygon = solve(path, pointRobot, limit, 32, false, 200);
  value_type reference = 0;
  for (int sides : {4, 16, 32}) {
    const Result exact = solve(path, pointRobot, limit, sides, true, 200);
    if (sides == 4) reference = exact.duration;
    EXPECT_LT(exact.duration, polygon.duration) << "sides " << sides;
    EXPECT_NEAR(exact.duration, reference, 1e-9 * reference) << "sides " << sides;
    EXPECT_LE(peakAtGridPoints(exact, path, pointRobot, limit), 1 + tolerance + 1e-12)
        << "sides " << sides;
    EXPECT_EQ(exact.stats.unconverged, 0u) << "sides " << sides;
    EXPECT_LE(exact.stats.maxCuts, 8u) << "sides " << sides;
    EXPECT_LE(exact.stats.cuts, 3 * exact.stats.solves) << "sides " << sides;
  }
}

TEST(ExactNorm, OffReproducesPolygon) {
  // Setting and clearing the flag leaves the polygon's result unchanged, bit
  // for bit.
  const value_type limit = 2.;
  const toppra::GeometricPathPtr path = curve();
  auto constraint = std::make_shared<AccelerationNorm>(pointRobot, limit, 16);
  toppra::algorithm::TOPPRA plain({constraint}, path);
  plain.setN(200);
  ASSERT_EQ(plain.computePathParametrization(0, 0), toppra::ReturnCode::OK);
  const Vector expected = plain.getParameterizationData().parametrization;

  constraint->exactNorm(true);
  constraint->exactNorm(false);
  toppra::algorithm::TOPPRA toggled({constraint}, path);
  toggled.setN(200);
  ASSERT_EQ(toggled.computePathParametrization(0, 0), toppra::ReturnCode::OK);
  const Vector& x = toggled.getParameterizationData().parametrization;
  ASSERT_EQ(x.size(), expected.size());
  for (Eigen::Index i = 0; i < x.size(); ++i) EXPECT_EQ(x[i], expected[i]);
}

TEST(ExactNorm, CutsAreBounded) {
  const value_type r = 0.5, limit = 2.;
  const toppra::GeometricPathPtr path = turn(2 * kPi);
  for (int cuts : {1, 2}) {
    auto constraint = std::make_shared<AccelerationNorm>(arm(r), limit, 4);
    constraint->exactNorm(true);
    auto solver = std::make_shared<toppra::solver::Seidel>();
    solver->maxNormCuts(cuts);
    toppra::algorithm::TOPPRA algo({constraint}, path);
    algo.solver(solver);
    algo.setN(200);
    algo.computePathParametrization(0, 0);
    EXPECT_LE(solver->normCutStats().maxCuts, static_cast<std::size_t>(cuts));
  }
  toppra::solver::Seidel solver;
  EXPECT_THROW(solver.maxNormCuts(-1), std::invalid_argument);
  EXPECT_THROW(solver.normTolerance(0), std::invalid_argument);
}
