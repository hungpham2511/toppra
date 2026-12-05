#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>

#include <toppra/solver/seidel.hpp>
#include <toppra/solver/seidel-internal.hpp>
#include <toppra/constraint.hpp>

namespace toppra {
namespace solver {

namespace seidel {
const LpSol INFEASIBLE { false };

/// Compute value coeffs * [v 1] of a constraint.
/// handling infinite values for v as, when v[i] is +/- infinity,
/// c[i]*v[i] == 0 if v[i] == 0.
template<class Coeffs, class Vars>
typename Coeffs::Scalar value(const Eigen::MatrixBase<Coeffs>& coeffs,
    const Eigen::MatrixBase<Vars>& vars)
{
  static_assert(Coeffs::RowsAtCompileTime == 1
      && Vars::ColsAtCompileTime == 1
      && Coeffs::ColsAtCompileTime == Vars::RowsAtCompileTime + 1,
      "Size mismatch between coefficient (1x(N+1)) and vars (Nx1)");
  typename Coeffs::Scalar res = coeffs(coeffs.cols()-1);
  for (int i = 0; i < Vars::RowsAtCompileTime; ++i)
    res += (coeffs[i]==0 && !std::isfinite(vars[i]) ? 0 : coeffs[i]*vars[i]);
  return res;
}

namespace internal {
  // projective coefficients to the line
  // add respective coefficients to A_1d
  template<typename Derived, typename Derived2>
  inline void project_linear_constraint (const Eigen::MatrixBase<Derived>& Aj,
      const Vector2& d_tan, const Vector2& zero_prj,
      const Eigen::MatrixBase<Derived2>& Aj_1d_)
  {
    Derived2& Aj_1d = const_cast<Derived2&>(Aj_1d_.derived());
    Aj_1d <<
      Aj.template head<2>() * d_tan,
      value(Aj, zero_prj);
  }
}

#define TOPPRA_SEIDEL_LP2D(w,X)                         \
  TOPPRA_LOG_##w("Seidel LP 2D:\n"                      \
      << "v: " << v << '\n'                             \
      << "A:\n" << A << '\n'                            \
      << low[0] << "\t<= x[0] <= " << high[0] << '\n'    \
      << low[1] << "\t<= x[1] <= " << high[1] << '\n'    \
      << X);

LpSol solve_lp2d(const RowVector2& v, const Eigen::Ref<const MatrixX3>& A,
    const Vector2& low, const Vector2& high,
    MatrixX2& A_1d)
{
  assert(A_1d.rows() >= A.rows()+4);

  // number of working set recomputation
  unsigned int nrows = A.rows();
  Vector2 cur_optvar;

  // absolute bounds used in solving the 1 dimensional
  // optimization sub-problems. These bounds needs to be very
  // large, so that they are never active at the optimization
  // solution of these 1D subproblem..
  LpSol sol;

  // print all input to the algorithm
  TOPPRA_SEIDEL_LP2D(DEBUG, "");

  // handle fixed bounds (low, high). The following convention is
  // adhered to: fixed bounds are assigned the numbers: -1, -2, -3,
  // -4 according to the following order: low[0], high[0], low[1],
  // high[1].
  for (int i = 0; i < 2; ++i) {
    if (low[i] > high[i]) {
      // If the difference between low and high is sufficiently small, then
      // return infeasible.
      if (   low[i] - high[i] > std::max(2 * ABS_TOLERANCE,
            std::max(std::abs(low[i]),std::abs(high[i]))* REL_TOLERANCE)
          || low[i] == infinity
          || high[i] == -infinity) {
        TOPPRA_SEIDEL_LP2D(WARN,
            "-> incoherent bounds. high - low = " << (high - low).transpose());
        return INFEASIBLE;
      }
      // Otherwise, assume variable i is static. Thus we are left with a 1D LP.
      int j = 1-i;
      sol.optvar[i] = (low[i]+high[i])/2;
      A_1d.topRows(nrows) << A.col(j), A.col(2) + sol.optvar[i] * A.col(i);
      A_1d.middleRows<2>(nrows) << -1,   low[j],
                                    1, -high[j];

      LpSol1d sol_1d = solve_lp1d({ v[j], 0. }, A_1d.topRows(nrows+2));
      if (!sol_1d.feasible) {
        TOPPRA_SEIDEL_LP2D(WARN, "-> infeasible");
        return INFEASIBLE;
      }
      sol.optvar[j] = sol_1d.optvar;
      sol.feasible = true;
      sol.optval = v * sol.optvar;
      sol.active_c[0] = v[i] > 0 ? HIGH(i) : LOW(i);
      switch(sol_1d.active_c - nrows) {
        case 0: sol.active_c[1] = LOW (j); break;
        case 1: sol.active_c[1] = HIGH(j); break;
        default: sol.active_c[1] = sol_1d.active_c;
      }
      return sol;
    }

    cur_optvar[i]   = v[i] > 0 ? high[i] : low[i];
    sol.active_c[i] = v[i] > 0 ? HIGH(i) : LOW(i);
  }
  TOPPRA_LOG_DEBUG("cur_optvar = " << cur_optvar.transpose());

  // pre-process the inequalities, remove those that are redundant

  // handle other constraints in a, b, c
  for (int i = 0; i < nrows; ++i) {
    // if current optimal variable satisfies the i-th constraint, continue
    if (value(A.row(i), cur_optvar) < ABS_TOLERANCE)
      continue;
    // otherwise, project all constraints on the line defined by (a[i], b[i], c[i])
    sol.active_c[0] = i;
    // project the origin (0, 0) onto the new constraint
    // let ax + by + c=0 b the new constraint
    // let zero_prj be the projected point, one has
    //     zero_prj =  1 / (a^2 + b^2) [a  -b] [-c]
    //                                 [b   a] [ 0]
    // this can be derived using perpendicularity
    Vector2 zero_prj (A.row(i).head<2>());
    zero_prj *= - A(i,2) / zero_prj.squaredNorm();

    // Let x = zero_prj + d_tan * t
    // where t is the variable of the future 1D LP.
    Vector2 d_tan { -A(i,1), A(i,0) }; // vector parallel to the line
    Vector2 v_1d { v * d_tan, 0 };

    // Size of the 1D LP: 4 + k
    // Compute the constraint parameters of the 1D LP corresponding to the
    // linear constraints.
    for (int j = 0; j < i; ++j)
      internal::project_linear_constraint(A.row(j),
              d_tan, zero_prj, A_1d.row(j));
    //A_1d.topRows(k) << A.topRows(k) * d_tan, value(A.topRows(k), zero_prj);
    // Compute the constraint parameters of the 1D LP corresponding to the
    // 4 bound constraints.
    // handle low <= x
    internal::project_linear_constraint(RowVector3 { -1., 0., low[0] },
        d_tan, zero_prj, A_1d.row(i));
    // handle x <= high
    internal::project_linear_constraint(RowVector3 { 1., 0., -high[0] },
        d_tan, zero_prj, A_1d.row(i+1));
    // handle low <= y
    internal::project_linear_constraint(RowVector3 { 0., -1., low[1] },
        d_tan, zero_prj, A_1d.row(i+2));
    // handle y <= high
    internal::project_linear_constraint(RowVector3 { 0., 1., -high[1] },
        d_tan, zero_prj, A_1d.row(i+3));

    // solve the projected, 1 dimensional LP
    TOPPRA_LOG_DEBUG("Seidel LP 2D activate constraint " << i);
    LpSol1d sol_1d = solve_lp1d(v_1d, A_1d.topRows(4+i));
    TOPPRA_LOG_DEBUG("Seidel LP 1D solution:\n" << sol_1d);

    if (!sol_1d.feasible) {
      TOPPRA_SEIDEL_LP2D(WARN, "-> infeasible");
      return INFEASIBLE;
    }

    // feasible, wrapping up
    // compute the current optimal solution
    cur_optvar = zero_prj + sol_1d.optvar * d_tan;
    TOPPRA_LOG_DEBUG("i = " << i << ". cur_optvar = " << cur_optvar.transpose());
    // record the active constraint's index
    assert(sol_1d.active_c >= -2 && sol_1d.active_c < i+4);
    if (sol_1d.active_c < 0) // Unbounded
      sol.active_c[i] = sol_1d.active_c;
    else if (sol_1d.active_c >= i) // Bound constraint
      sol.active_c[1] = i - sol_1d.active_c - 1;
    else // Linear constraint
      sol.active_c[1] = sol_1d.active_c;
  }

  // Sanity check for debugging purpose.
  for (int i = 0; i < nrows; ++i) {
    value_type v = value(A.row(i), cur_optvar);
    if (v > 0) {
      TOPPRA_LOG_DEBUG("Seidel 2D: contraint " << i << " violated (" << v << " should be <= 0).");
    }
  }

  TOPPRA_LOG_DEBUG("Seidel solution: " << cur_optvar.transpose()
      << "\n active constraints " << sol.active_c[0] << " " << sol.active_c[1]);

  // Fill the solution struct
  sol.feasible = true;
  sol.optvar = cur_optvar;
  sol.optval = v * sol.optvar;
  return sol;
}

#undef TOPPRA_SEIDEL_LP2D

bool presolve(MatrixX3& A, Vector2& low, Vector2& high, int first)
{
  bool feasible = true;
  for (int k = first; k < A.rows(); ++k) {
    auto row = A.row(k);
    value_type n = row.head<2>().norm();
    if (n == 0) {
      if (row[2] > ABS_TOLERANCE) feasible = false;
      else row << 0, 0, -1;
      continue;
    }
    row /= n;
    for (int j = 0; j < 2; ++j)
      if (row[1-j] == 0) {
        if (row[j] > 0) high[j] = std::min(high[j], -row[2] / row[j]);
        else            low [j] = std::max(low [j], -row[2] / row[j]);
        row << 0, 0, -1;
        break;
      }
  }

  for (int k = first; k < A.rows(); ++k) {
    if (A.row(k).head<2>().isZero(0)) continue;
    for (int j = first; j < k; ++j) {
      if (A.row(j).head<2>().isZero(0)
          || (A.row(j).head<2>() - A.row(k).head<2>()).norm() > REL_TOLERANCE)
        continue;
      int looser = A(j, 2) < A(k, 2) ? j : k;
      A.row(looser) << 0, 0, -1;
      if (looser == k) break;
    }
  }
  return feasible;
}

}

void Seidel::initialize (const LinearConstraintPtrs& constraints, const GeometricPathPtr& path,
        const Vector& times)
{
  Solver::initialize (constraints, path, times);

  // Currently only support Canonical Linear Constraint
  assert(nbVars() == 2);

  // structural variables
  int nC = 2;
  for (const Solver::LinearConstraintParams& linParam : m_constraintsParams.lin)
    nC += linParam.F[0].rows();

  int N (nbStages());

  // init constraint coefficients for the 2d lps, which are
  // m_A, m_low, m_high.
  // The first dimensions of these array all equal N + 1.
  m_A.assign(N+1, MatrixX3::Zero(nC, 3));
  m_A_ordered.resize(nC, 3);
  m_low  = MatrixX2::Constant(N + 1, 2, -seidel::infinity);
  m_high = MatrixX2::Constant(N + 1, 2,  seidel::infinity);
  int cur_index = 2;

  m_norms.clear();
  m_normCutStats = NormCutStats();
  for (const Solver::LinearConstraintParams& p : m_constraintsParams.lin) {
    assert(N+1 == p.a.size());

    auto nC_ = p.F[0].rows();
    const bool identical = (p.F.size() == 1);
    const LinearConstraint& constraint = *m_constraints[p.cid];
    if (!constraint.exactNorm()) {
      for (int i = 0; i < N+1; ++i) {
        int k = (identical ? 0 : i);
        m_A[i].middleRows(cur_index, nC_) <<
          p.F[k] * p.a[i], p.F[k] * p.b[i], p.F[k] * p.c[i] - p.g[k];
      }
    } else {
      // The rows of F, as an outer polygon of the norm bound.
      const value_type r = constraint.normBound();
      for (int i = 0; i < N+1; ++i) {
        int k = (identical ? 0 : i);
        m_A[i].middleRows(cur_index, nC_) <<
          p.F[k] * p.a[i], p.F[k] * p.b[i],
          p.F[k] * p.c[i] - r * p.F[k].rowwise().norm();
      }
      // One norm bound per block of v: two with the Interpolation scheme.
      const Eigen::Index m = constraint.nbVariables();
      for (Eigen::Index j = 0; j + m <= p.a[0].size(); j += m) {
        NormBound norm;
        norm.bound = r;
        norm.coeffs.resize(N+1);
        for (int i = 0; i < N+1; ++i) {
          norm.coeffs[i].resize(m, 3);
          norm.coeffs[i] << p.a[i].segment(j, m), p.b[i].segment(j, m),
                            p.c[i].segment(j, m);
        }
        m_norms.push_back(std::move(norm));
      }
    }
    cur_index += nC_;
  }

  for (const Solver::BoxConstraintParams& p : m_constraintsParams.box) {
    if (!p.u.empty()) {
      assert(p.u.size() == N+1);
      for (int i = 0; i < N+1; ++i) {
        m_low (i, 0) = std::max(m_low (i, 0), p.u[i][0]);
        m_high(i, 0) = std::min(m_high(i, 0), p.u[i][1]);
      }
    }
    if (!p.x.empty()) {
      assert(p.x.size() == N+1);
      for (int i = 0; i < N+1; ++i) {
        m_low (i, 1) = std::max(m_low (i, 1), p.x[i][0]);
        m_high(i, 1) = std::min(m_high(i, 1), p.x[i][1]);
      }
    }
  }

  // Rows 0 and 1, the next stage's bounds, change with each solve.
  for (int i = 0; i < N+1; ++i) {
    Vector2 low (m_low.row(i)), high (m_high.row(i));
    if (!seidel::presolve(m_A[i], low, high, 2))
      TOPPRA_LOG_WARN("Seidel: stage " << i << " has an unsatisfiable constraint on no variable.");
    m_low.row(i) = low.transpose();
    m_high.row(i) = high.transpose();
  }

  // init constraint coefficients for the 1d LPs, with room for the cuts.
  const int nCuts = (m_norms.empty() ? 0 : m_maxNormCuts);
  m_A_1d = MatrixX2::Zero(nC + nCuts + 4, 2);
  m_A_cut.resize(nC + nCuts, 3);
  m_index_map.resize(nC, 0);
  m_active_c_up.fill(-1);
  m_active_c_down.fill(-1);
}

bool Seidel::solveStagewiseOptim(std::size_t i,
        const Matrix& H, const Vector& g,
        const Bound& x, const Bound& xNext,
        Vector& solution)
{
  if (H.size() > 0)
    throw std::invalid_argument("Seidel can only solve LPs.");

  int N (nbStages());
  assert (i <= N && 0 <= i);

  // fill coefficient
  Vector2 low (m_low.row(i)),
          high (m_high.row(i));

  // handle x_min <= x_i <= x_max
  low[1] = std::max(low[1], x[0]);
  high[1] = std::min(high[1], x[1]);

  // handle x_next_min <= 2 delta u + x_i <= x_next_max
  if (i < N) {
    value_type delta = deltas()[i];
    if (xNext[0] <= -seidel::infinity) // TODO isnan(x_next_min)
      m_A[i].row(0) << 0, 0, -1;
    else
      m_A[i].row(0) << -2*delta, -1, xNext[0];
    if (xNext[1] >= seidel::infinity) // TODO isnan(x_next_max)
      m_A[i].row(1) << 0, 0, -1;
    else
      m_A[i].row(1) << 2*delta, 1, -xNext[1];
  } else {
    // at the last stage, neglect this constraint
    m_A[i].topLeftCorner<2,2>().setZero();
    m_A[i].topRightCorner<2,1>().setConstant(-1);
  }

  // objective function (because seidel solver does max)
  RowVector2 v (-g.head<2>());

  // warmstarting feature: one in two solvers, upper and lower,
  // is be selected depending on the sign of g[1]
  bool upper (g[1] > 0);
  auto& active_c = (upper ? m_active_c_up : m_active_c_down);

  // If active_c contains valid entries, swap the first two indices
  // in index_map to these values.
  if (active_c[0] != -1) {
    assert(active_c[0] >= 0 && active_c[0] < m_A[i].rows()
        && active_c[1] >= 0 && active_c[1] < m_A[i].rows()
        && active_c[0] != active_c[1]);
    // active_c contains valid indices
    m_index_map[0] = active_c[1];
    m_index_map[1] = active_c[0];
    m_A_ordered.topRows<2>() << m_A[i].row(active_c[1]),
                                m_A[i].row(active_c[0]);
    for (int k = 0, cur_row = 2; k < m_A[i].rows(); ++k)
      if (k != active_c[0] && k != active_c[1]) {
        m_index_map[cur_row] = k;
        m_A_ordered.row(cur_row++) = m_A[i].row(k);
      }
  } else {
    for (int k = 0; k < m_A[i].rows(); ++k)
      m_index_map[k] = k;
    m_A_ordered = m_A[i];
  }

  // solver selected:
  // - upper: when computing the lower bound of the controllable set.
  // - lower: when computing the lower bound of the controllable set,
  //          or computing the parametrization in the forward pass.
  seidel::LpSol lpsol;
  if (m_norms.empty())
    lpsol = seidel::solve_lp2d(v, m_A[i], low, high, m_A_1d);
  else if (x[0] == x[1] && !boundUByNorms(i, x[0], low, high))
    lpsol = seidel::INFEASIBLE;
  else
    lpsol = solveWithCuts(i, v, low, high);
  if (lpsol.feasible) {
    solution = lpsol.optvar;
    if (lpsol.active_c[0] < 0 || lpsol.active_c[1] < 0
        || lpsol.active_c[0] >= m_A[i].rows()
        || lpsol.active_c[1] >= m_A[i].rows()) // a cut
      active_c = {-1, -1};
    else
      for (int k = 0; k < 2; ++k)
        active_c[k] = m_index_map[lpsol.active_c[k]];
    return true;
  }
  TOPPRA_LOG_WARN("Seidel: solver fails"
      "\ni = " << i <<
      "\ng = " << g.transpose() <<
      "\nx = " << x.transpose() <<
      "\nxNext = " << xNext.transpose() <<
      "\n"
  );
  return false;
}

void Seidel::normTolerance (value_type tolerance)
{
  if (!(tolerance > 0))
    throw std::invalid_argument("The norm tolerance should be positive.");
  m_normTolerance = tolerance;
}

void Seidel::maxNormCuts (int cuts)
{
  if (cuts < 0)
    throw std::invalid_argument("The number of cuts should be non-negative.");
  m_maxNormCuts = cuts;
}

bool Seidel::normInterval (std::size_t i, const NormBound& norm, value_type x,
    value_type& u_low, value_type& u_high) const
{
  // ||a u + d||^2 <= r^2, with d = b x + c, is aa u^2 + 2 ad u + dd - r^2 <= 0.
  const MatrixX3& C = norm.coeffs[i];
  value_type aa = 0, ad = 0, dd = 0;
  for (Eigen::Index j = 0; j < C.rows(); ++j) {
    const value_type d = C(j, 1) * x + C(j, 2);
    aa += C(j, 0) * C(j, 0);
    ad += C(j, 0) * d;
    dd += d * d;
  }
  // The bound with its tolerance, as the cuts enforce it: the controllable
  // sets may exceed the exact ones by as much, and x is then at the tip of the
  // ellipse, where the admissible u are the most sensitive to it.
  const value_type r = norm.bound * (1 + m_normTolerance), r2 = r * r;
  if (aa == 0) {
    u_low = -seidel::infinity;
    u_high = seidel::infinity;
    return dd <= r2;
  }
  const value_type disc = ad * ad - aa * (dd - r2);
  if (disc < 0) {
    // No u satisfies the bound. Up to rounding, take the u closest to it.
    if (dd - ad * ad / aa > r2 * (1 + m_normTolerance)) return false;
    u_low = u_high = - ad / aa;
    return true;
  }
  // The roots, computed without cancellation.
  const value_type q = - (ad + std::copysign(std::sqrt(disc), ad));
  if (q == 0) {
    u_low = u_high = 0;
  } else {
    u_low = q / aa;
    u_high = (dd - r2) / q;
    if (u_low > u_high) std::swap(u_low, u_high);
  }
  return true;
}

void Seidel::normXRange (std::size_t i, const NormBound& norm,
    value_type& x_low, value_type& x_high) const
{
  // min_u ||a u + b x + c|| = ||P (b x + c)||, P the projection orthogonal to
  // a, is at most r for x_low <= x <= x_high.
  const MatrixX3& C = norm.coeffs[i];
  const value_type aa = C.col(0).squaredNorm();
  Vector pb = C.col(1), pc = C.col(2);
  if (aa > 0) {
    pb -= (C.col(0).dot(pb) / aa) * C.col(0);
    pc -= (C.col(0).dot(pc) / aa) * C.col(0);
  }
  // |pb|^2 x^2 + 2 pb.pc x + |pc|^2 - r^2 <= 0
  const value_type bb = pb.squaredNorm(), bc = pb.dot(pc),
                   k = pc.squaredNorm() - norm.bound * norm.bound,
                   disc = bc * bc - bb * k;
  x_low = -seidel::infinity;
  x_high = seidel::infinity;
  if (bb == 0 || disc < 0) return;
  const value_type q = - (bc + std::copysign(std::sqrt(disc), bc));
  if (q == 0) {
    x_low = x_high = 0;
    return;
  }
  x_low = q / bb;
  x_high = k / q;
  if (x_low > x_high) std::swap(x_low, x_high);
}

bool Seidel::boundUByNorms (std::size_t i, value_type x,
    Vector2& low, Vector2& high) const
{
  for (const NormBound& norm : m_norms) {
    value_type u_low, u_high;
    if (!normInterval(i, norm, x, u_low, u_high)) {
      TOPPRA_LOG_WARN("Seidel: stage " << i << ", x = " << x
          << " exceeds a norm bound for any u.");
      return false;
    }
    low[0] = std::max(low[0], u_low);
    high[0] = std::min(high[0], u_high);
  }
  return true;
}

bool Seidel::solveWithFixedX (std::size_t i, const RowVector2& v,
    const Eigen::Ref<const MatrixX3>& A, const Vector2& low, const Vector2& high,
    value_type x, seidel::LpSol& sol, Conflict& conflict) const
{
  conflict = Conflict();
  if (x < low[1] || x > high[1]) return false;

  // The interval of u of the linear rows and its active rows.
  value_type lin_low = low[0], lin_high = high[0];
  int row_low = seidel::LOW_0, row_high = seidel::HIGH_0;
  for (Eigen::Index k = 0; k < A.rows(); ++k) {
    const value_type a = A(k, 0), c = A(k, 1) * x + A(k, 2);
    if (a > 0 && -c / a < lin_high) {
      lin_high = -c / a;
      row_high = static_cast<int>(k);
    } else if (a < 0 && -c / a > lin_low) {
      lin_low = -c / a;
      row_low = static_cast<int>(k);
    } else if (a == 0 && c > seidel::ABS_TOLERANCE) {
      return false;
    }
  }

  // The interval of u of the norm bounds and its active bounds.
  value_type norm_low = -seidel::infinity, norm_high = seidel::infinity;
  int bound_low = -1, bound_high = -1;
  for (std::size_t e = 0; e < m_norms.size(); ++e) {
    value_type u_low, u_high;
    if (!normInterval(i, m_norms[e], x, u_low, u_high)) return false;
    if (u_low > norm_low) {
      norm_low = u_low;
      bound_low = static_cast<int>(e);
    }
    if (u_high < norm_high) {
      norm_high = u_high;
      bound_high = static_cast<int>(e);
    }
  }

  const value_type u_min = std::max(lin_low, norm_low),
                   u_max = std::min(lin_high, norm_high);
  if (u_min - u_max > std::max(2 * seidel::ABS_TOLERANCE,
        std::max(std::abs(u_min), std::abs(u_max)) * seidel::REL_TOLERANCE)) {
    // Where a norm bound and a linear row conflict, the optimum is near
    // where the row's line crosses the bound.
    if (norm_low > lin_high) {
      conflict.line = row_high;
      conflict.norm = bound_low;
    } else if (norm_high < lin_low) {
      conflict.line = row_low;
      conflict.norm = bound_high;
    }
    return false;
  }
  value_type u;
  if (v[0] > 0) u = std::max(u_min, u_max);
  else if (v[0] < 0) u = std::min(u_min, u_max);
  else u = std::min(std::max(value_type(0), u_min), u_max);
  if (!std::isfinite(u)) return false;
  sol.feasible = true;
  sol.optvar << u, x;
  sol.optval = v * sol.optvar;
  sol.active_c = {-1, -1};
  return true;
}

namespace {
/// The half-plane (w / |w|)^T C [u, x, 1] <= r, tangent to the norm bound
/// ||C [u, x, 1]|| <= r where C [u, x, 1] = w, normalized as a row of
/// solve_lp2d. Valid for every point of the bound.
/// \return false if it depends on neither u nor x.
bool tangentCut (const MatrixX3& C, const Vector& w, value_type r, RowVector3& row)
{
  row = (w / w.norm()).transpose() * C;
  row[2] -= r;
  const value_type scale = row.head<2>().norm();
  if (scale == 0) return false;
  row /= scale;
  return true;
}

/// The line a u + b x + c = 0 of a constraint of seidel::solve_lp2d: a row of
/// A or a bound.
/// \return false for an infinite bound or a degenerate row.
bool lineOf (int index, const MatrixX3& A, const Vector2& low,
    const Vector2& high, RowVector3& line)
{
  switch (index) {
    case seidel::LOW_0 : line << -1,  0,   low[0]; break;
    case seidel::HIGH_0: line <<  1,  0, -high[0]; break;
    case seidel::LOW_1 : line <<  0, -1,   low[1]; break;
    case seidel::HIGH_1: line <<  0,  1, -high[1]; break;
    default:
      if (index < 0 || index >= A.rows()) return false;
      line = A.row(index);
  }
  return line.allFinite() && !line.head<2>().isZero(0);
}

/// The cut tangent to the norm bound ||C [u, x, 1]|| <= r where \p line
/// crosses it, at the crossing nearest to the point \p ux1, if it separates
/// that point.
bool lineCut (const MatrixX3& C, value_type r, const RowVector3& line,
    const Vector3& ux1, RowVector3& row)
{
  // The projection of the point onto the line, and the line's direction.
  const Vector2 n = line.head<2>().transpose();
  const Vector2 p0 = ux1.head<2>() - (line.dot(ux1) / n.squaredNorm()) * n,
                d (-n[1], n[0]);
  // ||w0 + t e|| = r: ee t^2 + 2 we t + w0w0 - r^2 = 0.
  const Vector w0 = C.leftCols<2>() * p0 + C.col(2),
               e = C.leftCols<2>() * d;
  const value_type ee = e.squaredNorm(), we = w0.dot(e),
                   k = w0.squaredNorm() - r * r,
                   disc = we * we - ee * k;
  if (ee == 0 || disc < 0) return false;
  const value_type q = - (we + std::copysign(std::sqrt(disc), we));
  if (q == 0) return false;
  value_type t[2] = { q / ee, k / q };
  if (std::abs(t[1]) < std::abs(t[0])) std::swap(t[0], t[1]);
  for (value_type tk : t) {
    if (!tangentCut(C, w0 + tk * e, r, row)) continue;
    if (row.dot(ux1) > seidel::ABS_TOLERANCE) return true;
  }
  return false;
}
} // namespace

seidel::LpSol Seidel::solveWithCuts (std::size_t i, const RowVector2& v,
    const Vector2& low, const Vector2& high)
{
  const Eigen::Index nC = m_A[i].rows(),
                     capacity = nC + m_maxNormCuts;
  if (m_A_cut.rows() < capacity) m_A_cut.resize(capacity, 3);
  if (m_A_1d.rows() < capacity + 4) m_A_1d.resize(capacity + 4, 2);
  m_A_cut.topRows(nC) = m_A[i];

  Eigen::Index rows = nC;
  Vector w;
  RowVector3 line, row;
  seidel::LpSol sol, fixed;
  Conflict conflict;
  for (;;) {
    sol = seidel::solve_lp2d(v, m_A_cut.topRows(rows), low, high, m_A_1d);
    if (!sol.feasible) break;

    const Vector3 ux1 (sol.optvar[0], sol.optvar[1], 1);
    bool violated = false;
    for (const NormBound& norm : m_norms) {
      if ((norm.coeffs[i] * ux1).norm() > norm.bound * (1 + m_normTolerance)) {
        violated = true;
        break;
      }
    }
    if (!violated) break;

    // The LP bounds the optimum from above. With x fixed at its value, the
    // norm bounds are exact and give a bound from below. When the two meet,
    // the optimal x is found, though its u may not be: this ends the slow
    // convergence of the cuts along a face parallel to the objective, as at
    // the tip of an ellipse when maximizing x. The cuts are left out: they
    // hold the norm bounds without their tolerance.
    if (solveWithFixedX(i, v, m_A_cut.topRows(nC), low, high, sol.optvar[1],
          fixed, conflict)
        && fixed.optval >= sol.optval
          - m_normTolerance * std::max(value_type(1), std::abs(sol.optval))) {
      sol = fixed;
      break;
    }
    // When the objective is x, as for the controllable sets, no norm bound
    // lets x beyond its extreme: if x is feasible there, it is optimal. This
    // ends the convergence of the cuts towards the tip of an ellipse, which is
    // slow because the tie-break on u slides the optimum along the last cuts.
    if (std::abs(v[0]) <= 1e-6 * std::abs(v[1])) {
      value_type x_extreme = (v[1] > 0 ? seidel::infinity : -seidel::infinity);
      for (const NormBound& norm : m_norms) {
        value_type x_low, x_high;
        normXRange(i, norm, x_low, x_high);
        x_extreme = (v[1] > 0 ? std::min(x_extreme, x_high)
                              : std::max(x_extreme, x_low));
      }
      if ((v[1] > 0 ? x_extreme < sol.optvar[1] : x_extreme > sol.optvar[1])
          && solveWithFixedX(i, v, m_A_cut.topRows(nC), low, high, x_extreme,
            fixed, conflict)) {
        sol = fixed;
        break;
      }
    }

    const Eigen::Index before = rows;
    for (std::size_t e = 0; e < m_norms.size() && rows < capacity; ++e) {
      const MatrixX3& C = m_norms[e].coeffs[i];
      const value_type r = m_norms[e].bound;
      w.noalias() = C * ux1;
      if (w.norm() <= r * (1 + m_normTolerance)
          && conflict.norm != static_cast<int>(e))
        continue;

      // Where a line crosses into the bound, cut tangentially: if the line is
      // active at the optimum, the next optimum is on the bound. The lines
      // are those active at the LP's optimum and the one in conflict with the
      // bound when x is fixed. This converges in one cut where Kelley's method
      // is slow, at a vertex where the line meets the bound at a small angle.
      bool separated = false;
      const int lines[3] = { sol.active_c[0], sol.active_c[1],
        conflict.norm == static_cast<int>(e) ? conflict.line : static_cast<int>(nC) };
      for (int k = 0; k < 3 && !separated; ++k) {
        if (lines[k] >= nC  // a cut
            || !lineOf(lines[k], m_A_cut, low, high, line)
            || !lineCut(C, r, line, ux1, row))
          continue;
        m_A_cut.row(rows++) = row;
        separated = true;
      }

      // Otherwise, Kelley's cut at the radial projection of the optimum.
      if (!separated && w.norm() > r * (1 + m_normTolerance)) {
        if (!tangentCut(C, w, r, row)) {
          // The bound depends on neither u nor x, and is violated.
          sol = seidel::INFEASIBLE;
          break;
        }
        m_A_cut.row(rows++) = row;
      }
    }
    if (!sol.feasible) break;
    if (rows == before) {
      ++m_normCutStats.unconverged;
      TOPPRA_LOG_WARN("Seidel: stage " << i << ", norm bound still violated after "
          << rows - nC << " cuts.");
      break;
    }
  }

  const std::size_t cuts = static_cast<std::size_t>(rows - nC);
  ++m_normCutStats.solves;
  m_normCutStats.cuts += cuts;
  m_normCutStats.maxCuts = std::max(m_normCutStats.maxCuts, cuts);
  return sol;
}

} // namespace solver
} // namespace toppra
