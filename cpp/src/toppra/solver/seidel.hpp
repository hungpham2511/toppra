#ifndef TOPPRA_SOLVER_SEIDEL_HPP
#define TOPPRA_SOLVER_SEIDEL_HPP

#include <memory>
#include <array>
#include <toppra/solver.hpp>

namespace toppra {
namespace solver {
namespace seidel {
struct LpSol;
} // namespace seidel

/** Implementation of Seidel algorithm.
 *
 * Constraints with LinearConstraint::exactNorm set are enforced exactly, to
 * within \ref normTolerance:
 * - their rows \f$ F_k v \leq g_k \f$ are replaced by the outer polygon
 *   \f$ F_k v \leq r \| F_k \| \f$;
 * - when \f$ x \f$ is fixed, as in the forward pass, each norm bound is a
 *   scalar quadratic in \f$ u \f$ whose roots bound \f$ u \f$;
 * - otherwise, as for the controllable sets, a norm bound violated at the
 *   optimum is cut by the tangent half-plane at the radial projection of the
 *   optimum, and the LP solved again (Kelley's cutting-plane method).
 *
 * Without such constraints, the solver is unchanged.
 * */
class Seidel : public Solver {
  public:
    /// Statistics of the cutting planes that enforce exact norm bounds.
    struct NormCutStats {
      /// Number of stage-wise problems solved by cutting planes.
      std::size_t solves = 0;
      /// Number of cuts added, in total.
      std::size_t cuts = 0;
      /// Largest number of cuts added to a single problem.
      std::size_t maxCuts = 0;
      /// Number of problems that reached \ref maxNormCuts with a norm bound
      /// still violated by more than \ref normTolerance.
      std::size_t unconverged = 0;
    };

    Seidel () = default;

    /// Relative tolerance on exact norm bounds: \f$ \| v \| \leq r (1 + tol) \f$.
    value_type normTolerance () const { return m_normTolerance; }
    /// \copydoc normTolerance() const
    void normTolerance (value_type tolerance);

    /// Maximal number of cuts added to a single stage-wise problem.
    int maxNormCuts () const { return m_maxNormCuts; }
    /// \copydoc maxNormCuts() const
    void maxNormCuts (int cuts);

    /// Statistics of the cutting planes since the last call to \ref initialize.
    const NormCutStats& normCutStats () const { return m_normCutStats; }

    void initialize (const LinearConstraintPtrs& constraints, const GeometricPathPtr& path,
        const Vector& times);

    bool solveStagewiseOptim(std::size_t i,
        const Matrix& H, const Vector& g,
        const Bound& x, const Bound& xNext,
        Vector& solution);

  private:
    typedef Eigen::Matrix<value_type, 2, 1> Vector2;
    typedef Eigen::Matrix<value_type, 1, 2> RowVector2;
    typedef Eigen::Matrix<value_type, Eigen::Dynamic, 2> MatrixX2;
    typedef Eigen::Matrix<value_type, Eigen::Dynamic, 3> MatrixX3;
    typedef std::vector<MatrixX3, Eigen::aligned_allocator<MatrixX3> > MatricesX3;

    MatricesX3 m_A;
    MatrixX2 m_low, m_high;

    MatrixX3 m_A_ordered;
    MatrixX2 m_A_1d;
    std::vector<int> m_index_map;
    std::array<int, 2> m_active_c_up, m_active_c_down;

    /// A norm bound \f$ \| v \| \leq r \f$ with
    /// \f$ v = coeffs_i [u, x, 1]^T \f$ at stage \f$ i \f$.
    struct NormBound {
      value_type bound;
      MatricesX3 coeffs;
    };
    std::vector<NormBound> m_norms;
    /// The rows of the current problem, followed by its cuts.
    MatrixX3 m_A_cut;
    value_type m_normTolerance = 1e-9;
    int m_maxNormCuts = 16;
    NormCutStats m_normCutStats;

    /// A linear row (index or bound code of seidel::solve_lp2d) that, with x
    /// fixed, conflicts with a norm bound (index in m_norms).
    struct Conflict {
      int line = 0;
      int norm = -1;
    };

    /// The interval of u where a norm bound holds at stage i with x fixed.
    /// \return false if it is empty.
    bool normInterval (std::size_t i, const NormBound& norm, value_type x,
        value_type& u_low, value_type& u_high) const;
    /// The interval of x in which a norm bound holds for some u at stage i.
    /// Infinite where it does not bound x.
    void normXRange (std::size_t i, const NormBound& norm,
        value_type& x_low, value_type& x_high) const;
    /// Fold the bounds on u of the norm bounds at stage i, with x fixed.
    bool boundUByNorms (std::size_t i, value_type x, Vector2& low, Vector2& high) const;
    /// Solve the LP of stage i with x fixed, the norm bounds folded exactly.
    /// \return whether it is feasible.
    bool solveWithFixedX (std::size_t i, const RowVector2& v,
        const Eigen::Ref<const MatrixX3>& A, const Vector2& low, const Vector2& high,
        value_type x, seidel::LpSol& sol, Conflict& conflict) const;
    /// Solve the LP of stage i by cutting planes, from the rows in m_A[i].
    seidel::LpSol solveWithCuts (std::size_t i, const RowVector2& v,
        const Vector2& low, const Vector2& high);
}; // class Seidel

} // namespace solver
} // namespace toppra

#endif
