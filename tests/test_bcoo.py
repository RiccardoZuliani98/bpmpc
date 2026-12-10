"""Tests for cost / constraint callables that return a ``BCOO``.

A BCOO output with static indices is the way to give a term its non-zeros:
they become the term's internal ``NonZeros``, the assembled QP matches the
dense definition in both modes, and the sparse program never builds the
dense matrix.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from jax.experimental.sparse import BCOO

from bpmpc.variable import Variable
from bpmpc.mpc import Cost, Constraint, MPCProblem

N_VAR = 12


def _dense(x):
    return np.asarray(x.todense() if isinstance(x, BCOO) else x)


def _band(n):
    """Coordinates of a bidiagonal matrix: main diagonal, then superdiagonal."""
    rows = np.concatenate([np.arange(n), np.arange(n - 1)])
    cols = np.concatenate([np.arange(n), np.arange(1, n)])
    return rows, cols


def _terms(n, how):
    """The same parametric cost and constraint, defined two ways.

    ``how`` is ``"bcoo"`` (callables return a BCOO) or ``"dense"`` (dense
    callables, whose pattern the sparse assembler must probe).
    """
    v_w = Variable("w", (n,))
    v_d = Variable("d", (n,))
    v_e = Variable("e", (n - 1,))
    rows, cols = _band(n)
    diag = np.arange(n)
    lhs_vals = lambda v: jnp.concatenate([v["d"], v["e"]])

    if how == "bcoo":
        lhs_idx = jnp.asarray(np.stack([rows, cols], axis=1))
        diag_idx = jnp.asarray(np.stack([diag, diag], axis=1))
        q_mat = lambda v: BCOO((v["w"], diag_idx), shape=(n, n))
        lhs = lambda v: BCOO((lhs_vals(v), lhs_idx), shape=(n, n))
    else:
        q_mat = lambda v: jnp.diag(v["w"])
        lhs = lambda v: jnp.zeros((n, n)).at[rows, cols].add(lhs_vals(v))

    cost = Cost(q_mat=q_mat, q_vec=jnp.ones(n), v_in_q_mat={"w": v_w})
    cst = Constraint("inequality", lhs=lhs, rhs=jnp.ones(n),
                     v_in_lhs={"d": v_d, "e": v_e})
    return cost, cst.add_slack(rows=[0, 3], w_quad=2.0, w_lin=0.5)


def _values(n, seed=0):
    rng = np.random.default_rng(seed)
    return {"w": jnp.asarray(rng.uniform(1, 2, n)),
            "d": jnp.asarray(rng.normal(size=n)),
            "e": jnp.asarray(rng.normal(size=n - 1))}


def _problem(n, how, mode):
    cost, cst = _terms(n, how)
    return MPCProblem(costs=[cost], constraints=[cst], mode=mode)


def _nz_dense(nz, v, shape):
    return np.asarray(jnp.zeros(shape).at[nz.rows, nz.cols].add(nz.vals(v)))


# ======================================================================
# The BCOO becomes the term's non-zeros
# ======================================================================

def test_bcoo_terms_take_their_nonzeros_from_the_bcoo():
    v = _values(N_VAR)
    cost, cst = _terms(N_VAR, "bcoo")
    rows, cols = _band(N_VAR)
    assert np.array_equal(cst._lhs_nz.rows, rows)
    assert np.array_equal(cst._lhs_nz.cols, cols)
    np.testing.assert_array_equal(cst._lhs_nz.vals(v), np.concatenate([v["d"], v["e"]]))
    assert np.array_equal(cost._q_mat_nz.rows, np.arange(N_VAR))
    np.testing.assert_array_equal(cost._q_mat_nz.vals(v), v["w"])

    # The dense evaluation (used by dense mode) matches the dense definition.
    dense_cost, dense_cst = _terms(N_VAR, "dense")
    np.testing.assert_array_equal(cost.eval_q_mat(v), dense_cost.eval_q_mat(v))
    np.testing.assert_array_equal(cst.eval_lhs(v), dense_cst.eval_lhs(v))
    assert dense_cost._q_mat_nz is None and dense_cst._lhs_nz is None


def test_constant_bcoo_is_accepted():
    idx = jnp.asarray(np.stack([np.arange(3)] * 2, axis=1))
    mat = BCOO((jnp.array([1.0, 2.0, 3.0]), idx), shape=(3, 3))
    cost = Cost(q_mat=mat)
    cst = Constraint("equality", lhs=mat, rhs=jnp.zeros(3))
    assert np.array_equal(cost._q_mat_nz.rows, [0, 1, 2])
    np.testing.assert_array_equal(cst.eval_lhs(), np.diag([1.0, 2.0, 3.0]))
    qp = MPCProblem(costs=[cost], constraints=[cst], mode="sparse")._assembler.base_qp
    np.testing.assert_array_equal(_dense(qp.P), np.diag([1.0, 2.0, 3.0]))


def test_padding_entries_are_dropped():
    """Coordinates outside the shape are BCOO padding, not non-zeros."""
    idx = jnp.array([[0, 0], [1, 1], [2, 2]])           # last one is padding
    cost = Cost(q_mat=BCOO((jnp.array([1.0, 2.0, 9.0]), idx), shape=(2, 2)))
    assert np.array_equal(cost._q_mat_nz.rows, [0, 1])
    np.testing.assert_array_equal(cost._q_mat_nz.vals({}), [1.0, 2.0])
    np.testing.assert_array_equal(cost.eval_q_mat(), np.diag([1.0, 2.0]))


def test_nonzeros_are_not_a_public_input():
    with pytest.raises(TypeError):
        Cost(q_mat=jnp.eye(2), q_mat_nz=None)
    with pytest.raises(TypeError):
        Constraint("equality", lhs=jnp.eye(2), rhs=jnp.zeros(2), lhs_nz=None)


# ======================================================================
# Invalid BCOO outputs
# ======================================================================

def test_input_dependent_indices_are_rejected():
    v_p = Variable("p", (4,))

    def q_mat(v):
        perm = jnp.argsort(v["p"])                      # depends on the values
        return BCOO((v["p"], jnp.stack([perm, perm], axis=1)), shape=(4, 4))

    with pytest.raises(ValueError, match="must be static"):
        Cost(q_mat=q_mat, v_in_q_mat={"p": v_p})


def test_bcoo_with_dense_dimensions_is_rejected():
    mat = BCOO.fromdense(jnp.eye(3), n_dense=1)
    with pytest.raises(ValueError, match="without batch or dense dimensions"):
        Cost(q_mat=mat)


# ======================================================================
# Composition
# ======================================================================

def test_bcoo_terms_keep_their_nonzeros_through_add_and_slack():
    v = _values(N_VAR)
    cost, cst = _terms(N_VAR, "bcoo")

    total = cost + cost
    np.testing.assert_allclose(_nz_dense(total._q_mat_nz, v, (N_VAR, N_VAR)),
                               total.eval_q_mat(v))

    stacked = cst + cst.add_slack(w_quad=1.0)
    np.testing.assert_allclose(_nz_dense(stacked._lhs_nz, v, (2 * N_VAR, N_VAR)),
                               stacked.eval_lhs(v))


def test_adding_a_dense_term_falls_back_to_probing():
    cost, _ = _terms(N_VAR, "bcoo")
    assert (cost + Cost(q_mat=jnp.eye(N_VAR)))._q_mat_nz is None


# ======================================================================
# Assembled QP and compiled program
# ======================================================================

@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_bcoo_and_dense_definitions_assemble_the_same_qp(mode):
    v = _values(N_VAR)
    qp_b = _problem(N_VAR, "bcoo", mode).prepare_all(v)
    qp_d = _problem(N_VAR, "dense", mode).prepare_all(v)
    for field in ("P", "q", "c", "A", "b", "G", "h"):
        np.testing.assert_allclose(_dense(getattr(qp_b, field)), _dense(getattr(qp_d, field)),
                                   rtol=1e-6, atol=1e-6, err_msg=field)


def test_bcoo_pattern_is_the_bcoo_indices():
    """The sparse pattern holds exactly the BCOO's coordinates (plus slacks)."""
    pattern = _problem(N_VAR, "bcoo", "sparse").sparsity_pattern
    rows, cols = _band(N_VAR)
    lhs_coords = {(int(r), int(c)) for r, c in np.asarray(pattern["G"].indices) if c < N_VAR}
    assert lhs_coords == set(zip(rows.tolist(), cols.tolist()))
    p_coords = {(int(r), int(c)) for r, c in np.asarray(pattern["P"].indices) if c < N_VAR}
    assert p_coords == {(i, i) for i in range(N_VAR)}


def _temp_bytes(prob, v):
    compiled = jax.jit(prob.prepare_all).lower(v).compile()
    return compiled.memory_analysis().temp_size_in_bytes


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_bcoo_never_builds_the_dense_term(mode):
    """Only the BCOO's ``data`` is used inside jit, so scratch memory stays
    linear in the matrix size; the probed dense callable grows quadratically.

    In dense mode the entries are scatter-added straight into the QP, so no
    dense temporary is needed for the term either.
    """
    temps = {how: {} for how in ("bcoo", "dense")}
    for n in (200, 400, 800):
        v = _values(n)
        for how in temps:
            temps[how][n] = _temp_bytes(_problem(n, how, mode), v)

    for a, b in ((200, 400), (400, 800)):
        assert temps["bcoo"][b] <= 2.6 * temps["bcoo"][a], temps
        assert temps["dense"][b] > 3.0 * temps["dense"][a], temps
