"""Tests for the internal ``NonZeros`` and the sparse assembly path they feed.

Covers: NonZeros mechanics, the helpers' non-zeros (from their BCOO outputs)
matching their dense callables, composition through Cost/Constraint addition, dense-vs-sparse
equivalence of the assembled QP, and the absence of dense temporaries in
sparse mode.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from jax.experimental.sparse import BCOO

from bpmpc.variable import Variable
from bpmpc.dynamics import Dynamics
from bpmpc.mpc import Cost, Constraint, MPCProblem
from bpmpc.mpc._src.types import NonZeros
from bpmpc.mpc.helpers import (
    lti_dynamics, ltv_dynamics, nonlinear_dynamics, box_bounds,
    state_tracking_cost, output_tracking_cost,
)

NX, NU, NY, N = 3, 2, 2, 6
X0 = jnp.array([0.3, -0.2, 0.1])


def _dense(x):
    return np.asarray(x.todense() if isinstance(x, BCOO) else x)


def _to_dense(nz: NonZeros, v, shape):
    """Scatter-add the declared non-zeros into a dense matrix."""
    return np.asarray(jnp.zeros(shape).at[nz.rows, nz.cols].add(nz.vals(v)))


# ======================================================================
# Mechanics
# ======================================================================

class TestNonZeros:

    def test_append_shifts_rows_and_concatenates_values(self):
        a = NonZeros(np.array([0, 1]), np.array([0, 1]), lambda v: jnp.array([1.0, 2.0]))
        b = NonZeros(np.array([0]), np.array([1]), lambda v: jnp.array([3.0]))
        ab = a.append(b, row_shift=2)
        assert np.array_equal(ab.rows, [0, 1, 2])
        assert np.array_equal(ab.cols, [0, 1, 1])
        assert np.array_equal(np.asarray(ab.vals({})), [1.0, 2.0, 3.0])

    def test_repeated_coordinates_add_up(self):
        a = NonZeros(np.array([0]), np.array([0]), lambda v: jnp.array([2.0]))
        dense = _to_dense(a.append(a), {}, (1, 1))
        assert dense[0, 0] == 4.0


# ======================================================================
# Helpers declare non-zeros that reproduce their dense callables
# ======================================================================

def _nl_dyn():
    A = jnp.array(np.random.default_rng(0).normal(size=(NX, NX)))
    B = jnp.ones((NX, NU))
    step = lambda x, u, p: A @ x + B @ u + 0.1 * jnp.sin(x)
    return Dynamics(nominal_fun=step, true_fun=step, nx=NX, nu=NU)


def _helper_constraints():
    rng = np.random.default_rng(1)
    v_x0 = Variable("x0", (NX,))
    A, B = jnp.array(rng.normal(size=(NX, NX))), jnp.array(rng.normal(size=(NX, NU)))
    return {
        "lti": lti_dynamics(A=A, B=B, x0=v_x0, horizon=N),
        "ltv": ltv_dynamics(A=jnp.array(rng.normal(size=(N, NX, NX))),
                            B=jnp.array(rng.normal(size=(N, NX, NU))),
                            x0=v_x0, horizon=N),
        "nonlinear": nonlinear_dynamics(_nl_dyn(),
                                        jnp.array(rng.normal(size=(N, NX))),
                                        jnp.array(rng.normal(size=(N, NU))), horizon=N),
        "box": box_bounds(horizon=N, x_min=-jnp.ones(NX),
                          x_max=jnp.array([1.0, jnp.inf, 2.0]),
                          u_max=jnp.ones(NU)),
    }


def _helper_costs():
    rng = np.random.default_rng(2)
    v_x0 = Variable("x0", (NX,))
    return {
        "state": state_tracking_cost(jnp.array(rng.normal(size=(N + 1, NX, NX))),
                                     jnp.array(rng.normal(size=(N, NU, NU))),
                                     jnp.zeros((N + 1, NX)), jnp.zeros((N, NU)), v_x0, N),
        "output": output_tracking_cost(jnp.array(rng.normal(size=(N + 1, NY, NX))),
                                       jnp.array(rng.normal(size=(N, NY, NU))),
                                       jnp.zeros((N + 1, NY)),
                                       jnp.array(rng.normal(size=(N + 1, NY, NY))),
                                       v_x0, N),
    }


@pytest.mark.parametrize("name", ["lti", "ltv", "nonlinear", "box"])
def test_constraint_helpers_declare_matching_nonzeros(name):
    cst = _helper_constraints()[name]
    assert cst._lhs_nz is not None
    np.testing.assert_allclose(_to_dense(cst._lhs_nz, {}, (cst.n_cst, cst.n_var)),
                               cst.eval_lhs({}), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", ["state", "output"])
def test_cost_helpers_declare_matching_nonzeros(name):
    cost = _helper_costs()[name]
    assert cost._q_mat_nz is not None
    np.testing.assert_allclose(_to_dense(cost._q_mat_nz, {}, (cost.n_var, cost.n_var)),
                               cost.eval_q_mat({}), rtol=1e-5, atol=1e-5)


def test_stacked_constraint_keeps_matching_nonzeros():
    csts = _helper_constraints()
    stacked = csts["box"] + csts["box"].add_slack(w_quad=1.0)
    assert stacked._lhs_nz is not None
    np.testing.assert_allclose(
        _to_dense(stacked._lhs_nz, {}, (stacked.n_cst, stacked.n_var)),
        stacked.eval_lhs({}))

    dyn = csts["lti"] + csts["ltv"]
    v = {"x0": X0}
    np.testing.assert_allclose(_to_dense(dyn._lhs_nz, v, (dyn.n_cst, dyn.n_var)),
                               dyn.eval_lhs(v), rtol=1e-6, atol=1e-6)


def test_summed_cost_keeps_matching_nonzeros():
    costs = _helper_costs()
    total = costs["state"] + costs["output"]
    assert total._q_mat_nz is not None
    np.testing.assert_allclose(_to_dense(total._q_mat_nz, {}, (total.n_var, total.n_var)),
                               total.eval_q_mat({}), rtol=1e-5, atol=1e-5)


def test_sum_with_undeclared_operand_falls_back_to_probing():
    cost = _helper_costs()["state"]
    plain = Cost(q_mat=jnp.eye(cost.n_var))
    assert (cost + plain)._q_mat_nz is None


# ======================================================================
# Dense / sparse equivalence of the assembled QP
# ======================================================================

def _problem(mode, kind, A, B, C, D):
    v_x0 = Variable("x0", (NX,))
    bnd = box_bounds(horizon=N, x_min=-jnp.ones(NX), x_max=jnp.ones(NX),
                     u_min=-jnp.ones(NU), u_max=jnp.ones(NU),
                     ).add_slack(rows=[0, 3, 7], w_quad=[1.0, 2.0, 3.0], w_lin=0.5)
    Q = jnp.diag(jnp.array([1.0, 0.0, 2.0]))
    stc = state_tracking_cost(Q, jnp.eye(NU), jnp.zeros((N + 1, NX)),
                              jnp.zeros((N, NU)), v_x0, N)
    if kind == "lti_state":
        return MPCProblem(costs=[stc],
                          constraints=[lti_dynamics(A=A, B=B, x0=v_x0, horizon=N), bnd],
                          mode=mode)
    v_A = Variable("A", (N, NX, NX))
    v_B = Variable("B", (N, NX, NU))
    otc = output_tracking_cost(C, D, jnp.zeros((N + 1, NY)),
                              jnp.tile(jnp.eye(NY), (N + 1, 1, 1)), v_x0, N)
    # A user cost with only a dense callable exercises the probing fallback.
    extra = Cost(q_mat=lambda v: jnp.eye(N * (NX + NU)) * jnp.sum(v["A"] ** 2),
                 v_in_q_mat={"A": v_A})
    return MPCProblem(costs=[otc, extra],
                      constraints=[ltv_dynamics(A=v_A, B=v_B, x0=v_x0, horizon=N), bnd],
                      mode=mode)


@pytest.mark.parametrize("kind", ["lti_state", "ltv_output"])
def test_dense_and_sparse_assemble_the_same_qp(kind):
    rng = np.random.default_rng(3)
    A = jnp.array(rng.normal(size=(NX, NX))).at[0, 2].set(0.0)
    B = jnp.array(rng.normal(size=(NX, NU))).at[1, 0].set(0.0)
    C = jnp.array(rng.normal(size=(N + 1, NY, NX)))
    D = jnp.array(rng.normal(size=(N, NY, NU)))
    vals = {"x0": X0,
            "A": jnp.array(rng.normal(size=(N, NX, NX))),
            "B": jnp.array(rng.normal(size=(N, NX, NU)))}

    out = {}
    for mode in ("dense", "sparse"):
        prob = _problem(mode, kind, A, B, C, D)
        v = {k: vals[k] for k in prob.all_vars}
        out[mode] = prob.solve_from(prob._assembler.base_qp, v)

    for field in ("P", "q", "c", "A", "b", "G", "h"):
        np.testing.assert_allclose(_dense(getattr(out["dense"], field)),
                                   _dense(getattr(out["sparse"], field)),
                                   rtol=1e-6, atol=1e-6, err_msg=field)


def test_sparse_pattern_is_the_declared_one():
    """Declared non-zeros are used as-is: zeros inside them are kept."""
    rng = np.random.default_rng(11)
    A = jnp.array(rng.normal(size=(NX, NX))).at[0, 2].set(0.0)
    B = jnp.array(rng.normal(size=(NX, NU))).at[1, 0].set(0.0)
    prob = _problem("sparse", "lti_state", A, B, None, None)
    pattern = prob.sparsity_pattern

    n_slack = 3
    assert pattern["P"].nse == N * (NX * NX + NU * NU) + n_slack
    assert pattern["A"].nse == N * NX + (N - 1) * NX * NX + N * NX * NU
    n_box = 2 * N * (NX + NU)
    assert pattern["G"].nse == n_box + 2 * n_slack


def test_sparse_assembly_memory_is_linear_in_horizon():
    """No dense matrix in the sparse path.

    Building every term's dense matrix before gathering its non-zeros made
    the scratch memory grow with N^2.
    """
    v_x0 = Variable("x0", (NX,))
    temps = {}
    for horizon in (20, 40, 80):
        v_A = Variable("A", (horizon, NX, NX))
        v_B = Variable("B", (horizon, NX, NU))
        cost = state_tracking_cost(jnp.eye(NX), jnp.eye(NU),
                                   jnp.zeros((horizon + 1, NX)),
                                   jnp.zeros((horizon, NU)), v_x0, horizon)
        prob = MPCProblem(
            costs=[cost],
            constraints=[ltv_dynamics(A=v_A, B=v_B, x0=v_x0, horizon=horizon),
                         box_bounds(horizon=horizon,
                                    x_min=-jnp.ones(NX), x_max=jnp.ones(NX),
                                    u_min=-jnp.ones(NU), u_max=jnp.ones(NU)
                                    ).add_slack(w_quad=1.0)],
            mode="sparse")
        v = {"x0": X0,
             "A": jnp.zeros((horizon, NX, NX)),
             "B": jnp.zeros((horizon, NX, NU))}
        base = prob._assembler.base_qp
        compiled = jax.jit(lambda d: prob.solve_from(base, d)).lower(v).compile()
        temps[horizon] = compiled.memory_analysis().temp_size_in_bytes

    # A linear path grows ~2x per doubling; a dense intermediate ~4x.
    for a, b in ((20, 40), (40, 80)):
        assert temps[b] < 2.6 * temps[a], (
            f"temp memory grew {temps[b] / temps[a]:.2f}x from N={a} to N={b}: {temps}"
        )
