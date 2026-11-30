#!/usr/bin/env python3
"""Non-certified numerical geometry duals for SupportScope phase 1.5.

This file implements the preregistered G-tilde prototype, not a certificate.  It uses
only source-OKS cache values, GT geometry, support metadata, and the fact that a detection
keypoint has one shared 2-D location across every GT in an image.  Target OKS oracle values
and raw prediction coordinates are not inputs.

For source constraints ``|F_h(x)-q_h| <= eps_h`` and objective ``G(x)``, every multiplier
vector mu gives the weak-dual expression

    sum_j sup_z [g_j(z) + sum_h mu_h f_hj(z)]
      - sum_h mu_h q_h + sum_h |mu_h| eps_h.

The last term is retained explicitly.  The 2-D suprema are estimated by multistart local
optimization.  A separate finite-box grid estimate adds a global Lipschitz radius term to
the best grid value.  Ordinary floating point, local multiplier search, and the absence of
an exterior tail proof mean that *every* result here is labelled G-tilde and non-certified.
"""

from __future__ import annotations

import math
import heapq
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from build_cache_from_coco import EPS, VARS


NONCERTIFIED_LABEL = "G_tilde (non-certified numerical estimate)"


@dataclass(frozen=True)
class Kernel2D:
    """One point-Gaussian or expanded-box-distance OKS kernel."""

    kind: str
    geometry: Tuple[float, float, float, float]
    scale2: float

    @property
    def scale(self) -> float:
        return math.sqrt(self.scale2)

    @property
    def center(self) -> np.ndarray:
        x0, x1, y0, y1 = self.geometry
        return np.asarray([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=float)

    def value_grad(self, point: np.ndarray) -> Tuple[float, np.ndarray]:
        x0, x1, y0, y1 = self.geometry
        x, y = float(point[0]), float(point[1])
        if self.kind == "point":
            dx, dy = x - x0, y - y0
        elif self.kind == "box":
            px = min(max(x, x0), x1)
            py = min(max(y, y0), y1)
            dx, dy = x - px, y - py
        else:
            raise ValueError(f"unknown kernel kind {self.kind!r}")
        value = math.exp(-(dx * dx + dy * dy) / (2.0 * self.scale2))
        return value, np.asarray([-value * dx / self.scale2, -value * dy / self.scale2])

    def values(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x0, x1, y0, y1 = self.geometry
        if self.kind == "point":
            dx, dy = x - x0, y - y0
        elif self.kind == "box":
            dx = np.maximum(0.0, x0 - x) + np.maximum(0.0, x - x1)
            dy = np.maximum(0.0, y0 - y) + np.maximum(0.0, y - y1)
        else:
            raise ValueError(f"unknown kernel kind {self.kind!r}")
        return np.exp(-(dx * dx + dy * dy) / (2.0 * self.scale2))

    @property
    def global_lipschitz(self) -> float:
        # max_r r/s^2 exp(-r^2/(2s^2)) = exp(-1/2)/s.  The same bound applies to
        # distance-to-rectangle because projection onto a closed rectangle is 1-Lipschitz.
        return math.exp(-0.5) / self.scale

    def cell_lipschitz(self, cell: Tuple[float, float, float, float]) -> float:
        """A gradient-norm bound specialized to one axis-aligned cell."""
        r_min, r_max = self.cell_distance_range(cell)

        def gradient_at_radius(radius: float) -> float:
            return radius / self.scale2 * math.exp(-(radius * radius) / (2.0 * self.scale2))

        values = [gradient_at_radius(r_min), gradient_at_radius(r_max)]
        if r_min <= self.scale <= r_max:
            values.append(self.global_lipschitz)
        return max(values)

    def cell_distance_range(
        self, cell: Tuple[float, float, float, float]
    ) -> Tuple[float, float]:
        cx0, cx1, cy0, cy1 = cell
        x0, x1, y0, y1 = self.geometry

        def point_box_distance(px: float, py: float) -> float:
            dx = max(0.0, x0 - px) + max(0.0, px - x1)
            dy = max(0.0, y0 - py) + max(0.0, py - y1)
            return math.hypot(dx, dy)

        if self.kind == "point":
            dx_min = max(0.0, x0 - cx1, cx0 - x0)
            dy_min = max(0.0, y0 - cy1, cy0 - y0)
            r_min = math.hypot(dx_min, dy_min)
        elif self.kind == "box":
            dx_min = max(0.0, x0 - cx1, cx0 - x1)
            dy_min = max(0.0, y0 - cy1, cy0 - y1)
            r_min = math.hypot(dx_min, dy_min)
        else:
            raise ValueError(f"unknown kernel kind {self.kind!r}")
        r_max = max(
            point_box_distance(px, py)
            for px in (cx0, cx1)
            for py in (cy0, cy1)
        )

        return r_min, r_max

    def cell_value_bounds(
        self, cell: Tuple[float, float, float, float]
    ) -> Tuple[float, float]:
        r_min, r_max = self.cell_distance_range(cell)
        lower = math.exp(-(r_max * r_max) / (2.0 * self.scale2))
        upper = math.exp(-(r_min * r_min) / (2.0 * self.scale2))
        return lower, upper


@dataclass(frozen=True)
class SourceConstraint:
    annotation: Mapping[str, Any]
    support: float
    cached_oks: float
    tolerance: float


@dataclass(frozen=True)
class ObjectiveTerm:
    annotation: Mapping[str, Any]
    support: float
    coefficient: float


def gt_kernels(annotation: Mapping[str, Any], support: float) -> Tuple[Dict[int, Kernel2D], int]:
    keypoints = annotation["keypoints"]
    visible = [j for j, value in enumerate(keypoints[2::3]) if float(value) > 0.0]
    out: Dict[int, Kernel2D] = {}
    if visible:
        for j in visible:
            x = float(keypoints[3 * j])
            y = float(keypoints[3 * j + 1])
            out[j] = Kernel2D(
                "point",
                (x, x, y, y),
                float(VARS[j]) * (float(support) + EPS),
            )
        return out, len(visible)

    x, y, width, height = map(float, annotation["bbox"])
    geometry = (x - width, x + 2.0 * width, y - height, y + 2.0 * height)
    for j in range(len(VARS)):
        out[j] = Kernel2D(
            "box",
            geometry,
            float(VARS[j]) * (float(support) + EPS),
        )
    return out, len(VARS)


def _mixture_value_grad(
    point: np.ndarray, terms: Sequence[Tuple[float, Kernel2D]]
) -> Tuple[float, np.ndarray]:
    value = 0.0
    grad = np.zeros(2, dtype=float)
    for weight, kernel in terms:
        term_value, term_grad = kernel.value_grad(point)
        value += float(weight) * term_value
        grad += float(weight) * term_grad
    return float(value), grad


def _region(terms: Sequence[Tuple[float, Kernel2D]], margin_scales: float) -> Tuple[float, float, float, float]:
    kernels = [kernel for weight, kernel in terms if weight != 0.0]
    if not kernels:
        return (-1.0, 1.0, -1.0, 1.0)
    margin = float(margin_scales) * max(kernel.scale for kernel in kernels)
    return (
        min(kernel.geometry[0] for kernel in kernels) - margin,
        max(kernel.geometry[1] for kernel in kernels) + margin,
        min(kernel.geometry[2] for kernel in kernels) - margin,
        max(kernel.geometry[3] for kernel in kernels) + margin,
    )


def maximize_mixture_2d(
    terms: Sequence[Tuple[float, Kernel2D]],
    grid_n: int = 21,
    multistarts: int = 6,
    maxiter: int = 100,
    margin_scales: float = 6.0,
    adaptive_abs_tolerance: float = 2e-4,
    adaptive_max_cells: int = 4000,
) -> Dict[str, Any]:
    """Local best plus a Lipschitz upper estimate over one explicit finite rectangle."""
    if not terms or all(float(weight) == 0.0 for weight, _ in terms):
        return {
            "label": NONCERTIFIED_LABEL,
            "local_best": 0.0,
            "finite_region_lipschitz_upper_estimate": 0.0,
            "local_to_finite_upper_gap": 0.0,
            "finite_region": [-1.0, 1.0, -1.0, 1.0],
            "grid_n": int(grid_n),
            "lipschitz_bound": 0.0,
            "tail_bound_proved": False,
            "optimizer_successes": 0,
            "optimizer_runs": 0,
            "adaptive_cells": 0,
        }
    if grid_n < 2:
        raise ValueError("grid_n must be at least 2")
    xmin, xmax, ymin, ymax = _region(terms, margin_scales)
    dx = (xmax - xmin) / grid_n
    dy = (ymax - ymin) / grid_n
    xs = xmin + (np.arange(grid_n) + 0.5) * dx
    ys = ymin + (np.arange(grid_n) + 0.5) * dy
    x_grid, y_grid = np.meshgrid(xs, ys, indexing="xy")
    values = np.zeros_like(x_grid)
    for weight, kernel in terms:
        values += float(weight) * kernel.values(x_grid, y_grid)
    flat_order = np.argsort(values.ravel())[::-1]
    starts: List[np.ndarray] = []
    for index in flat_order[: max(1, int(multistarts))]:
        iy, ix = np.unravel_index(int(index), values.shape)
        starts.append(np.asarray([xs[ix], ys[iy]], dtype=float))
    for _, kernel in terms:
        if len(starts) >= max(1, int(multistarts)):
            break
        starts.append(kernel.center)

    local_best = float(values.ravel()[flat_order[0]])
    successes = 0

    def objective(point: np.ndarray) -> Tuple[float, np.ndarray]:
        value, grad = _mixture_value_grad(point, terms)
        return -value, -grad

    bounds = [(xmin, xmax), (ymin, ymax)]
    for start in starts:
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-9},
        )
        value = -float(result.fun)
        if math.isfinite(value):
            local_best = max(local_best, value)
        successes += int(bool(result.success))

    lipschitz = sum(abs(float(weight)) * kernel.global_lipschitz for weight, kernel in terms)
    cell_radius = math.hypot(dx, dy) / 2.0
    positive_weight_upper = sum(max(0.0, float(weight)) for weight, _ in terms)

    def cell_upper(cell: Tuple[float, float, float, float]) -> Tuple[float, float]:
        ax0, ax1, ay0, ay1 = cell
        center = np.asarray([(ax0 + ax1) / 2.0, (ay0 + ay1) / 2.0])
        value, _ = _mixture_value_grad(center, terms)
        radius = math.hypot(ax1 - ax0, ay1 - ay0) / 2.0
        local_lipschitz = sum(
            abs(float(weight)) * kernel.cell_lipschitz(cell) for weight, kernel in terms
        )
        lipschitz_upper = value + local_lipschitz * radius
        kernel_range_upper = 0.0
        for weight, kernel in terms:
            lower, upper = kernel.cell_value_bounds(cell)
            kernel_range_upper += float(weight) * (upper if weight >= 0.0 else lower)
        return min(lipschitz_upper, kernel_range_upper), value

    heap: List[Tuple[float, int, Tuple[float, float, float, float]]] = []
    serial = 0
    for iy in range(grid_n):
        for ix in range(grid_n):
            cell = (
                xmin + ix * dx,
                xmin + (ix + 1) * dx,
                ymin + iy * dy,
                ymin + (iy + 1) * dy,
            )
            upper, _ = cell_upper(cell)
            heapq.heappush(heap, (-upper, serial, cell))
            serial += 1
    created_cells = len(heap)
    while heap and created_cells < int(adaptive_max_cells):
        current_upper = min(positive_weight_upper, -heap[0][0])
        if current_upper <= local_best + float(adaptive_abs_tolerance):
            break
        _, _, cell = heapq.heappop(heap)
        ax0, ax1, ay0, ay1 = cell
        if (ax1 - ax0) >= (ay1 - ay0):
            middle = (ax0 + ax1) / 2.0
            children = ((ax0, middle, ay0, ay1), (middle, ax1, ay0, ay1))
        else:
            middle = (ay0 + ay1) / 2.0
            children = ((ax0, ax1, ay0, middle), (ax0, ax1, middle, ay1))
        for child in children:
            upper, _ = cell_upper(child)
            heapq.heappush(heap, (-upper, serial, child))
            serial += 1
        created_cells += 2
    finite_upper = min(positive_weight_upper, -heap[0][0] if heap else positive_weight_upper)
    # The true unbounded-domain supremum is at least the zero limit at infinity.  Including
    # that candidate is numerically sensible but is NOT an exterior tail proof.
    local_best = max(0.0, local_best)
    finite_upper = max(0.0, finite_upper, local_best)
    return {
        "label": NONCERTIFIED_LABEL,
        "local_best": local_best,
        "finite_region_lipschitz_upper_estimate": finite_upper,
        "local_to_finite_upper_gap": finite_upper - local_best,
        "finite_region": [xmin, xmax, ymin, ymax],
        "grid_n": int(grid_n),
        "lipschitz_bound": lipschitz,
        "algebraic_positive_weight_upper": positive_weight_upper,
        "cell_radius": cell_radius,
        "margin_scales": float(margin_scales),
        "tail_bound_proved": False,
        "optimizer_successes": successes,
        "optimizer_runs": len(starts),
        "adaptive_abs_tolerance": float(adaptive_abs_tolerance),
        "adaptive_max_cells": int(adaptive_max_cells),
        "adaptive_cells": created_cells,
        "cell_upper_method": "minimum of local-Lipschitz and exact kernel-range cell bounds",
    }


class GeometryDualProblem:
    """A separable weak-dual problem with one 2-D subproblem per keypoint type."""

    def __init__(
        self,
        objectives: Sequence[ObjectiveTerm],
        constraints: Sequence[SourceConstraint],
    ) -> None:
        if not constraints:
            raise ValueError("at least one source-OKS constraint is required")
        self.objectives = list(objectives)
        self.constraints = list(constraints)
        self.objective_terms: List[List[Tuple[float, Kernel2D]]] = [[] for _ in VARS]
        self.constraint_terms: List[List[List[Tuple[float, Kernel2D]]]] = [
            [[] for _ in VARS] for _ in constraints
        ]
        for objective in self.objectives:
            kernels, count = gt_kernels(objective.annotation, objective.support)
            for j, kernel in kernels.items():
                self.objective_terms[j].append((float(objective.coefficient) / count, kernel))
        for h, constraint in enumerate(self.constraints):
            kernels, count = gt_kernels(constraint.annotation, constraint.support)
            for j, kernel in kernels.items():
                self.constraint_terms[h][j].append((1.0 / count, kernel))

    def mixture(self, j: int, multipliers: Sequence[float]) -> List[Tuple[float, Kernel2D]]:
        terms = list(self.objective_terms[j])
        for h, multiplier in enumerate(multipliers):
            for weight, kernel in self.constraint_terms[h][j]:
                terms.append((float(multiplier) * weight, kernel))
        return terms

    def evaluate(
        self,
        multipliers: Sequence[float],
        *,
        grid_n: int,
        multistarts: int,
        maxiter: int,
        margin_scales: float,
        retain_subproblems: bool,
        adaptive_abs_tolerance: float = 2e-4,
        adaptive_max_cells: int = 4000,
    ) -> Dict[str, Any]:
        mu = np.asarray(multipliers, dtype=float)
        if mu.shape != (len(self.constraints),):
            raise ValueError("multiplier shape mismatch")
        subproblems = [
            maximize_mixture_2d(
                self.mixture(j, mu),
                grid_n=grid_n,
                multistarts=multistarts,
                maxiter=maxiter,
                margin_scales=margin_scales,
                adaptive_abs_tolerance=adaptive_abs_tolerance,
                adaptive_max_cells=adaptive_max_cells,
            )
            for j in range(len(VARS))
        ]
        q = np.asarray([x.cached_oks for x in self.constraints], dtype=float)
        eps = np.asarray([x.tolerance for x in self.constraints], dtype=float)
        constant = -float(np.dot(mu, q))
        tolerance_penalty = float(np.dot(np.abs(mu), eps))
        local = sum(x["local_best"] for x in subproblems) + constant + tolerance_penalty
        finite = (
            sum(x["finite_region_lipschitz_upper_estimate"] for x in subproblems)
            + constant
            + tolerance_penalty
        )
        result = {
            "label": NONCERTIFIED_LABEL,
            "multipliers": mu.tolist(),
            "constraint_constant": constant,
            "tolerance_penalty_abs_mu_epsilon": tolerance_penalty,
            "local_dual_estimate": local,
            "finite_region_lipschitz_dual_estimate": finite,
            "local_to_finite_upper_gap": finite - local,
            "tail_bound_proved": False,
        }
        if retain_subproblems:
            result["subproblems"] = subproblems
        return result


def optimize_geometry_dual(
    problem: GeometryDualProblem,
    *,
    multiplier_bounds: Sequence[float] = (2.0, 8.0),
    outer_starts: int = 3,
    outer_maxiter: int = 30,
    search_grid_n: int = 7,
    final_grid_n: int = 25,
    multistarts: int = 5,
    inner_maxiter: int = 80,
    margin_scales: float = 6.0,
    adaptive_abs_tolerance: float = 2e-4,
    adaptive_max_cells: int = 4000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Local multiplier search, followed by finite-region diagnostics for each candidate."""
    rng = np.random.default_rng(seed)
    dimension = len(problem.constraints)
    candidate_records: List[Dict[str, Any]] = []

    def search_value(mu: np.ndarray) -> float:
        return float(
            problem.evaluate(
                mu,
                grid_n=search_grid_n,
                multistarts=max(2, multistarts // 2),
                maxiter=max(20, inner_maxiter // 2),
                margin_scales=margin_scales,
                retain_subproblems=False,
                adaptive_abs_tolerance=math.inf,
                adaptive_max_cells=search_grid_n * search_grid_n,
            )["local_dual_estimate"]
        )

    raw_candidates: List[Tuple[float, np.ndarray, str, bool, int]] = []
    raw_candidates.append((math.inf, np.zeros(dimension), "zero", True, 0))
    for bound in multiplier_bounds:
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError("multiplier bounds must be finite and positive")
        starts = [np.zeros(dimension)]
        for _ in range(max(0, int(outer_starts) - 1)):
            starts.append(rng.uniform(-bound, bound, size=dimension))
        for start_index, start in enumerate(starts):
            result = minimize(
                search_value,
                start,
                method="Powell",
                bounds=[(-bound, bound)] * dimension,
                options={"maxiter": int(outer_maxiter), "xtol": 1e-3, "ftol": 1e-4},
            )
            raw_candidates.append(
                (
                    float(result.fun),
                    np.asarray(result.x, dtype=float),
                    f"powell_bound_{bound:g}_start_{start_index}",
                    bool(result.success),
                    int(result.nfev),
                )
            )

    # Deduplicate nearly identical candidates before the more expensive diagnostic grid.
    unique: Dict[Tuple[float, ...], Tuple[float, np.ndarray, str, bool, int]] = {}
    for item in raw_candidates:
        key = tuple(np.round(item[1], decimals=7))
        if key not in unique or item[0] < unique[key][0]:
            unique[key] = item
    for search_estimate, mu, origin, success, evaluations in unique.values():
        diagnostic = problem.evaluate(
            mu,
            grid_n=final_grid_n,
            multistarts=multistarts,
            maxiter=inner_maxiter,
            margin_scales=margin_scales,
            retain_subproblems=True,
            adaptive_abs_tolerance=adaptive_abs_tolerance,
            adaptive_max_cells=adaptive_max_cells,
        )
        diagnostic.update(
            {
                "origin": origin,
                "outer_search_local_estimate": search_estimate,
                "outer_optimizer_success": success,
                "outer_function_evaluations": evaluations,
            }
        )
        candidate_records.append(diagnostic)
    best = min(candidate_records, key=lambda x: x["finite_region_lipschitz_dual_estimate"])
    return {
        "label": NONCERTIFIED_LABEL,
        "weak_dual_formula_includes_abs_mu_epsilon": True,
        "tail_bound_proved": False,
        "selected_by": "minimum finite-region Lipschitz dual estimate among locally searched multipliers",
        "best": best,
        "candidates": candidate_records,
        "settings": {
            "multiplier_bounds": list(map(float, multiplier_bounds)),
            "outer_starts": int(outer_starts),
            "outer_maxiter": int(outer_maxiter),
            "search_grid_n": int(search_grid_n),
            "final_grid_n": int(final_grid_n),
            "multistarts": int(multistarts),
            "inner_maxiter": int(inner_maxiter),
            "margin_scales": float(margin_scales),
            "adaptive_abs_tolerance": float(adaptive_abs_tolerance),
            "adaptive_max_cells": int(adaptive_max_cells),
            "seed": int(seed),
        },
    }


def estimate_target_interval(
    target_annotation: Mapping[str, Any],
    target_support: float,
    constraints: Sequence[SourceConstraint],
    **settings: Any,
) -> Dict[str, Any]:
    upper_problem = GeometryDualProblem(
        [ObjectiveTerm(target_annotation, target_support, 1.0)], constraints
    )
    lower_problem = GeometryDualProblem(
        [ObjectiveTerm(target_annotation, target_support, -1.0)], constraints
    )
    upper = optimize_geometry_dual(upper_problem, **settings)
    negative_lower = optimize_geometry_dual(lower_problem, **settings)
    upper_value = upper["best"]["finite_region_lipschitz_dual_estimate"]
    lower_value = -negative_lower["best"]["finite_region_lipschitz_dual_estimate"]
    return {
        "label": NONCERTIFIED_LABEL,
        "lower_estimate": max(0.0, lower_value),
        "upper_estimate": min(1.0, upper_value),
        "raw_lower_estimate": lower_value,
        "raw_upper_estimate": upper_value,
        "upper_dual": upper,
        "negative_lower_dual": negative_lower,
        "tail_bound_proved": False,
    }


def estimate_preference_difference(
    left_annotation: Mapping[str, Any],
    left_target_support: float,
    right_annotation: Mapping[str, Any],
    right_target_support: float,
    constraints: Sequence[SourceConstraint],
    **settings: Any,
) -> Dict[str, Any]:
    objectives = [
        ObjectiveTerm(left_annotation, left_target_support, 1.0),
        ObjectiveTerm(right_annotation, right_target_support, -1.0),
    ]
    upper = optimize_geometry_dual(GeometryDualProblem(objectives, constraints), **settings)
    reverse = [
        ObjectiveTerm(left_annotation, left_target_support, -1.0),
        ObjectiveTerm(right_annotation, right_target_support, 1.0),
    ]
    negative_lower = optimize_geometry_dual(GeometryDualProblem(reverse, constraints), **settings)
    return {
        "label": NONCERTIFIED_LABEL,
        "lower_estimate": -negative_lower["best"]["finite_region_lipschitz_dual_estimate"],
        "upper_estimate": upper["best"]["finite_region_lipschitz_dual_estimate"],
        "upper_dual": upper,
        "negative_lower_dual": negative_lower,
        "tail_bound_proved": False,
    }

