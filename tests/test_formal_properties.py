from itertools import combinations

from sympy import And, Not, Or, Rational, Symbol, simplify
from sympy.logic.inference import satisfiable


def test_confusion_partition_is_disjoint_and_exhaustive():
    actual, predicted = Symbol('actual'), Symbol('predicted')
    cells = (actual & predicted, ~actual & predicted, ~actual & ~predicted, actual & ~predicted)
    assert all(satisfiable(And(a, b)) is False for a, b in combinations(cells, 2))
    assert satisfiable(Not(Or(*cells))) is False


def test_positive_affine_transform_preserves_comparisons():
    score, lo = Symbol('score', real=True), Symbol('lo', real=True)
    span = Symbol('positive_span', positive=True)
    above_threshold = Symbol('positive_difference', positive=True)
    scaled_difference = (score + above_threshold - lo) / span - (score - lo) / span
    assert simplify(scaled_difference).is_positive
    assert scaled_difference.subs(above_threshold, 0) == 0


def test_leaf_weight_globally_minimizes_regularized_quadratic():
    g, w = Symbol('G', real=True), Symbol('w', real=True)
    curvature = Symbol('H_plus_lambda', positive=True)
    optimum = -g / curvature
    quadratic = g * w + curvature * w**2 / 2
    gap = quadratic - quadratic.subs(w, optimum)
    assert simplify(gap - curvature * (w - optimum)**2 / 2) == 0
    assert quadratic.subs(w, optimum) == -g**2 / (2 * curvature)


def test_convex_fusion_cannot_go_outside_component_scores():
    lower = Symbol('lower', real=True)
    gap = Symbol('positive_gap', positive=True)
    upper = lower + gap
    blend = Rational(7, 10) * upper + Rational(3, 10) * lower
    assert simplify(blend - lower).is_positive
    assert simplify(upper - blend).is_positive
    assert blend.subs(gap, 0) == lower
