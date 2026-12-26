"""Each detector must do what its name and documentation say."""

import itertools

import numpy as np
import pytest
from scipy.spatial.distance import cdist

import nsa_test_lab as nsa
from nsa_test_lab.factory import MODEL_CLASSES, MODEL_INFO
from nsa_test_lab.models import BaseSphereNSA
from nsa_test_lab.models.densa import ellipsoid_distance
from nsa_test_lab.models.od_nsa import density_radii, prune_contained
from nsa_test_lab.models.reduced_overlap_nsa import overlap
from nsa_test_lab.models.vor_nsa import grow_ball
from nsa_test_lab.utils import SelfSpace, estimate_coverage

# These can match a training sample: ORNSA suppresses self outliers by
# design, and the published test of the interface detector is approximate
# for self samples inside the region.
NOT_SELF_TOLERANT = {"ORNSA", "OALIDetector"}
# Detectors with their own notion of the self radius.
OWN_SELF_RADIUS = NOT_SELF_TOLERANT | {
    "AINSA", "ANSA", "BIORVNSA", "BoundaryVDetector", "DENSA", "FtNSA",
    "HNSAIDSA", "NSAII", "ODNSA", "PRR2NSA"}


@pytest.mark.parametrize("name", sorted(set(MODEL_CLASSES)
                                        - NOT_SELF_TOLERANT))
def test_no_detector_matches_self(name, moons):
    """The defining property of negative selection."""
    model = MODEL_CLASSES[name](random_state=0).fit(moons)
    assert model.decision_function(moons).max() <= 1e-9


@pytest.mark.parametrize("name", sorted(
    n for n, c in MODEL_CLASSES.items()
    if issubclass(c, BaseSphereNSA) and n not in OWN_SELF_RADIUS))
def test_spheres_respect_the_self_radius(name, moons):
    model = MODEL_CLASSES[name](random_state=0).fit(moons)
    space = model.space_
    used = space.samples
    gap = cdist(model.detectors_, used).min(axis=1)
    assert (model.detector_radii_ > 0).all()
    assert (model.detector_radii_ + space.self_radius <= gap + 1e-9).all()
    # Hence the score can never exceed the distance to self.
    points = space.sample(np.random.RandomState(1), 500)
    bound = cdist(points, used).min(axis=1) - space.self_radius
    assert (model._score(points) <= bound + 1e-9).all()


def test_variants_are_distinct(data, rng):
    """No detector may be an alias of another one."""
    X_train, X_test, _ = data
    mix = rng.normal(size=(2, 3))
    X_train = np.hstack([X_train, X_train @ mix])
    X_test = np.hstack([X_test, X_test @ mix])
    nonself = rng.uniform(-6, 6, size=(15, 5))
    X_all = np.vstack([X_train, nonself])
    y_all = np.r_[np.zeros(len(X_train), int), np.ones(15, int)]
    scores = {}
    for name, cls in MODEL_CLASSES.items():
        # Labels and feedback are part of what defines some variants.
        labelled = MODEL_INFO[name].semi_supervised
        model = cls(random_state=0).fit(
            *((X_all, y_all) if labelled else (X_train,)))
        if MODEL_INFO[name].online:
            model.partial_fit(X_train.mean(axis=0, keepdims=True))
        scores[name] = model.decision_function(X_test)
    same = {(a, b) for a, b in itertools.combinations(scores, 2)
            if np.allclose(scores[a], scores[b])}
    # IVRNSA speeds up V-detector and is meant to find the same detectors.
    assert same <= {("VDetector", "IVRNSA")}


def test_hidden_neighbour_score_is_gone(moons):
    """Regression: 0.x scores were 1-NN distances with a token NSA term."""
    few = nsa.VDetector(n_detectors=1, random_state=0).fit(moons)
    center, radius = few.detectors_[0], few.detector_radii_[0]
    points = few.space_.sample(np.random.RandomState(0), 50)
    expected = radius - np.linalg.norm(points - center, axis=1)
    assert np.allclose(few._score(points), expected)


def test_rnsa_uses_one_radius(moons):
    model = nsa.RNSA(radius=0.1, n_detectors=40, random_state=0).fit(moons)
    assert np.allclose(model.detector_radii_, 0.1)


@pytest.mark.parametrize("cls", [nsa.RRNSA, nsa.OptimizedNSA])
def test_annealing_reduces_overlap(cls, moons):
    before, after = cls(random_state=0).fit(moons).energy_
    assert after < before


def test_rrnsa_estimates_detector_count(moons):
    model = nsa.RRNSA(radius=0.4, n_detectors=500, random_state=0).fit(moons)
    assert model.n_detectors_ < 100
    assert 0 < model.nonself_fraction_ < 1


def test_v_detector_coverage_stop(data):
    model = nsa.VDetector(n_detectors=2000, max_candidates=200000,
                          target_coverage=0.9, random_state=0).fit(data[0])
    assert model.coverage_reached_
    assert model.coverage_lower_bound_ >= 0.9
    assert model.n_detectors_ < 2000
    assert estimate_coverage(model, 5000, random_state=1) >= 0.9


def test_more_detectors_cover_more(moons):
    low, high = (estimate_coverage(nsa.VDetector(
        n_detectors=n, random_state=0).fit(moons), random_state=0)
        for n in (5, 100))
    assert high > low


def test_iv_rnsa_skips_tolerance_checks(moons):
    model = nsa.IVRNSA(random_state=0).fit(moons)
    assert model.n_skipped_ > 5 * model.n_tolerance_checks_


def test_boundary_detector_gets_closer_to_self(moons):
    plain = nsa.VDetector(random_state=0).fit(moons)
    aware = nsa.BoundaryVDetector(random_state=0).fit(moons)
    assert 0 < aware.boundary_self_.mean() < 1
    assert estimate_coverage(aware, random_state=0) >= \
        estimate_coverage(plain, random_state=0) - 0.02
    gap = cdist(aware.detectors_, aware.space_.samples).min(axis=1)
    assert (gap - aware.detector_radii_).min() < aware.space_.self_radius / 2


@pytest.mark.parametrize("cls", [nsa.RENNSA, nsa.BIORVNSA])
def test_overlap_limit_holds(cls, moons):
    model = cls(max_overlap=0.3, random_state=0).fit(moons)
    gap = cdist(model.detectors_, model.detectors_)
    radii = model.detector_radii_
    value = overlap(gap, radii[:, None], radii[None, :])
    np.fill_diagonal(value, 0)
    assert value.max() <= 0.3 + 1e-9


def test_grid_detectors_are_empty_cells(moons):
    model = nsa.GridNSA(n_detectors=1000, random_state=0).fit(moons)
    occupied = {tuple(c) for c in model._cells(model.space_.samples)}
    assert occupied.isdisjoint(map(tuple, model.detectors_))
    assert len(occupied) + model.n_nonself_cells_ == 64


def test_grid_file_splits_crowded_regions(moons):
    model = nsa.GFRNSA(leaf_size=5, random_state=0).fit(moons)
    low, high = model.cells_[:, 0], model.cells_[:, 1]
    box = np.prod(model.space_.high - model.space_.low)
    assert np.isclose(np.prod(high - low, axis=1).sum(), box)
    assert len(model.cells_) > len(moons) / 5


@pytest.mark.parametrize("size", ["constant", "variable"])
def test_boundary_layer_encloses_self(size, moons):
    model = nsa.FBNSA(detector_size=size).fit(moons)
    self_cells = set(map(tuple, model.self_cells_))
    assert self_cells.isdisjoint(map(tuple, model.detectors_))
    inner = [tuple(c + step) in self_cells or tuple(c + step) in set(
        map(tuple, model.detectors_)) for c in model.self_cells_
        for step in (np.array([0, 1]), np.array([1, 0]))]
    assert all(inner)
    # Deterministic: the seed has no influence.
    again = nsa.FBNSA(detector_size=size, random_state=9).fit(moons)
    assert np.array_equal(model.decision_function(moons),
                          again.decision_function(moons))


def test_variable_boundary_cells_vary(moons):
    constant = nsa.FBNSA().fit(moons)
    variable = nsa.FBNSA(detector_size="variable").fit(moons)
    assert np.ptp(np.diff(constant.edges_[0])) < 1e-9
    assert np.ptp(np.diff(variable.edges_[0])) > 1e-3


@pytest.mark.parametrize("d", [2, 3, 6])
def test_grown_balls_end_at_voronoi_vertices(d, rng):
    sites = rng.rand(30, d)
    low, high = np.full(d, -0.5), np.full(d, 1.5)
    for start in rng.uniform(-0.5, 1.5, size=(20, d)):
        vertex = grow_ball(start, sites, low, high, rng)
        distance = np.linalg.norm(sites - vertex, axis=1)
        equidistant = np.sum(distance < distance.min() + 1e-7)
        on_faces = np.sum((vertex < low + 1e-9) | (vertex > high - 1e-9))
        # A vertex is fixed by d + 1 sites, or by a face for each missing one.
        assert equidistant + on_faces >= d + 1


def test_ornsa_ignores_outliers_but_protects_boundary(data):
    X = np.vstack([data[0], [[0.0, 0.0]]])
    model = nsa.ORNSA(random_state=0).fit(X)
    assert model.self_type_[-1] == 2
    assert (model.self_type_ == 1).any()
    assert model.is_nonself([[0.0, 0.0]])[0]
    assert not nsa.VDetector(random_state=0).fit(X).is_nonself([[0.0, 0.0]])


def test_further_training_reduces_self_samples(data):
    model = nsa.FtNSA(random_state=0).fit(data[0])
    assert len(model.self_detectors_) < len(data[0]) / 2
    gap = cdist(model.space_.samples, model.self_detectors_).min(axis=1)
    assert gap.max() <= model.self_detector_radius_


@pytest.mark.parametrize("cls", [nsa.CBNSA, nsa.PRR2NSA])
def test_cluster_balls_contain_self(cls, moons):
    model = cls(n_clusters=8, random_state=0).fit(moons)
    assert len(model.cluster_centers_) == 8
    gap = cdist(model.space_.samples, model.cluster_centers_)
    assert ((gap - model.cluster_radii_).min(axis=1) <= 1e-9).all()


def test_cluster_balls_on_large_data(rng):
    model = nsa.CBNSA(random_state=0).fit(rng.normal(size=(2500, 2)))
    gap = cdist(model.space_.samples, model.cluster_centers_)
    assert ((gap - model.cluster_radii_).min(axis=1) <= 1e-9).all()


def test_hierarchy_refines(moons):
    sizes = nsa.HCRNSA(random_state=0).fit(moons).level_sizes_
    balls = [n for n, _ in sizes]
    assert balls[0] == 1
    assert balls == sorted(balls)
    assert sizes[-1][1] > 0


def test_ellipsoid_distance_matches_sampling(rng):
    axes = np.array([0.3, 1.0])
    points = np.array([[1.0, 1.0], [0.0, 2.0], [0.1, 0.1]])
    angle = np.linspace(0, 2 * np.pi, 200001)
    surface = axes * np.c_[np.cos(angle), np.sin(angle)]
    expected = [np.linalg.norm(surface - p, axis=1).min() for p in points]
    result = ellipsoid_distance(points, axes)
    assert np.allclose(result[:2], expected[:2], atol=1e-6)
    assert result[2] == -1


def test_densa_detectors_stay_outside_the_mixture(moons):
    model = nsa.DENSA(random_state=0).fit(moons)
    for mean, vectors, axes in model.ellipsoids_:
        gap = ellipsoid_distance(
            (model.detectors_ - mean) @ vectors, axes)
        assert (model.detector_radii_ <= gap + 1e-9).all()


def test_antigen_nsa_generates_inside_the_subspaces(rng):
    X = rng.rand(300, 4)
    X[:100, 2:] = 0.0
    X[100:150, :2] = 0.0
    model = nsa.AntigenNSA(random_state=0).fit(X)
    assert list(model.subspace_density_) == [150, 100, 50]
    counts = model.subspace_detectors_
    assert counts.sum() == model.n_detectors_ and (counts > 0).all()
    start = np.r_[0, np.cumsum(counts)]
    for mask, first, last in zip(model.subspaces_, start, start[1:]):
        assert (model.detectors_[first:last][:, ~mask] == 0).all()


def test_antigen_nsa_accepts_many_sparse_subspaces(rng):
    """Regression: 2.0.0 failed when a subspace got no candidate."""
    X = rng.rand(120, 12) * (rng.rand(120, 12) > 0.4)
    model = nsa.AntigenNSA(max_candidates=50, random_state=0).fit(X)
    assert len(model.subspaces_) > 50
    assert (model.subspace_detectors_ == 0).any()
    assert np.isfinite(model.decision_function(X)).all()


def test_antigen_nsa_suppresses_by_angle(moons):
    def inside_an_earlier_one(angle):
        model = nsa.AntigenNSA(suppression_angle=angle, suppression_rate=1e9,
                               random_state=0).fit(moons)
        gap = cdist(model.detectors_, model.detectors_)
        return np.tril(gap < model.detector_radii_, -1).any(axis=1).sum()

    # At 180 degrees every covered candidate is suppressed; at 90 those on
    # the far side of a detector, seen from self, are kept.
    assert inside_an_earlier_one(180) == 0
    assert inside_an_earlier_one(90) > 0


def test_antigen_nsa_stops_at_the_suppression_rate(moons):
    few, many = (nsa.AntigenNSA(suppression_rate=rate, random_state=0).fit(
        moons).n_detectors_ for rate in (0.2, 5.0))
    assert few < many


def test_evolution_never_loses_the_best(moons):
    model = nsa.EvoSeedRNSA(optimization_iter=8, random_state=0).fit(moons)
    assert (np.diff(model.fitness_history_) >= 0).all()
    assert model.fitness_history_[-1] > model.fitness_history_[0]


@pytest.mark.parametrize("cls", [nsa.NSADE, nsa.NSAPSO, nsa.GANSA,
                                 nsa.ClonalNSA, nsa.CNSA])
def test_optimisation_improves_small_populations(cls, moons):
    """With few detectors, good placement must beat no optimisation."""
    def coverage(iterations):
        return np.mean([estimate_coverage(cls(
            n_detectors=8, optimization_iter=iterations, random_state=s
        ).fit(moons), random_state=0) for s in range(5)])

    assert coverage(20) > coverage(1)


def test_od_nsa_sets_self_radii_by_density(moons):
    model = nsa.ODNSA(random_state=0).fit(moons)
    space = model.space_
    mean = cdist(space.samples, space.samples).sum(axis=1) / (
        len(space.samples) - 1)
    radii = density_radii(space.samples, space.self_radius)
    assert radii.argmax() == mean.argmin()
    assert radii.max() == pytest.approx(space.self_radius)
    # The least dense sample would get zero.
    assert radii.argmin() == mean.argmax()
    assert radii.min() == pytest.approx(0.75 * np.sort(radii)[1])
    assert (np.diff(radii[np.argsort(mean)][:-1]) <= 1e-12).all()
    gap = cdist(model.detectors_, model.self_centers_) - model.self_radii_
    assert (model.detector_radii_ <= gap.min(axis=1) + 1e-9).all()


def test_od_nsa_removes_contained_self_samples():
    samples = np.array([[0.0, 0.0], [0.01, 0.0], [1.0, 1.0], [0.0, 0.0]])
    radii = np.array([0.2, 0.05, 0.1, 0.2])
    assert list(prune_contained(samples, radii)) == [0, 2]
    crowded = np.r_[np.zeros((30, 2)), np.eye(2), -np.eye(2)]
    model = nsa.ODNSA(random_state=0).fit(crowded)
    assert len(model.self_centers_) < len(crowded)


def test_io_rnsa_layers_go_from_far_to_near(moons):
    model = nsa.IORNSA(random_state=0).fit(moons)
    assert sum(model.level_sizes_) == model.n_detectors_
    last = model.level_sizes_[-1]
    assert last > 0
    assert model.detector_radii_[-last:].mean() < \
        model.detector_radii_[:model.level_sizes_[0]].mean()


def test_mnsa_positive_set_confirms_alarms(data):
    X_train, X_test, _ = data
    model = nsa.MNSA(random_state=0).fit(X_train)
    strings = np.unique(model._encode(model.space_.samples), axis=0)

    def matches_self(detectors):
        return np.array([model._margin(model._agreement(
            strings, detector, 0)).max() > 0 for detector in detectors])

    assert not matches_self(model.detectors_).any()
    assert matches_self(model.positive_detectors_).all()
    level = model.detection_level(X_test)
    assert set(np.unique(level)) == {0, 1, 2}
    assert np.array_equal(level == 2, model.is_nonself(X_test))
    scores = model.decision_function(X_test)
    assert scores[level == 1].min() > scores[level == 0].max()
    assert not model.detection_level(X_train).any()


def test_matrix_nsa_tests_a_ring_around_every_detector(moons):
    model = nsa.MatrixNSA(random_state=0).fit(moons)
    selves = model.space_.samples
    value = cdist(model.detectors_, selves) / np.sqrt(selves.shape[1])
    assert np.allclose(model.ring_low_, value.min(axis=1))
    assert np.allclose(model.ring_high_, value.max(axis=1))
    assert (model.ring_low_ >= model.matching_threshold_).all()
    # Closer to a detector than any self sample, and farther than any.
    inner = model.detectors_[:1]
    assert model._score(inner)[0] == pytest.approx(model.ring_low_[0])
    direction = np.array([[1.0, 0.0]])
    beyond = inner + direction * np.sqrt(2) * (model.ring_high_[0] + 0.1)
    single = nsa.MatrixNSA(n_detectors=1, random_state=0).fit(moons)
    assert single._score(beyond)[0] == pytest.approx(0.1)


def test_ainsa_antigens_regulate_the_self_radius(data, rng):
    X_train = data[0]
    attacks = rng.normal([0.0, 0.0], 0.15, size=(20, 2))
    X = np.vstack([X_train, attacks])
    y = np.r_[np.zeros(len(X_train), int), np.ones(20, int)]
    plain = nsa.AINSA(random_state=0).fit(X_train)
    model = nsa.AINSA(random_state=0).fit(X, y)
    assert not plain.self_radius_regulated_
    assert model.self_radius_regulated_
    assert model.space_.self_radius > plain.space_.self_radius
    gap = model.space_.nearest(model._transform(attacks))[0][:, 0]
    assert np.mean(gap >= model.space_.self_radius - 1e-12) >= 0.9
    fixed = nsa.AINSA(self_radius=0.05, random_state=0).fit(X, y)
    assert not fixed.self_radius_regulated_
    assert fixed.space_.self_radius == 0.05


def test_ainsa_clones_spread_from_the_self_boundary(moons):
    history = nsa.AINSA(random_state=0).fit(moons).coverage_history_
    assert history[0] < 0.1
    assert history[-1] > 0.9


def test_nssac_boxes_adapt_to_labelled_nonself(data):
    X_train = data[0]
    plain = nsa.NSSAC(random_state=0).fit(X_train)
    assert np.allclose(plain.self_box_sizes_, 0.5 ** (plain.max_depth_ + 1))
    gap = (np.abs(plain.space_.samples[:, None, :] - plain.self_boxes_)
           - plain.self_box_sizes_[:, None])
    assert (gap.max(axis=2).min(axis=1) <= 1e-12).all()
    other = nsa.NSSAC(random_state=1).fit(X_train)
    assert np.array_equal(other.self_boxes_, plain.self_boxes_)
    # A known non-self sample in a self box splits that box further.
    point = plain.scaler_.inverse_transform(plain.self_boxes_[:1])
    assert not plain.is_nonself(point)[0]
    model = nsa.NSSAC(random_state=0).fit(
        np.vstack([X_train, point]), np.r_[np.zeros(len(X_train), int), 1])
    assert model.is_nonself(point)[0]
    assert model.self_box_sizes_.min() < plain.self_box_sizes_.min()
    assert model.decision_function(X_train).max() <= 1e-9


def test_nsnad_drops_redundant_and_constant_features(rng):
    X = rng.normal(size=(200, 4))
    X = np.c_[X, X[:, 0] + 1e-3 * rng.normal(size=200), np.ones(200)]
    model = nsa.NSNAD(feature_subsample=4 / 6, random_state=0).fit(X)
    kept = set(model.feature_indices_)
    assert len(kept) == 4
    assert 5 not in kept
    assert len(kept & {0, 4}) == 1


def test_binary_rules(data):
    X_train, X_test, _ = data
    for rule in ("hamming", "rcb", "rchunk"):
        model = nsa.BinaryNSA(match_rule=rule, random_state=0).fit(X_train)
        strings = model._encode(model.space_.samples)
        for detector, start in zip(model.detectors_, model.chunk_starts_):
            equal = strings == detector
            if rule == "hamming":
                assert ((~equal).sum(axis=1) > model.r_).all()
            elif rule == "rchunk":
                part = equal[:, start:start + model.r_]
                assert not part.all(axis=1).any()
            else:
                width = model.r_
                runs = [equal[:, i:i + width].all(axis=1)
                        for i in range(model.n_bits_ - width + 1)]
                assert not np.any(runs)
    with pytest.raises(ValueError, match="match_rule"):
        nsa.BinaryNSA(match_rule="xor").fit(X_train)
    with pytest.raises(ValueError, match="r must be"):
        nsa.BinaryNSA(r=99).fit(X_train)


def test_binary_uses_every_feature(rng):
    """Regression: 0.x silently ignored features beyond ``n_bits``."""
    X = rng.rand(100, 60)
    model = nsa.BinaryNSA(n_bits=32, random_state=0).fit(X)
    assert model.n_bits_ == 180
    changed = X[:1].copy()
    changed[0, -1] = 1 - changed[0, -1]
    assert (model._encode(changed) != model._encode(X[:1])).any()


def test_rchunk_detects_exactly_unseen_chunks(rng):
    X = rng.randint(0, 4, size=(60, 5)).astype(float)
    model = nsa.RChunkNSA(n_grid=3, random_state=0).fit(X)
    assert (model.decision_function(X) == 0).all()
    new = rng.randint(0, 4, size=(300, 5)).astype(float)
    unseen = np.zeros(len(new), dtype=bool)
    for window in model.windows_:
        seen = {tuple(row) for row in X[:, window]}
        unseen |= [tuple(row) not in seen for row in new[:, window]]
    # Symbols merge values 0 and 1/3, which share the first interval.
    scale = model._symbols(model.scaler_.transform(new))
    assert scale.min() >= 1
    assert (unseen[model.is_nonself(new)]).all()


def test_multi_shape_detectors_exclude_self_balls(moons):
    model = nsa.MultiShapeNSA(random_state=0).fit(moons)
    assert sum(model.shape_counts_.values()) == model.n_detectors_
    assert min(model.shape_counts_.values()) > 0
    samples, pad = model.space_.samples, model.space_.self_radius
    directions = np.random.RandomState(0).normal(size=(40, 2))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    shell = (samples[:, None] + 0.99 * pad * directions).reshape(-1, 2)
    assert model._score(shell).max() <= 1e-9
    only = nsa.MultiShapeNSA(shapes=("box",), random_state=0).fit(moons)
    assert only.shape_counts_["box"] == only.n_detectors_
    with pytest.raises(ValueError, match="shapes"):
        nsa.MultiShapeNSA(shapes=("cone",)).fit(moons)


def test_fuzzy_rules_are_readable_and_tolerant(data):
    model = nsa.FuzzyNSA(tolerance=0.1, random_state=0).fit(data[0])
    truth = model._truth(model.space_.samples, model.rule_features_,
                         model.rule_sets_)
    assert truth.max() <= 0.1
    rules = model.rules(["speed", "load"])
    assert len(rules) == model.n_detectors_
    assert rules[0].startswith("IF speed in (")


def test_impossible_settings_raise(moons):
    with pytest.raises(ValueError, match="No detector survived"):
        nsa.VDetector(self_radius=5.0).fit(moons)
    for params in ({"n_detectors": 0}, {"n_detectors": 2.5},
                   {"self_radius": -1}, {"max_candidates": 0},
                   {"target_coverage": 1.5}, {"confidence": 1.0}):
        with pytest.raises(ValueError, match=next(iter(params))):
            nsa.VDetector(**params).fit(moons)


def test_failed_fit_leaves_model_unfitted(moons):
    model = nsa.VDetector(random_state=0).fit(moons)
    with pytest.raises(ValueError):
        model.set_params(self_radius=5.0).fit(moons)
    assert not hasattr(model, "detectors_")


def test_self_space_radius_handles_sparse_data():
    space = SelfSpace(np.array([[0.0, 0.0], [1.0, 1.0]]))
    points = space.sample(np.random.RandomState(1), 2000)
    assert np.mean(space.clearance(points) > 0) > 0.4
