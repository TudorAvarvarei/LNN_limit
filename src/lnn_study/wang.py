"""Wang et al. (CoRL 2023), equations 4–7, on held-out tree predicates.

Appendix C's lower-bound approximation is intentional: it is different from
estimating conditional mutual information from a three-way contingency table.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics.cluster import entropy as sklearn_entropy
from sklearn.metrics import mutual_info_score

SOURCE = "https://proceedings.mlr.press/v229/wang23c/wang23c.pdf"
EPS = 1e-12


def information_tables(z, predicates, bins):
    """Use sklearn's empirical discrete MI and entropy (natural logs)."""
    n, width = z.shape
    count = predicates.shape[1]
    if not count:
        return np.empty((width, 0)), np.empty((0, 0)), np.empty(0)
    numeric = predicates.astype(np.int64)
    positive = numeric.sum(axis=0)
    entropies = np.array([sklearn_entropy(column) for column in predicates.T])
    matrix = np.empty((width, count))
    for i in range(width):
        joint = np.zeros((bins, 2, count), dtype=np.int64)
        for b in range(bins):
            mask = z[:, i] == b
            joint[b, 1] = numeric[mask].sum(axis=0)
            joint[b, 0] = mask.sum()-joint[b, 1]
        matrix[i] = [mutual_info_score(None, None, contingency=joint[:, :, j]) for j in range(count)]
    both = numeric.T @ numeric
    pair = np.empty((count, count))
    for i in range(count):
        pair[i, i] = entropies[i]
        for j in range(i):
            together = both[i, j]
            table = np.array([[n-positive[i]-positive[j]+together, positive[j]-together],
                              [positive[i]-together, together]])
            pair[i, j] = pair[j, i] = mutual_info_score(None, None, contingency=table)
    return matrix, pair, entropies


def calibrated_scores(matrix, pair, entropies):
    """Return Eq. 5/6 scores using the Eq. 7 lower-bound correction.

    Inputs already exclude entropy-zero factors. Zero-information neurons have
    modularity zero, rather than getting a perfect score from a 0/0 ratio.
    """
    width, count = matrix.shape
    proxies = matrix.argmax(axis=1) if count else np.full(width, -1, dtype=int)
    champions = matrix.argmax(axis=0) if width else np.full(count, -1, dtype=int)
    corrected = np.maximum(0., matrix-pair[:, proxies].T) if count else matrix.copy()
    gaps = np.empty(0)
    if width >= 2 and count:
        competitors = corrected.copy()
        competitors[champions, np.arange(count)] = -np.inf
        gaps = (matrix[champions, np.arange(count)]-competitors.max(axis=0))/entropies
    modularity = np.zeros(width)
    if count >= 2:
        for i, proxy in enumerate(proxies):
            maximum = matrix[i, proxy]
            if maximum > EPS:
                other = np.arange(count) != proxy
                modularity[i] = 1-np.sum(corrected[i, other]**2)/((count-1)*maximum**2)
    return {"MIG": float(gaps.mean()) if gaps.size else None,
            "modularity": float(modularity.mean()) if count >= 2 else None,
            "proxies": proxies, "champions": champions, "corrected_mi": corrected,
            "factor_gaps": gaps, "neuron_modularity": modularity}


def leaf_paths(tree):
    """Canonical (feature, lower-exclusive, upper-inclusive) bounds per leaf."""
    paths = []

    def visit(node, bounds):
        feature = tree.tree_.feature[node]
        if feature < 0:
            key = tuple((f, lo, hi) for f, (lo, hi) in sorted(bounds.items()))
            paths.append((node, key))
            return
        threshold = float(tree.tree_.threshold[node])
        lower, upper = bounds.get(feature, (-np.inf, np.inf))
        left, right = dict(bounds), dict(bounds)
        left[feature] = (lower, min(upper, threshold))
        right[feature] = (max(lower, threshold), upper)
        visit(tree.tree_.children_left[node], left)
        visit(tree.tree_.children_right[node], right)

    visit(0, {})
    return paths


def factor_dictionary(trees, train_states, test_states):
    """Deduplicate identical logical regions, never test-set coincidences.

    sklearn traverses float32 inputs; applying predicates to float32 states
    matches tree.apply exactly, including values very close to a threshold.
    """
    definitions, lookup, train_columns, test_columns = [], {}, [], []
    train_states = np.asarray(train_states, dtype=np.float32)
    test_states = np.asarray(test_states, dtype=np.float32)
    for i, tree in enumerate(trees):
        if tree is None:
            continue
        for leaf, key in leaf_paths(tree):
            if not key:  # all-true root leaves contain no factor information
                continue
            source = {"neuron": i, "leaf": leaf}
            if key in lookup:
                definitions[lookup[key]]["sources"].append(source)
                continue
            def membership(states):
                result = np.ones(len(states), dtype=bool)
                for feature, lower, upper in key:
                    # Explicit float64 comparison preserves sklearn's double thresholds.
                    values = states[:, feature].astype(float)
                    result &= (values > lower) & (values <= upper)
                return result
            fitting = membership(train_states)
            if not fitting.any() or fitting.all():
                continue
            lookup[key] = len(definitions)
            definitions.append({"factor": len(definitions), "sources": [source], "bounds": [
                {"feature": int(f), "lower_exclusive": float(lo) if np.isfinite(lo) else None,
                 "upper_inclusive": float(hi) if np.isfinite(hi) else None} for f, lo, hi in key]})
            train_columns.append(fitting)
            test_columns.append(membership(test_states))
    def columns(values, n):
        return np.column_stack(values) if values else np.empty((n, 0), dtype=bool)
    return definitions, columns(train_columns, len(train_states)), columns(test_columns, len(test_states))


def score_wang(trees, train_states, test_states, train_z, test_z, bins, directory):
    """Score all core response coordinates; fit bins/trees on train only."""
    definitions, train_p, test_p = factor_dictionary(trees, train_states, test_states)
    edges = [np.linspace(column.min(), column.max(), bins+1)[1:-1]
             if column.max() > column.min() else np.empty(0) for column in train_z.T]
    z = np.column_stack([np.digitize(column, edge) for column, edge in zip(test_z.T, edges)])
    train_discrete = np.column_stack([np.digitize(column, edge) for column, edge in zip(train_z.T, edges)])
    matrix, pair, entropies = information_tables(z, test_p, bins)
    valid = entropies > EPS
    indices = np.flatnonzero(valid)
    scores = calibrated_scores(matrix[:, valid], pair[np.ix_(valid, valid)], entropies[valid])
    variances, visited_paths = [], []
    for i, tree in enumerate(trees):
        if tree is None:
            variances.append(None)
            visited_paths.append(0)
            continue
        leaves = tree.apply(test_states)
        values = [np.var(z[leaves == leaf, i]/bins) for leaf in np.unique(leaves)]
        variances.append(float(np.mean(values)))
        visited_paths.append(len(values))
    defined = [v for v in variances if v is not None]
    # Arrays retain the raw tables as well as exactly which factors were scored.
    np.savez_compressed(directory/"wang_tables.npz", neuron_factor_mi=matrix,
                        factor_pair_mi=pair, factor_entropies=entropies, valid_factors=valid,
                        calibrated_mi=scores["corrected_mi"], factor_gaps=scores["factor_gaps"],
                        neuron_modularity=scores["neuron_modularity"],
                        train_predicates=train_p, test_predicates=test_p,
                        train_response_bins=train_discrete, test_response_bins=z)
    return {"wang_MIG": scores["MIG"], "wang_modularity": scores["modularity"],
            "wang_response_variance": float(np.mean(defined)) if defined else None,
            "wang": {"source": SOURCE, "equations": [4, 5, 6, 7],
                     "mi_estimator": "sklearn.metrics.mutual_info_score", "entropy_estimator": "sklearn.metrics.cluster.entropy",
                     "calibration": "appendix_C_lower_bound_max(0,MI_neuron_factor-MI_factor_proxy)",
                     "factor_vocabulary": "per_controller_union_of_nontrivial_tree_leaf_predicates",
                     "factor_count": len(definitions), "valid_factor_count": int(valid.sum()),
                     "valid_factor_indices": indices.tolist(), "factors": definitions,
                     "proxy_factor_per_neuron": [int(indices[i]) if i >= 0 else None for i in scores["proxies"]],
                     "champion_neuron_per_valid_factor": scores["champions"].tolist(),
                     "response_bins": bins, "response_edges": [edge.tolist() for edge in edges],
                     "binning": "uniform_train_range_clipped_at_edge_bins", "scoring_split": "test",
                     "neuron_selection": "all_core_response_coordinates",
                     "neuron_response_variance": variances, "visited_paths_per_neuron": visited_paths,
                     "variance_averaging": "equal_visited_paths_then_equal_active_neurons; population_variance",
                     "undefined_convention": "omit_entropy_zero_factors; zero_information_modularity=0; insufficient_factors_or_neurons=null",
                     "tables": "wang_tables.npz"}}
