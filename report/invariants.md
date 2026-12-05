# Pipeline invariants and counterexamples

The statements below cover the pipeline's local input, checkpoint, data, metric and report contracts. The proofs assume finite numeric inputs, unique review IDs and the declared binary labels. The property suite executes the code over generated inputs. `tests/test_formal_properties.py` uses propositional satisfiability and exact symbolic algebra to check four of the proof obligations independently.

## Pipeline and labels

| Invariant | Argument and evidence |
|---|---|
| A cache hit requires the current source, input, checkpoint and every managed artifact to match a complete run. | The hit predicate is manifest equality plus file presence. Under the collision-resistance assumption, changing a file's bytes changes its SHA-256. A writer removes the committed manifest before touching artifacts and publishes the replacement atomically after a successful build, product presence checks and source revalidation. An optimistic hit reads the same manifest before and after inspecting files. `test_cache_properties.py` exercises missing products, same-size edits at the same timestamp, a failed rebuild and competing runs. The contract assumes stable inputs while stages read them. |
| Successfully checkpointed reviews can be reused independently, in any input order. | The response IDs must form a bijection with the requested IDs. Each completed review is stored by ID and a hash of its canonical prompt fields and rubric. The output iterates the original request order. Publishing the label CSV requires all requested IDs to be present. A torn last JSONL record can be discarded while retaining the complete prefix. `test_label_properties.py` varies batch size, response order, failed records and edited review text. |
| New labels have integer class 0 or 1 and stored confidence in [0, 1]. | The parser checks the class and finite interval before rounding. The threshold operates on stored confidence. A raw value of `0.74999` rounds to `0.75` and passes the default cut. In the original parser, `1.00001` was rounded into the valid interval before validation, and `int(0.2)` silently became label 0. Both inputs now fail a batch. |
| Legacy cache records carry weaker provenance. | A v1 line contains an ID, label, confidence and reason. The same bytes can describe a previously labeled review or a different review now using the same ID. The first upgrade binds legacy entries to the current review inputs and preserves paid labels. A review edited before the upgrade is a counterexample to proving freshness from v1. A new endpoint or model alone also leaves the prompt fingerprint valid by design. |

## Data and features

| Invariant | Argument and evidence |
|---|---|
| Each modeled review comes from the intersection of raw and API IDs, once. | An inner join of two unique keys has at most one row per key. The optional one-to-one evidence join retains that set. For confidence cut $c$, a row is retained exactly when its stored confidence $q$ satisfies $q\ge c$. Hence for $a\le b$, $S_b\subseteq S_a$. The ablation test recomputes cohort sizes from the complete join. An API-only high-confidence ID is a counterexample to interpreting the historical `dropped_low_conf` field exclusively as low-confidence rows. That field counts API rows absent from the retained intersection. |
| Features stay aligned to input rows and have one column per declared name. | Per-review statistics are functions of the input row. Similarities use positional group membership. Attaching the feature frame removes overlapping columns before placing the 22 columns in canonical order. Duplicate pandas index values are permitted and do not change positional membership. `test_data_properties.py` and the positional split property exercise reordered data and overlapping metadata. |
| Same-shop maximum and mean have different self conventions. | For a shop of size $m$, the historical maximum is the largest non-self cosine, with sentinel −1 when $m=1$. The historical mean is $(\sum_{j\ne i}\cos(x_i,x_j)-1)/m$. Two identical comments in one shop have maximum 1 and mean 0. A true peer-only mean would be 1. Blockwise dot products retain global IDF. Mean reduction uses the original row positions and zero placeholders, since a change of $4.17\times10^{-17}$ in sums altered the ranking of the 1,000-row confidence ablation. |
| Global text features make evaluation transductive. | Take two comments in one shop with identical eligible text. Their maximum is 1. Replace only the held-out comment with text having disjoint n-grams. The training comment's maximum becomes 0. The train/test split is disjoint, while the feature stage can observe held-out text and corpus statistics. The displayed evaluation measures this batch setting. |
| The calibration review list is separately stratified. | The original 100 calibration IDs and the 100 model-test IDs share 10 IDs. For example, `R0007` is in the calibration template and model-training partition, while `R0027` is in the model-test partition and absent from the template. Use the model-test IDs for a strictly held-out human evaluation. |

## Models, ranking and metrics

| Invariant | Argument and evidence |
|---|---|
| A split keeps feature rows, labels and IDs aligned. | `split_at` uses positional indexing for all fields on the same index arrays. Five-fold stratified splitting partitions test positions. Each fold writes its scores back into those original positions. Model-test and out-of-fold artifacts are checked against their ground columns and original row order. |
| One fitted model's anomaly scores use a common scale for train and test. | For fixed training extrema $a,b$, $s\mapsto(s-a)/(b-a+10^{-12})$ has positive slope. This preserves ranks and threshold comparisons in exact arithmetic. With training scores $[1,3]$ and test scores $[-1,5]$, normalized test values fall outside [0, 1]. In IEEE double precision, with training extrema $\pm10^{16}$, scores 0 and 1 collapse to the same value. Applying different fold scales can reverse a pooled ranking. For example, $0.4$ with extrema $[0,0.5]$ maps to about $0.8$, and $0.5$ with extrema $[0,1]$ maps to about $0.5$. The tests exercise both counterexamples. |
| The six stored thresholds come from training scores. | For $s\ge t$, every nonempty training prediction set is represented by the minimum training score it includes. Predicting none has F1 zero. The property test computes every achievable F1 from exact count fractions and compares the selected cut. Varying held-out scores and labels leaves the cut fixed. Mathematically tied F1 values can admit multiple valid cuts. |
| Confusion cells conserve reviews. | For Boolean truth $y$ and prediction $p$, the four cells are the conjunctions of $y$ or $\neg y$ with $p$ or $\neg p$. Pair intersections are unsatisfiable and the disjunction is a tautology. Therefore the sum of counts is the number of rows. Formula $F_1=2TP/(2TP+FP+FN)$ follows by substituting precision and recall and using the zero-denominator convention. The persisted plots use the same thresholds and score columns as the table. |
| Fusion and rebate override have local score bounds. | $0.7p+0.3r$ lies between $p$ and $r$ by nonnegative weights summing to 1. $\max(p,b)\ge p$ with equality when $b=0$ for probabilities $p$ and Boolean rebate flag $b$. At a fixed cut this can only add predicted positives. Refit the cut on training scores $[0.1,0.2,0.3]$ with labels $[0,1,1]$ and override the second score to 1. The cut increases from $0.2$ to $0.3$, so an unflagged held-out positive at $0.25$ is now missed. |
| For a fixed ranking and positive count, increasing review budget cannot decrease recall. | The prefix hit count is a sum of nonnegative labels. Its first difference is the next label. Dividing by a fixed positive total preserves the order, and the full prefix has recall 1. With two tied scores and opposite labels, choosing only one can yield either zero or full recall depending on tie order. The current ranking uses NumPy's sort on the input order. |

## Figures and hand calculations

| Invariant | Argument and evidence |
|---|---|
| The decision plot modifies two columns of one model-shaped feature vector. | Each grid row starts at the vector of training means and then replaces only `char_len` and `same_shop_max_sim`. A plot property varies input sizes and checks every coordinate against the axis mesh. |
| SHAP sums explain the raw margin. | The Shapley contributions are weighted averages of marginal increments over feature permutations. For every permutation those increments telescope to the model output minus its baseline. LightGBM exposes this sum with the bias in the final column. The property compares that sum against native raw scores. Applying the sigmoid to the sum gives the probability. Applying it to each term separately generally changes the result. |
| A regularized leaf update has a unique minimum. | The quadratic $Q(w)=Gw+(H+\lambda)w^2/2$ has $Q(w)-Q(-G/(H+\lambda))=(H+\lambda)(w+G/(H+\lambda))^2/2$. Positive curvature proves the result for every leaf. The binary learner stores the initial offset in the first tree of the teaching example and subsequent trees store increments. Summing the score of each reached leaf recovers the native raw margin. |
| Each hand-built isolation tree visits one leaf per point. | At every threshold, $x_j\le t$ and $x_j>t$ partition the points reaching the node. Induction on tree depth gives one leaf per root point. The old $T_3$ left split used $x_2\le2.5$, which sends C=(3,1) into the same branch as A and B. The corrected $x_1\le2.5$ produces the printed leaves. For $c(\psi)>0$, the score $2^{-h/c(\psi)}$ decreases strictly as path length $h$ grows. |
| Some report artifacts have narrower contracts than their file names suggest. | The full run manages ten charts and the outputs listed in `scripts/run_all.py`. Supplemental `hard_subset.json`, `threshold_curves.json`, `ablation_simple.json` and `shap_importance.json` are archived analyses. The historical hand trace uses `NaN` for unavailable tree-node fields, which Python accepts but a strict JSON reader rejects. |

## Trace of recoverable regressions

| Historical fix | Regression proof or test |
|---|---|
| Partial data with missing review metadata and repeated feature columns | One-to-one data joins, positional feature properties, CSV schema and template row checks |
| Training and test anomaly scores scaled independently | Training-reference normalization and shared-threshold properties |
| Confidence ablation accidentally started at the already filtered data | Cohort sizes recalculated from the complete raw/API intersection |
| Figure column `rule` passed under its Chinese display name | Cross-check model names, saved prediction columns and figure metadata |
| Decision surface passed only two columns to a 22-feature model | Grid coordinate and constant-column properties |
| Confusion plot used 0.5 or renormalized test scores, and CSV dropped threshold and counts | Reconstruct every confusion cell from stored scores and training-derived cuts |
| SHAP contribution labels and units | Native additivity tests and localized legends |
| Scalar Hessian, isolation tree nesting and first-tree score offset in the teaching trace | Per-row derivative and tree routing/score properties with a native LightGBM oracle |
| Wrong report budget/threshold counts or missing embeds | Ranked prefix, threshold and artifact checks |

The workspace has no Git history. The trace covers behavior regressions recoverable from the original session and shipped artifacts. The session also includes failed exploratory commands and corrected draft wording, which carry no additional program contract.

## Rebuild and replay timings

Both runs used the shipped corpus and its 1,000 completed labels. The prior pipeline took 62.85 s with those labels cached. `python scripts/run_all.py --force` rebuilt all managed results in 21.698 s without calling the provider. Nine subsequent launches of `python scripts/run_all.py` took 0.346–0.443 s, with a median of 0.374 s. Each launch used a new interpreter and read and hashed the managed files. The measurement does not cover provider latency or changes to model quality on an independently collected evaluation set.

Production Python under `src/` and `scripts/` went from 1,709 to 1,634 physical lines. Excluding blank and comment-only lines, it went from 1,456 to 1,368 lines. Consolidation removed repeated fitting, feature and plotting work. The new cache and checkpoint guarantees offset some of the deletion.

Eight CSVs, two score archives, and ten JSON artifacts matched their pre-change counterparts at a tolerance of $10^{-12}$, excluding wall-clock timing fields. All ten regenerated report figures decoded as PNG.

The regression suite passed all 52 checks with `python -m pytest -p no:cacheprovider --hypothesis-profile=ci tests`. This run includes generated cases, artifact contract checks, and the four symbolic proofs.
