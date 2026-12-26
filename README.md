# Ternary Ensemble — Combine Weak Ternary Agents into Strong Predictors

**Ternary Ensemble** provides ensemble methods for agents whose outputs are ternary labels {0, 1, 2} (mapped to {-1, 0, +1}). It implements majority voting, AdaBoost-style reweighting of the voters, and stacking (meta-learning) — the three foundational ensemble strategies adapted for three-class prediction.

## Why It Matters

An ensemble lets several small three-way classifiers answer together. When their errors are independent and each is right more often than chance, voting helps; nothing here checks that, so compare `ensemble_accuracy` with the individual accuracies on your own data.

The agents are fixed linear thresholds. Nothing trains them: boosting and stacking only learn how to weigh their answers.

## How It Works

### Voting

The `VotingCombiner` supports three strategies ([`VotingStrategy`](src/voting.rs)):
- **Majority**: Each agent casts one equal vote; the label with the most votes wins.
- **Weighted**: Each agent's vote is multiplied by a per-agent weight. If the supplied `agent_weights` vector is shorter than the agent list, the missing entries silently fall back to each agent's `accuracy` field.
- **Ranked**: Each agent assigns Borda-count ranks (0 = best) to all three classes: its prediction first, then by how close its score is to each class; the class with the lowest total rank wins.

Tie-breaking is deterministic and uniform across all three strategies: **the lowest class index wins**. So a 1-1-1 tie resolves to 0, a tie between 1 and 2 resolves to 1, etc.

### Boosting

The `BoostingCombiner` borrows AdaBoost's update rule to weigh a fixed set of agents. It is not the full algorithm: no new learners are trained, and the agent weights can go negative.

1. Initialize sample weights uniformly: `w_i = 1/K`
2. For each round `t = 1..T`:
    1. Compute each agent's weighted error: `ε_a = Σ_i w_i · [agent_a wrong on sample_i]`
    2. Update each agent's weight: `α_a = ½ · ln((1 - ε_a) / ε_a) · learning_rate`, then `agent_weights[a] += α_a` and renormalize so the weights sum to 1.
    3. Compute the ensemble's weighted-vote prediction for every sample.
    4. Update sample weights: multiply by `(1 + learning_rate)` if the ensemble was wrong, or `(1 - learning_rate / 2)` if it was right, then renormalize.

Final prediction: weighted majority vote of all agents using the learned `agent_weights`. Training is `O(T · N · K)` for `T` rounds, `N` agents, `K` samples.

### Stacking

The `StackingCombiner` trains a per-class meta-learner on the outputs of the base agents. For each sample, the meta-features are the base agents' predictions (one-hot encoded); the meta-learner learns a `[n_agents × 3 × 3]` weight table plus a 3-element bias that maps those one-hots to per-class logits, trained by gradient descent on a hinge-like loss. The predicted class is the argmax of the resulting logits.

If `predict` is called before `fit`, the combiner silently falls back to simple majority voting — the `fitted` field is the explicit indicator of whether the meta-learner has been trained.

### Evaluation

The `EnsembleEvaluator` provides accuracy, per-class precision and recall, and a confusion matrix — all computed in O(K) per evaluation pass.

## Quick Start

```rust
use ternary_ensemble::{
    CombineStrategy, Ensemble, TernarySample, VotingCombiner, VotingStrategy, WeakAgent,
};

// Two features per sample, ternary labels in {0, 1, 2}.
let samples = vec![
    TernarySample::new(vec![0.1, 0.2], 0),
    TernarySample::new(vec![0.9, 0.8], 1),
    TernarySample::new(vec![1.5, 1.6], 2),
];

// Build a few weak agents. WeakAgent::with_accuracy constructs an agent with
// pseudo-random weights and an accuracy you state (must be < 0.60).
let agents: Vec<WeakAgent> = (0..5)
    .map(|i| WeakAgent::with_accuracy(i, 2, 0.40, i as u64 * 17 + 3))
    .collect();

// Combine them with majority voting.
let strategy = CombineStrategy::Voting(VotingCombiner::new(VotingStrategy::Majority));
let ensemble = Ensemble::new(agents, strategy);

// Predict on a single sample (predict takes a &TernarySample, not a &[f64]).
let probe = TernarySample::new(vec![0.1, 0.2], 0);
let prediction = ensemble.predict(&probe);
assert!(prediction <= 2);

// Evaluate accuracy / per-class precision / confusion matrix on a test set.
let result = ensemble.evaluator().evaluate(&samples);
println!("ensemble accuracy: {:.3}", result.ensemble_accuracy);
```

```bash
cargo add ternary-ensemble
```

## API

| Type / Function | Description |
|---|---|
| `WeakAgent` | Individual ternary classifier with `predict`, `predict_batch`, `predict_with_confidence` |
| `TernarySample` | Feature vector + ternary label in `{0, 1, 2}` |
| `Ensemble` | Holds `Vec<WeakAgent>` + a `CombineStrategy`; entry point for `predict` / `try_predict` / `predict_batch` / `evaluator` |
| `CombineStrategy` | Enum: `Voting(VotingCombiner)`, `Boosting(BoostingCombiner)`, `Stacking(StackingCombiner)` |
| `VotingCombiner` / `VotingStrategy` | Majority / Weighted / Ranked (Borda) voting |
| `BoostingCombiner` | AdaBoost-style voter weights — call `fit` before `predict` |
| `StackingCombiner` | Meta-learner over base agents — call `fit` before `predict` |
| `EnsembleEvaluator` / `EvaluationResult` | Accuracy, per-class precision/recall, confusion matrix |

## Architecture Notes

Ensembles are the reliability mechanism in **SuperInstance**: fleet decisions are made by ensembles of ternary agents, not single agents. We think about diversity in γ + η = C terms: too much agreement makes the ensemble redundant, too much disagreement makes it noisy. This crate does not measure either. See [Architecture](https://github.com/SuperInstance/SuperInstance/blob/main/ARCHITECTURE.md).

## References

- Schapire, Robert. "The Strength of Weak Learnability," *Machine Learning*, 5(2), 1990 — boosting theory.
- Breiman, Leo. "Random Forests," *Machine Learning*, 45(1), 2001 — ensemble methods.
- Wolpert, David. "Stacked Generalization," *Neural Networks*, 5(2), 1992 — stacking.

## Install

```toml
[dependencies]
ternary-ensemble = "0.2"
```

The current release number is listed on crates.io (see crates.io).

## Version history

- **0.2.0** (see crates.io): Ranked voting and stacking now depend on the input, and seeded agents use the whole weight range.
- **0.1.0** (see crates.io): first release.

## License

MIT
