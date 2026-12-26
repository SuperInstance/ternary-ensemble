# Changelog

## 0.2.0

Ranked voting and stacking now depend on the input, and seeded agents use the whole weight range.

- Ranked voting always returned class 0.
- `with_accuracy` made weights in [-1, 0) and a bias of -0.5 for every seed. The same seed now gives a different agent.
- Stacking trained on the label histogram instead of each sample. `meta_weights` is now `n_agents x 3 x 3`, and a run that diverges stays unfitted.
- New `Ensemble::try_predict` returns `None` for NaN, infinite or wrong-length input.
