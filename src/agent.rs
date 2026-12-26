//! Weak agent with known accuracy < 60%.

use crate::{TernaryLabel, TernarySample};

/// A simple weak agent that predicts ternary labels.
///
/// Each agent has a known accuracy (below 60%) and a deterministic
/// prediction function based on a linear threshold of input features.
#[derive(Debug, Clone)]
pub struct WeakAgent {
    /// Unique identifier for this agent.
    pub id: usize,
    /// Weight coefficients for each feature dimension.
    pub weights: Vec<f64>,
    /// Bias term.
    bias: f64,
    /// Known accuracy of this agent (0.0 to 1.0, always < 0.60).
    pub accuracy: f64,
    /// Optional noise seed reserved for deterministic-but-noisy predictions.
    ///
    /// Currently unread; retained on the struct so future perturbation strategies
    /// can be added without changing the public constructor signature.
    #[allow(dead_code)]
    noise_seed: u64,
}

impl WeakAgent {
    /// Create a new weak agent with the given weights, bias, and accuracy.
    ///
    /// # Panics
    /// Panics if accuracy >= 0.60 or accuracy < 0.0.
    pub fn new(id: usize, weights: Vec<f64>, bias: f64, accuracy: f64, noise_seed: u64) -> Self {
        assert!(
            (0.0..0.60).contains(&accuracy),
            "Weak agent accuracy must be in [0.0, 0.60), got {}",
            accuracy
        );
        Self {
            id,
            weights,
            bias,
            accuracy,
            noise_seed,
        }
    }

    /// Create a weak agent with seeded pseudo-random weights in `[-1, 1)`.
    ///
    /// `accuracy` is a number you supply. It does not change what the agent
    /// predicts; it is only used as a voting weight and in confidence.
    pub fn with_accuracy(id: usize, feature_dim: usize, accuracy: f64, seed: u64) -> Self {
        // SplitMix64, mapped to [-1, 1).
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        let weights: Vec<f64> = (0..feature_dim).map(|_| next()).collect();
        let bias = next() * 0.5;
        Self::new(id, weights, bias, accuracy, seed)
    }

    /// Predict the label for a single sample.
    pub fn predict(&self, sample: &TernarySample) -> TernaryLabel {
        let score = self.compute_score(&sample.features);
        // Simple threshold-based ternary classification
        if score < -0.3 {
            0
        } else if score < 0.3 {
            1
        } else {
            2
        }
    }

    /// All three classes, best first: the predicted class, then the others by
    /// the distance from the score to their region.
    pub(crate) fn ranking(&self, sample: &TernarySample) -> [TernaryLabel; 3] {
        let score = self.compute_score(&sample.features);
        let first = self.predict(sample);
        let distance = |label: TernaryLabel| match label {
            0 => score + 0.3,
            1 => (-0.3 - score).max(score - 0.3),
            _ => 0.3 - score,
        };
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| {
            (a != first)
                .cmp(&(b != first))
                .then(distance(a).total_cmp(&distance(b)))
        });
        order
    }

    /// Whether this agent can score `sample`: one finite feature per weight and
    /// a finite result.
    pub(crate) fn can_score(&self, sample: &TernarySample) -> bool {
        sample.features.len() == self.weights.len()
            && sample.features.iter().all(|f| f.is_finite())
            && self.compute_score(&sample.features).is_finite()
    }

    /// Predict labels for multiple samples.
    pub fn predict_batch(&self, samples: &[TernarySample]) -> Vec<TernaryLabel> {
        samples.iter().map(|s| self.predict(s)).collect()
    }

    /// Get the raw score for a feature vector.
    fn compute_score(&self, features: &[f64]) -> f64 {
        self.weights
            .iter()
            .zip(features.iter())
            .map(|(w, f)| w * f)
            .sum::<f64>()
            + self.bias
    }

    /// Get a confidence-weighted prediction (label, confidence).
    pub fn predict_with_confidence(&self, sample: &TernarySample) -> (TernaryLabel, f64) {
        let score = self.compute_score(&sample.features);
        let label = if score < -0.3 {
            0
        } else if score < 0.3 {
            1
        } else {
            2
        };
        // Confidence based on distance from threshold
        let confidence = (score.abs() * self.accuracy).min(1.0);
        (label, confidence)
    }
}
