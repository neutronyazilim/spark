//! Exact (up to floating-point rounding) softmax sufficient statistics for
//! disjoint hot/cold context partitions. This is a scalar f64 reference, not
//! an approximate attention policy or an integrated paging implementation.
#[derive(Debug, Clone)]
pub struct PartialAttention {
    max: f64,
    mass: f64,
    weighted: Vec<f64>,
    tokens: u64,
}
impl PartialAttention {
    pub fn new(value_dim: usize) -> Result<Self, String> {
        if value_dim == 0 {
            return Err("zero attention value dimension".into());
        }
        let mut weighted = Vec::new();
        weighted
            .try_reserve_exact(value_dim)
            .map_err(|e| format!("attention allocation failed: {e}"))?;
        weighted.resize(value_dim, 0.0);
        Ok(Self {
            max: f64::NEG_INFINITY,
            mass: 0.0,
            weighted,
            tokens: 0,
        })
    }
    pub fn tokens(&self) -> u64 {
        self.tokens
    }
    /// `score` already includes attention scaling, bias and causal masking.
    /// Masked tokens use -infinity and contribute no probability mass.
    pub fn push(&mut self, score: f64, value: &[f32]) -> Result<(), String> {
        if value.len() != self.weighted.len()
            || value.iter().any(|v| !v.is_finite())
            || score.is_nan()
            || score == f64::INFINITY
        {
            return Err("invalid attention sample".into());
        }
        let tokens = self
            .tokens
            .checked_add(1)
            .ok_or("attention token count overflow")?;
        if score == f64::NEG_INFINITY {
            self.tokens = tokens;
            return Ok(());
        }
        let max = self.max.max(score);
        let old = if self.mass == 0.0 {
            0.0
        } else {
            (self.max - max).exp()
        };
        let new = (score - max).exp();
        for (acc, &v) in self.weighted.iter_mut().zip(value) {
            *acc = *acc * old + new * v as f64;
        }
        self.mass = self.mass * old + new;
        self.max = max;
        self.tokens = tokens;
        Ok(())
    }
    /// Partitions must be disjoint and together cover the intended context.
    pub fn merge(&mut self, other: &Self) -> Result<(), String> {
        if self.weighted.len() != other.weighted.len() {
            return Err("attention partition shape mismatch".into());
        }
        let tokens = self
            .tokens
            .checked_add(other.tokens)
            .ok_or("attention token count overflow")?;
        if other.mass == 0.0 {
            self.tokens = tokens;
            return Ok(());
        }
        let max = self.max.max(other.max);
        let a = if self.mass == 0.0 {
            0.0
        } else {
            (self.max - max).exp()
        };
        let b = (other.max - max).exp();
        for (left, &right) in self.weighted.iter_mut().zip(&other.weighted) {
            *left = *left * a + right * b;
        }
        self.mass = self.mass * a + other.mass * b;
        self.max = max;
        self.tokens = tokens;
        Ok(())
    }
    pub fn finish(&self) -> Result<Vec<f64>, String> {
        if self.mass == 0.0 {
            return Err("attention has no unmasked tokens".into());
        }
        Ok(self.weighted.iter().map(|v| v / self.mass).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_262k_context_survives_partition_and_merge() {
        let mut full = PartialAttention::new(2).unwrap();
        let mut hot = PartialAttention::new(2).unwrap();
        let mut cold = PartialAttention::new(2).unwrap();
        // Distant first token remains strongly attended; last 1024 are hot.
        for i in 0..262144 {
            let score = if i == 0 {
                1014.0
            } else {
                1000.0 + (i % 7) as f64 / 9.0
            };
            let value = if i == 0 { [1.0, -1.0] } else { [0.0, 0.0] };
            full.push(score, &value).unwrap();
            if i >= 262144 - 1024 {
                hot.push(score, &value).unwrap();
            } else {
                cold.push(score, &value).unwrap();
            }
        }
        hot.merge(&cold).unwrap();
        assert_eq!(hot.tokens(), 262144);
        let actual = hot.finish().unwrap();
        let expected = full.finish().unwrap();
        assert!(actual[0] > 0.75);
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-11);
        }
    }
    #[test]
    fn empty_masked_and_extreme_partitions() {
        let mut a = PartialAttention::new(1).unwrap();
        let mut b = a.clone();
        a.push(f64::NEG_INFINITY, &[4.0]).unwrap();
        assert!(a.finish().is_err());
        b.push(-10000.0, &[3.0]).unwrap();
        a.merge(&b).unwrap();
        assert_eq!(a.finish().unwrap(), [3.0]);
        a.push(10000.0, &[7.0]).unwrap();
        assert_eq!(a.finish().unwrap(), [7.0]);
        assert!(a.push(f64::NAN, &[2.0]).is_err());
        assert!(a.merge(&PartialAttention::new(2).unwrap()).is_err());
    }
}
