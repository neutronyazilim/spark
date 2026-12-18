//! Streaming model-quality numerics. Inputs must be logits from matched token
//! positions and the same vocabulary; this module never synthesizes a baseline.
use serde::Serialize;

#[derive(Default)]
pub struct LogitComparison {
    count: u64,
    agreements: u64,
    kl: f64,
    reference_nll: f64,
    candidate_nll: f64,
}
#[derive(Debug, Serialize)]
pub struct QualityReport {
    pub positions: u64,
    pub mean_kl_reference_to_candidate: f64,
    pub top_token_agreement: f64,
    pub reference_mean_nll: f64,
    pub candidate_mean_nll: f64,
    /// None indicates overflow; the mean NLL remains available.
    pub reference_perplexity: Option<f64>,
    pub candidate_perplexity: Option<f64>,
}
fn normalizer(logits: &[f32]) -> Result<(f64, f64), String> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("logits must be finite and nonempty".into());
    }
    let max = logits
        .iter()
        .map(|&v| v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok((
        max,
        logits
            .iter()
            .map(|&v| (v as f64 - max).exp())
            .sum::<f64>()
            .ln(),
    ))
}
fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold(0, |best, (i, v)| if *v > logits[best] { i } else { best })
}
impl LogitComparison {
    pub fn push(
        &mut self,
        reference: &[f32],
        candidate: &[f32],
        target: usize,
    ) -> Result<(), String> {
        if reference.len() != candidate.len() || target >= reference.len() {
            return Err("logit vocabulary or target mismatch".into());
        }
        let (amax, a) = normalizer(reference)?;
        let (bmax, b) = normalizer(candidate)?;
        let kl = reference
            .iter()
            .zip(candidate)
            .map(|(&p, &q)| {
                let logp = (p as f64 - amax) - a;
                let logq = (q as f64 - bmax) - b;
                logp.exp() * (logp - logq)
            })
            .sum::<f64>();
        let count = self
            .count
            .checked_add(1)
            .ok_or("quality position count overflow")?;
        self.kl += kl.max(0.0);
        self.reference_nll += (amax - reference[target] as f64) + a;
        self.candidate_nll += (bmax - candidate[target] as f64) + b;
        self.agreements += u64::from(argmax(reference) == argmax(candidate));
        self.count = count;
        Ok(())
    }
    pub fn report(&self) -> Result<QualityReport, String> {
        if self.count == 0 {
            return Err("quality comparison has no measured positions".into());
        }
        let n = self.count as f64;
        let a = self.reference_nll / n;
        let b = self.candidate_nll / n;
        let finite = |x: f64| x.is_finite().then_some(x);
        Ok(QualityReport {
            positions: self.count,
            mean_kl_reference_to_candidate: self.kl / n,
            top_token_agreement: self.agreements as f64 / n,
            reference_mean_nll: a,
            candidate_mean_nll: b,
            reference_perplexity: finite(a.exp()),
            candidate_perplexity: finite(b.exp()),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shifted_logits_and_known_uniform_distribution() {
        let mut q = LogitComparison::default();
        q.push(&[10000.0, 10000.0], &[-10000.0, -10000.0], 1)
            .unwrap();
        let r = q.report().unwrap();
        assert!(r.mean_kl_reference_to_candidate < 1e-12);
        assert!((r.reference_perplexity.unwrap() - 2.0).abs() < 1e-10);
        assert_eq!(r.top_token_agreement, 1.0);
    }
    #[test]
    fn directional_kl_and_invalid_inputs() {
        let mut q = LogitComparison::default();
        assert!(q.report().is_err());
        assert!(q.push(&[f32::NAN], &[0.0], 0).is_err());
        assert!(q.push(&[0.0], &[0.0], 1).is_err());
        q.push(&[0.0, 0.0], &[0.0, 3f32.ln()], 0).unwrap();
        let r = q.report().unwrap();
        let expected = 0.5 * (4f64 / 3.0).ln();
        assert!((r.mean_kl_reference_to_candidate - expected).abs() < 1e-7);
        assert_eq!(r.top_token_agreement, 0.0);
    }
}
