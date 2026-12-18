//! Exact discrete rate/distortion allocation for measured candidate errors.
//! No candidate is generated or assumed to retain quality by this planner.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Complete stored cost, including this tensor's metadata and alignment.
    pub bytes: u64,
    pub distortion: f64,
    pub lossless: bool,
}
#[derive(Debug)]
pub struct TensorChoices {
    pub sensitivity: f64,
    pub protect_lossless: bool,
    pub candidates: Vec<Candidate>,
}
#[derive(Debug)]
pub struct Allocation {
    pub bytes: u64,
    pub distortion: f64,
    pub choices: Vec<usize>,
}

/// Pareto-frontier dynamic programming. A finite state cap fails explicitly;
/// silently pruning it would turn an exact budget search into a heuristic.
pub fn allocate(
    tensors: &[TensorChoices],
    budget: u64,
    fixed_overhead: u64,
    state_cap: usize,
) -> Result<Allocation, String> {
    if fixed_overhead > budget || state_cap == 0 {
        return Err("budget below overhead or zero state cap".into());
    }
    let mut frontier = vec![Allocation {
        bytes: fixed_overhead,
        distortion: 0.0,
        choices: Vec::new(),
    }];
    for tensor in tensors {
        if !tensor.sensitivity.is_finite() || tensor.sensitivity < 0.0 {
            return Err("invalid tensor sensitivity".into());
        }
        let mut next = Vec::new();
        for (choice, c) in tensor.candidates.iter().enumerate() {
            if !c.distortion.is_finite()
                || c.distortion < 0.0
                || (c.lossless && c.distortion != 0.0)
            {
                return Err("invalid candidate distortion".into());
            }
            if tensor.protect_lossless && !c.lossless {
                continue;
            }
            for prev in &frontier {
                let Some(bytes) = prev.bytes.checked_add(c.bytes).filter(|&v| v <= budget) else {
                    continue;
                };
                let distortion = prev.distortion + tensor.sensitivity * c.distortion;
                if !distortion.is_finite() {
                    return Err("distortion overflow".into());
                }
                let mut choices = prev.choices.clone();
                choices.push(choice);
                next.push(Allocation {
                    bytes,
                    distortion,
                    choices,
                });
                if next.len() > state_cap {
                    return Err("rate-distortion state cap exceeded".into());
                }
            }
        }
        next.sort_unstable_by(|a, b| {
            a.bytes
                .cmp(&b.bytes)
                .then(a.distortion.total_cmp(&b.distortion))
        });
        let mut best = f64::INFINITY;
        next.retain(|v| {
            if v.distortion < best {
                best = v.distortion;
                true
            } else {
                false
            }
        });
        if next.is_empty() {
            return Err("no feasible allocation within the complete byte budget".into());
        }
        frontier = next;
    }
    frontier
        .into_iter()
        .min_by(|a, b| {
            a.distortion
                .total_cmp(&b.distortion)
                .then(a.bytes.cmp(&b.bytes))
        })
        .ok_or_else(|| "no allocation".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn protects_sensitive_tensors_and_accounts_for_metadata() {
        let c = || {
            vec![
                Candidate {
                    bytes: 100,
                    distortion: 0.0,
                    lossless: true,
                },
                Candidate {
                    bytes: 50,
                    distortion: 2.0,
                    lossless: false,
                },
            ]
        };
        let tensors = [
            TensorChoices {
                sensitivity: 10.0,
                protect_lossless: true,
                candidates: c(),
            },
            TensorChoices {
                sensitivity: 1.0,
                protect_lossless: false,
                candidates: c(),
            },
        ];
        assert!(allocate(&tensors, 159, 10, 100).is_err());
        let result = allocate(&tensors, 160, 10, 100).unwrap();
        assert_eq!(result.choices, [0, 1]);
        assert_eq!(result.bytes, 160);
        assert_eq!(result.distortion, 2.0);
    }
    #[test]
    fn matches_exhaustive_enumeration() {
        let tensors: Vec<_> = (0..4)
            .map(|t| TensorChoices {
                sensitivity: (t + 1) as f64,
                protect_lossless: false,
                candidates: (0..3)
                    .map(|c| Candidate {
                        bytes: 20 + c * 10,
                        distortion: (2 - c) as f64,
                        lossless: c == 2,
                    })
                    .collect(),
            })
            .collect();
        for budget in 80..=170 {
            let actual = allocate(&tensors, budget, 7, 10000);
            let mut expected = f64::INFINITY;
            for code in 0..81 {
                let mut x = code;
                let mut bytes = 7;
                let mut distortion = 0.0;
                for t in &tensors {
                    let c = &t.candidates[x % 3];
                    x /= 3;
                    bytes += c.bytes;
                    distortion += t.sensitivity * c.distortion;
                }
                if bytes <= budget {
                    expected = expected.min(distortion);
                }
            }
            if expected.is_finite() {
                assert_eq!(actual.unwrap().distortion, expected);
            } else {
                assert!(actual.is_err());
            }
        }
    }
}
