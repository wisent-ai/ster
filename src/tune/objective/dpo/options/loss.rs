//! Which preference objective a run feeds its pairs into, and the settings
//! only some of those objectives read.

use super::*;

/// Which preference objective a pair's two sides are fed into.
///
/// Every one reads the same pair set and takes the same forward passes over
/// both sides; they differ in the scalar function applied at the end, and
/// in whether they read the frozen reference at all, which is why each
/// costs one match arm rather than a second trainer.
///
/// - DPO (Rafailov et al., arXiv 2305.18290): `-log σ(β · margin)` of the
///   log-ratios against the reference.
/// - IPO (Azar et al., arXiv 2310.12036): `(margin − 1/(2β))²` of the
///   length-normalized log-ratios.
/// - KTO (Ethayarajh et al., arXiv 2402.01306): each side scored on its own
///   against a reference point `z`, `λ_D (1 − σ(β (r_w − z))) + λ_U (1 −
///   σ(β (z − r_l)))`, with `z` the pair's mean log-ratio clamped at zero
///   and held constant, the batch-free estimate of the KL term.
/// - ORPO (Hong et al., arXiv 2403.07691): no reference; the chosen side's
///   mean negative log-likelihood plus `λ · −log σ(log odds(y_w) − log
///   odds(y_l))`, the odds of each side's mean per-token probability.
/// - SimPO (Meng et al., arXiv 2405.14734): no reference; `−log σ(β ·
///   (mean log π(y_w) − mean log π(y_l)) − γ)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpoLoss {
    Dpo,
    Ipo,
    Kto,
    Orpo,
    Simpo,
}

impl DpoLoss {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "dpo" => Ok(Self::Dpo),
            "ipo" => Ok(Self::Ipo),
            "kto" => Ok(Self::Kto),
            "orpo" => Ok(Self::Orpo),
            "simpo" => Ok(Self::Simpo),
            _ => Err(refuse(&LOSS_UNKNOWN, &[("value", &format!("{value:?}"))])),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Dpo => "dpo",
            Self::Ipo => "ipo",
            Self::Kto => "kto",
            Self::Orpo => "orpo",
            Self::Simpo => "simpo",
        }
    }

    /// Whether the log-probabilities are divided by the number of tokens they
    /// sum over.
    ///
    /// DPO's and KTO's derivations are over whole-sequence log-probabilities
    /// and length enters the objective on purpose. IPO, ORPO and SimPO
    /// compare per-token means — a target a long sequence reaches by length
    /// alone is not a preference signal — over the answer's completion
    /// tokens, never the prompt's.
    pub(in super::super) fn length_normalized(self) -> bool {
        matches!(self, Self::Ipo | Self::Orpo | Self::Simpo)
    }

    /// Whether the loss reads the frozen reference's log-probabilities;
    /// ORPO and SimPO are reference-free, so a run of them scores no
    /// reference.
    pub(in super::super) fn reads_reference(self) -> bool {
        !matches!(self, Self::Orpo | Self::Simpo)
    }

    /// Refuses a length-normalized loss on a pair set with a pair that
    /// states no prompt.
    ///
    /// The mean is over completion tokens, and a prompt-less pair does not
    /// say which of its tokens are the completion: Ster's own synthesizer
    /// writes the question into both sides (`Question: …\nAnswer: …`), and
    /// counting it would shrink every margin by the question's length. DPO
    /// and KTO sum, so a shared question cancels out of their margins, and
    /// they keep reading prompt-less pairs as before.
    pub(in super::super) fn admit(self, pairs: &PairSet, subject: &str) -> Result<()> {
        if !self.length_normalized() {
            return Ok(());
        }
        let bare: Vec<usize> = (0..pairs.pairs.len())
            .filter(|&index| pairs.pairs[index].prompt.is_none())
            .collect();
        let Some(first) = bare.first() else {
            return Ok(());
        };
        Err(refuse(
            &IPO_PROMPT_ABSENT,
            &[
                ("subject", subject),
                ("loss", self.name()),
                ("index", &first.to_string()),
                ("missing", &bare.len().to_string()),
                ("pairs", &pairs.pairs.len().to_string()),
            ],
        ))
    }
}

/// The settings only some losses read: SimPO's target margin `gamma`,
/// ORPO's odds-ratio weight `lambda`, and KTO's weights on the desirable
/// and undesirable sides. Each is required by the loss that reads it and
/// refused beside any other.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LossSettings {
    pub gamma: Option<f64>,
    pub lambda: Option<f64>,
    pub desirable_weight: Option<f64>,
    pub undesirable_weight: Option<f64>,
}

impl LossSettings {
    /// Refuses a setting `loss` needs and was not given, one out of its
    /// range, and one another loss reads.
    pub fn check(&self, loss: DpoLoss, subject: &str) -> Result<()> {
        // (flag, value, the loss that reads it, what it means, an example,
        // whether zero is allowed)
        let settings: [(&str, Option<f64>, DpoLoss, &str, &str, bool); 4] = [
            ("gamma", self.gamma, DpoLoss::Simpo, "the margin SimPO asks the chosen side to win by", "such as 0.5", true),
            ("lambda", self.lambda, DpoLoss::Orpo, "the weight of ORPO's odds-ratio term beside the likelihood", "such as 0.1", true),
            ("desirable-weight", self.desirable_weight, DpoLoss::Kto, "the weight of KTO's loss on the chosen side", "such as 1", false),
            ("undesirable-weight", self.undesirable_weight, DpoLoss::Kto, "the weight of KTO's loss on the rejected side", "such as 1", false),
        ];
        for (flag, value, reader, meaning, example, zero) in settings {
            match (value, reader == loss) {
                (None, true) => {
                    return Err(refuse(
                        &LOSS_SETTING_MISSING,
                        &[
                            ("subject", subject),
                            ("loss", loss.name()),
                            ("flag", flag),
                            ("meaning", meaning),
                            ("example", example),
                        ],
                    ));
                }
                (Some(value), false) => {
                    return Err(refuse(
                        &LOSS_SETTING_UNUSED,
                        &[
                            ("subject", subject),
                            ("loss", loss.name()),
                            ("flag", flag),
                            ("value", &value.to_string()),
                            ("reader", reader.name()),
                        ],
                    ));
                }
                (Some(value), true) if !(value.is_finite() && (value > 0.0 || (zero && value == 0.0))) => {
                    let bound = if zero { "a finite number of at least 0" } else { "a finite number above 0" };
                    return Err(refuse(
                        &LOSS_SETTING_UNUSABLE,
                        &[
                            ("subject", subject),
                            ("loss", loss.name()),
                            ("flag", flag),
                            ("value", &value.to_string()),
                            ("bound", bound),
                            ("example", example),
                        ],
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}
