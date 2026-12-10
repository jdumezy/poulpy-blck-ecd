use anyhow::{Result, ensure};
use num_complex::Complex;
use poulpy_ckks::{
    CKKSCtBounds, CoeffsMeta, Scale, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{
        CKKSAddOps, CKKSCopyOps, CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncodingScalar,
        CKKSImagOps, CKKSMulAddOps, CKKSMulOps, CKKSNegOps, CKKSPow2Ops, CKKSSubOps,
    },
    layouts::{CKKSPlaintextAlloc, CKKSPlaintextOwned, ScratchArenaTakeCKKSCiphertext},
};
use poulpy_core::{
    GLWEBytesOf,
    layouts::{GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use super::precision::plaintext_output_k;
use crate::{
    algebra::{AffineMap, Coefficient},
    scalar::BlockScalar,
};

#[derive(Clone, Copy)]
struct ScalarIndex(usize);

#[derive(Clone, Copy)]
enum SplitTerm {
    Exact {
        input: usize,
        quarter_turns: u8,
        shift: i64,
    },
    Scalar {
        input: usize,
        scalar: ScalarIndex,
    },
}

struct SplitRow {
    terms: Vec<SplitTerm>,
    bias: Option<ScalarIndex>,
}

/// Prepared split-ciphertext circuit for an affine coordinate map.
pub struct SplitAffinePlan<BE: Backend> {
    input_width: usize,
    rows: Vec<SplitRow>,
    scalars: Vec<CKKSPlaintextOwned<BE>>,
    scalar_log_delta: usize,
}

impl<BE: Backend> SplitAffinePlan<BE> {
    /// Compiles an affine map into exact shifts and encoded scalar multiplications.
    pub fn compile<F>(
        module: &Module<BE>,
        map: &AffineMap<F>,
        base2k: poulpy_core::layouts::Base2K,
        coeffs_meta: CoeffsMeta,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Self>
    where
        F: BlockScalar + CKKSEncodingScalar,
        Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F>,
    {
        let scalar_meta = effective_scalar_meta(map, coeffs_meta)?;
        let mut scalars = Vec::new();
        let mut rows = Vec::with_capacity(map.rows());
        for row in 0..map.rows() {
            let mut terms = Vec::new();
            for input in 0..map.cols() {
                let coefficient = map.matrix()[row * map.cols() + input];
                if coefficient_is_zero(coefficient) {
                    continue;
                }
                if let Some(scales) = exact_scales(coefficient) {
                    terms.extend(scales.into_iter().map(|(quarter_turns, shift)| {
                        SplitTerm::Exact {
                            input,
                            quarter_turns,
                            shift,
                        }
                    }));
                } else {
                    validate_precision(coefficient, scalar_meta)?;
                    let scalar = store_scalar(coefficient.value(), &mut scalars);
                    terms.push(SplitTerm::Scalar { input, scalar });
                }
            }
            validate_precision(map.bias()[row], scalar_meta)?;
            let bias = (!coefficient_is_zero(map.bias()[row]))
                .then(|| store_scalar(map.bias()[row].value(), &mut scalars));
            rows.push(SplitRow { terms, bias });
        }

        let scalars = scalars
            .into_iter()
            .map(|value| {
                let mut meta = scalar_meta.meta;
                let values = [value.re, value.im];
                let degree = if value.im == F::zero() {
                    meta.slots = SlotsKind::Real;
                    1
                } else {
                    meta.slots = SlotsKind::Complex;
                    2
                };
                let mut plaintext =
                    module.ckks_plaintext_alloc(degree.into(), base2k, scalar_meta.k);
                plaintext.set_meta_checked(meta)?;
                module.ckks_encode_coeffs_host_into(&mut plaintext, &values[..degree], scratch)?;
                Ok(plaintext)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            input_width: map.cols(),
            rows,
            scalars,
            scalar_log_delta: scalar_meta.log_delta(),
        })
    }

    /// Returns the number of input coordinate ciphertexts consumed by the plan.
    pub fn input_width(&self) -> usize {
        self.input_width
    }

    /// Returns the number of output coordinate ciphertexts produced by the plan.
    pub fn output_width(&self) -> usize {
        self.rows.len()
    }
}

/// Split affine-transform operations implemented by compatible Poulpy modules.
pub trait CKKSSplitAffineOps<BE: Backend> {
    /// Returns the scratch-memory requirement for a split affine evaluation.
    fn ckks_split_affine_tmp_bytes<R, A>(
        &self,
        plan: &SplitAffinePlan<BE>,
        output: &R,
        input: &A,
    ) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds;

    /// Evaluates a split affine plan into output coordinate ciphertexts.
    fn ckks_split_affine_into<Dst, Src>(
        &self,
        outputs: &mut [Dst],
        inputs: &[Src],
        plan: &SplitAffinePlan<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<BE> + CKKSCtBounds;
}

impl<BE: Backend> CKKSSplitAffineOps<BE> for Module<BE>
where
    Module<BE>: CKKSAddOps<BE>
        + CKKSCopyOps<BE>
        + CKKSImagOps<BE>
        + CKKSMulAddOps<BE>
        + CKKSMulOps<BE>
        + CKKSNegOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSSubOps<BE>
        + GLWEBytesOf<BE>,
{
    fn ckks_split_affine_tmp_bytes<R, A>(
        &self,
        plan: &SplitAffinePlan<BE>,
        output: &R,
        input: &A,
    ) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
    {
        let size = output.size();
        let mut operations = self
            .ckks_copy_tmp_bytes(output, input)
            .max(self.ckks_add_tmp_bytes(size))
            .max(self.ckks_mul_i_tmp_bytes(size))
            .max(self.ckks_div_i_tmp_bytes(size))
            .max(self.ckks_mul_pow2_tmp_bytes(size))
            .max(self.ckks_sub_tmp_bytes(size));
        for scalar in &plan.scalars {
            operations = operations
                .max(self.ckks_mul_pt_tmp_bytes(output, input, scalar))
                .max(self.ckks_mul_add_pt_tmp_bytes(output, input, scalar));
        }
        self.glwe_bytes_of_from_infos(output) + operations
    }

    fn ckks_split_affine_into<Dst, Src>(
        &self,
        outputs: &mut [Dst],
        inputs: &[Src],
        plan: &SplitAffinePlan<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<BE> + CKKSCtBounds,
    {
        ensure!(
            inputs.len() == plan.input_width,
            "split input width does not match plan"
        );
        ensure!(
            outputs.len() == plan.rows.len(),
            "split output width does not match plan"
        );
        for (output, row) in outputs.iter_mut().zip(&plan.rows) {
            let natural_k = row
                .terms
                .iter()
                .map(|term| match *term {
                    SplitTerm::Exact { input, .. } => inputs[input].k().as_usize(),
                    SplitTerm::Scalar { input, .. } => {
                        plaintext_output_k(inputs[input].k().as_usize(), plan.scalar_log_delta)
                    }
                })
                .min()
                .unwrap_or_else(|| inputs[0].k().as_usize());
            output.set_k(output.k().as_usize().min(natural_k).into());
            scratch.scope(|local| {
                let (mut term, mut local) = local.take_ckks_ciphertext_like_scratch(output);
                if let Some((&first, rest)) = row.terms.split_first() {
                    apply_term(self, output, inputs, plan, first, &mut local)?;
                    for &next in rest {
                        match next {
                            SplitTerm::Scalar { input, scalar } => self.ckks_mul_add_pt_into(
                                output,
                                &inputs[input],
                                &plan.scalars[scalar.0],
                                &mut local,
                            )?,
                            SplitTerm::Exact { .. } => {
                                apply_term(self, &mut term, inputs, plan, next, &mut local)?;
                                self.ckks_add_assign(output, &term, &mut local)?;
                            }
                        }
                    }
                } else {
                    self.ckks_sub_into(output, &inputs[0], &inputs[0], &mut local)?;
                }
                if let Some(bias) = row.bias {
                    self.ckks_add_assign(output, &plan.scalars[bias.0], &mut local)?;
                }
                Ok::<_, anyhow::Error>(())
            })?;
        }
        Ok(())
    }
}

fn apply_term<BE, M, Dst, Src>(
    module: &M,
    dst: &mut Dst,
    inputs: &[Src],
    plan: &SplitAffinePlan<BE>,
    term: SplitTerm,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    M: CKKSCopyOps<BE> + CKKSImagOps<BE> + CKKSMulOps<BE> + CKKSNegOps<BE> + CKKSPow2Ops<BE>,
    Dst: GLWEToBackendMut<BE> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    match term {
        SplitTerm::Exact {
            input,
            quarter_turns,
            shift,
        } => {
            module.ckks_copy(dst, &inputs[input], scratch)?;
            if shift > 0 {
                module.ckks_mul_pow2_assign(shift as usize, dst, scratch)?;
            } else if shift < 0 {
                module.ckks_div_pow2_assign(shift.unsigned_abs() as usize, dst)?;
            }
            match quarter_turns {
                0 => {}
                1 => module.ckks_mul_i_assign(dst, scratch)?,
                2 => module.ckks_neg_assign(dst)?,
                3 => module.ckks_div_i_assign(dst, scratch)?,
                _ => unreachable!("quarter turns are reduced modulo four"),
            }
        }
        SplitTerm::Scalar { input, scalar } => {
            module.ckks_mul_pt_into(dst, &inputs[input], &plan.scalars[scalar.0], scratch)?;
        }
    }
    Ok(())
}

fn coefficient_is_zero<F: BlockScalar>(coefficient: Coefficient<F>) -> bool {
    let value = coefficient.value();
    value.re == F::zero() && value.im == F::zero()
}

fn exact_scales<F: BlockScalar>(coefficient: Coefficient<F>) -> Option<Vec<(u8, i64)>> {
    let (re, im, log_den) = coefficient.exact_parts()?;
    let mut terms = Vec::new();
    for (value, positive_turn, negative_turn) in [(re, 0, 2), (im, 1, 3)] {
        let mut magnitude = value.unsigned_abs();
        while magnitude != 0 {
            let bit = magnitude.trailing_zeros();
            terms.push((
                if value > 0 {
                    positive_turn
                } else {
                    negative_turn
                },
                i64::from(bit) - i64::from(log_den),
            ));
            if terms.len() > 4 {
                return None;
            }
            magnitude &= magnitude - 1;
        }
    }
    Some(terms)
}

fn validate_precision<F: BlockScalar>(
    coefficient: Coefficient<F>,
    coeffs_meta: CoeffsMeta,
) -> Result<()> {
    if let Some((_, _, log_den)) = coefficient.exact_parts() {
        ensure!(
            coeffs_meta.log_delta() >= log_den as usize,
            "coefficient precision {} cannot represent an exact dyadic denominator 2^{log_den}",
            coeffs_meta.log_delta()
        );
    }
    let value = coefficient.value();
    ensure!(
        value.re.is_finite() && value.im.is_finite(),
        "affine coefficient is not finite"
    );
    Ok(())
}

fn effective_scalar_meta<F: BlockScalar>(
    map: &AffineMap<F>,
    requested: CoeffsMeta,
) -> Result<CoeffsMeta> {
    let mut all_exact = true;
    let mut exact_log_delta = 0usize;
    for coefficient in map
        .matrix()
        .iter()
        .copied()
        .filter(|coefficient| {
            !coefficient_is_zero(*coefficient) && exact_scales(*coefficient).is_none()
        })
        .chain(
            map.bias()
                .iter()
                .copied()
                .filter(|coefficient| !coefficient_is_zero(*coefficient)),
        )
    {
        match coefficient.exact_parts() {
            Some((_, _, log_den)) => exact_log_delta = exact_log_delta.max(log_den as usize),
            None => all_exact = false,
        }
    }
    let log_delta = if all_exact {
        exact_log_delta
    } else {
        ensure!(
            requested.log_delta() >= exact_log_delta,
            "coefficient precision {} cannot represent an exact dyadic denominator 2^{exact_log_delta}",
            requested.log_delta()
        );
        requested.log_delta()
    };
    let mut meta = requested.meta;
    meta.scale = Scale::Log(log_delta);
    meta.log_sparsity = 0;
    meta.slot_layout = SlotLayout::Full;
    Ok(CoeffsMeta {
        k: (log_delta + requested.log_budget()).into(),
        meta,
        fewest_limbs: false,
    })
}

fn store_scalar<F: BlockScalar>(value: Complex<F>, scalars: &mut Vec<Complex<F>>) -> ScalarIndex {
    let index = scalars
        .iter()
        .take(64)
        .position(|&stored| stored == value)
        .unwrap_or_else(|| {
            scalars.push(value);
            scalars.len() - 1
        });
    ScalarIndex(index)
}
