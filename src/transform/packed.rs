use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use poulpy_ckks::{
    CKKSCtBounds, CoeffsMeta, SetCKKSInfos, SlotLayout,
    api::{
        CKKSAddOps, CKKSCopyOps, CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncodingScalar,
        CKKSLinearTransformationOps, CKKSSubOps, LinearTransformationBabySteps,
        LinearTransformationPrepared,
    },
    encoding::ckks_linear_transformation_encode_from_diagonals,
    layouts::{CKKSPlaintextAlloc, CKKSPlaintextOwned, ComplexDiagonals},
};
use poulpy_core::{
    CoreError, GLWEBytesOf,
    layouts::{
        Diagonals, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey,
        GetTensorKey, LWEInfos, LinearTransformationPlan, TorusPrecision, galois_of_rotation,
        prepared::{GLWEAutomorphismKeyPreparedBackendRef, GLWETensorKeyPreparedBackendRef},
    },
};
use poulpy_hal::{
    api::{CnvPVecAlloc, ModuleN},
    layouts::{Backend, Module, ScratchArena},
};

use super::TransformStrategy;
use super::precision::plaintext_output_k;
use crate::{algebra::AffineMap, layout::PackedLayout, scalar::BlockScalar};

enum PackedLinear<BE: Backend> {
    Zero,
    Identity,
    Transform {
        prepared: LinearTransformationPrepared<BE>,
        schedule: LinearTransformationPlan,
    },
}

// Plaintext diagonals only use automorphism keys.
struct PackedAffineKeys<'a, H>(&'a H);

impl<BE: Backend, H: GetAutomorphismKey<BE>> GetAutomorphismKey<BE> for PackedAffineKeys<'_, H> {
    fn lookup_automorphism_key(
        &self,
        p: i64,
        k: TorusPrecision,
    ) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.0.lookup_automorphism_key(p, k)
    }

    fn get_automorphism_key(
        &self,
        p: i64,
        k: TorusPrecision,
    ) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.0.get_automorphism_key(p, k)
    }
}

impl<BE: Backend, H> GetTensorKey<BE> for PackedAffineKeys<'_, H> {
    fn lookup_tensor_key(
        &self,
        _k: TorusPrecision,
    ) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE>> {
        Err(CoreError::GGLWEKeyUse {
            op: "ckks_packed_affine_into",
            detail: "packed affine plans use plaintext diagonals".into(),
        })
    }
}

/// Prepared packed-ciphertext circuit for an affine coordinate map.
pub struct PackedAffinePlan<BE: Backend> {
    layout: PackedLayout,
    input_width: usize,
    output_width: usize,
    linear: PackedLinear<BE>,
    bias: Option<CKKSPlaintextOwned<BE>>,
    galois_elements: Vec<i64>,
    output_drop: usize,
}

impl<BE: Backend> PackedAffinePlan<BE> {
    #[allow(clippy::too_many_arguments)]
    /// Compiles an affine map for a backend, layout, scale, and transform strategy.
    pub fn compile<F>(
        module: &Module<BE>,
        layout: PackedLayout,
        map: &AffineMap<F>,
        base2k: poulpy_core::layouts::Base2K,
        coeffs_meta: CoeffsMeta,
        strategy: TransformStrategy,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Self>
    where
        F: BlockScalar + CKKSEncodingScalar,
        Module<BE>: CKKSPlaintextAlloc<BE>
            + CKKSEncodingOps<BE, F>
            + CKKSLinearTransformationOps<BE>
            + CnvPVecAlloc<BE>
            + ModuleN,
    {
        ensure!(
            layout.slots() == module.n() / 2,
            "packed layout has {} slots, backend module has {}",
            layout.slots(),
            module.n() / 2
        );
        ensure!(
            map.cols() <= layout.block_width() && map.rows() <= layout.block_width(),
            "affine map shape {}x{} exceeds packed block width {}",
            map.rows(),
            map.cols(),
            layout.block_width()
        );

        let matrix_meta = effective_meta(map.matrix(), coeffs_meta)?;
        let bias_meta = effective_meta(map.bias(), coeffs_meta)?;
        let all_zero = map.matrix().iter().all(is_zero);
        let identity = is_identity(map);
        let (linear, galois_elements) = if all_zero {
            (PackedLinear::Zero, Vec::new())
        } else if identity {
            (PackedLinear::Identity, Vec::new())
        } else {
            let diagonals = build_diagonals(layout, map);
            let strategy = strategy.resolve(&diagonals.galois(), layout.slots())?;
            let encoded = ckks_linear_transformation_encode_from_diagonals(
                module,
                base2k,
                matrix_meta,
                &diagonals,
                strategy,
                false,
                scratch,
            )?;
            let galois_elements = encoded.galois_elements(module.n() as i64 * 2);
            let first = encoded
                .first_diagonal_plaintext()
                .expect("non-zero diagonal map produced an empty transform");
            let schedule = encoded.index();
            let mut prepared =
                LinearTransformationPrepared::alloc_prepared_from_index(module, &schedule, first);
            module.ckks_linear_transformation_rhs_prepare(&mut prepared, &encoded, scratch)?;
            (
                PackedLinear::Transform { prepared, schedule },
                galois_elements,
            )
        };

        let output_drop = matches!(&linear, PackedLinear::Transform { .. })
            .then(|| matrix_meta.log_delta())
            .unwrap_or(0);
        let bias = encode_bias(module, layout, map, base2k, bias_meta, scratch)?;
        Ok(Self {
            layout,
            input_width: map.cols(),
            output_width: map.rows(),
            linear,
            bias,
            galois_elements,
            output_drop,
        })
    }

    /// Returns the packed slot layout used by this plan.
    pub fn layout(&self) -> PackedLayout {
        self.layout
    }

    /// Returns the number of input block coordinates consumed by the plan.
    pub fn input_width(&self) -> usize {
        self.input_width
    }

    /// Returns the number of output block coordinates produced by the plan.
    pub fn output_width(&self) -> usize {
        self.output_width
    }

    /// Returns the Galois elements required by the packed linear transform.
    pub fn galois_elements(&self) -> &[i64] {
        &self.galois_elements
    }

    /// Defers output narrowing until an explicit copy after rotations.
    pub(crate) fn without_output_drop(mut self) -> Self {
        self.output_drop = 0;
        self
    }

    /// Returns the exact bit cost of the plan's linear plaintext multiplication.
    pub(crate) fn output_drop(&self) -> usize {
        self.output_drop
    }

    /// Allocates reusable baby-step storage compatible with an input ciphertext.
    pub fn alloc_workspace<C>(&self, module: &Module<BE>, input: &C) -> PackedAffineWorkspace<BE>
    where
        Module<BE>: CnvPVecAlloc<BE>,
        C: GLWEInfos,
    {
        let babies =
            match &self.linear {
                PackedLinear::Transform { schedule, .. } => Some(
                    LinearTransformationBabySteps::alloc(module, &schedule.baby_galois, input),
                ),
                PackedLinear::Zero | PackedLinear::Identity => None,
            };
        PackedAffineWorkspace { babies }
    }
}

/// Reusable storage for evaluating a packed affine plan.
pub struct PackedAffineWorkspace<BE: Backend> {
    babies: Option<LinearTransformationBabySteps<BE>>,
}

/// Packed affine-transform operations implemented by compatible Poulpy modules.
pub trait CKKSPackedAffineOps<BE: Backend> {
    /// Returns the scratch-memory requirement for a packed affine evaluation.
    fn ckks_packed_affine_tmp_bytes<C, K>(
        &self,
        plan: &PackedAffinePlan<BE>,
        input: &C,
        key: &K,
    ) -> usize
    where
        C: CKKSCtBounds,
        K: GGLWEInfos;

    /// Evaluates a packed affine plan into an output ciphertext.
    fn ckks_packed_affine_into<Dst, Src, H>(
        &self,
        dst: &mut Dst,
        input: &Src,
        plan: &PackedAffinePlan<BE>,
        workspace: &mut PackedAffineWorkspace<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<BE> + CKKSCtBounds,
        H: GetAutomorphismKey<BE>;
}

impl<BE: Backend> CKKSPackedAffineOps<BE> for Module<BE>
where
    Module<BE>: CKKSLinearTransformationOps<BE>
        + CKKSCopyOps<BE>
        + CKKSSubOps<BE>
        + CKKSAddOps<BE>
        + CnvPVecAlloc<BE>
        + GLWEBytesOf<BE>,
{
    fn ckks_packed_affine_tmp_bytes<C, K>(
        &self,
        plan: &PackedAffinePlan<BE>,
        input: &C,
        key: &K,
    ) -> usize
    where
        C: CKKSCtBounds,
        K: GGLWEInfos,
    {
        let linear = match &plan.linear {
            PackedLinear::Transform { prepared, schedule } => {
                let diagonal = prepared.first_diagonal_plaintext().unwrap();
                self.ckks_linear_transformation_baby_steps_prepare_tmp_bytes(input, schedule, key)
                    // The tensor-key layout is unused for plaintext diagonals.
                    .max(self.ckks_linear_transformation_eval_tmp_bytes(
                        input, diagonal, schedule, key, key,
                    ))
            }
            PackedLinear::Identity => self.ckks_copy_tmp_bytes(input, input),
            PackedLinear::Zero => self.ckks_sub_tmp_bytes(input.size()),
        };
        if plan.bias.is_some() {
            linear.max(self.ckks_add_tmp_bytes(input.size()))
        } else {
            linear
        }
    }

    fn ckks_packed_affine_into<Dst, Src, H>(
        &self,
        dst: &mut Dst,
        input: &Src,
        plan: &PackedAffinePlan<BE>,
        workspace: &mut PackedAffineWorkspace<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<BE> + CKKSCtBounds,
        H: GetAutomorphismKey<BE>,
    {
        ensure!(
            input.n().as_usize() / 2 == plan.layout.slots(),
            "packed ciphertext and plan use different slot counts"
        );
        dst.set_k(
            dst.k()
                .as_usize()
                .min(plaintext_output_k(input.k().as_usize(), plan.output_drop))
                .into(),
        );
        match &plan.linear {
            PackedLinear::Zero => self.ckks_sub_into(dst, input, input, scratch)?,
            PackedLinear::Identity => self.ckks_copy(dst, input, scratch)?,
            PackedLinear::Transform { prepared, schedule } => {
                let babies = workspace.babies.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("packed affine workspace has no baby-step cache")
                })?;
                if babies.size() != input.size() || babies.cols() != input.rank().as_usize() + 1 {
                    *babies =
                        LinearTransformationBabySteps::alloc(self, &schedule.baby_galois, input);
                }
                self.ckks_linear_transformation_baby_steps_prepare(babies, input, keys, scratch)?;
                self.ckks_linear_transformation_eval_into(
                    dst,
                    input,
                    babies,
                    prepared,
                    &PackedAffineKeys(keys),
                    scratch,
                )?;
            }
        }
        if let Some(bias) = &plan.bias {
            self.ckks_add_assign(dst, bias, scratch)?;
        }
        Ok(())
    }
}

fn is_zero<F: BlockScalar>(coefficient: &crate::algebra::Coefficient<F>) -> bool {
    let value = (*coefficient).value();
    value.re == F::zero() && value.im == F::zero()
}

fn is_one<F: BlockScalar>(coefficient: &crate::algebra::Coefficient<F>) -> bool {
    coefficient.exact_parts() == Some((1, 0, 0))
}

fn is_identity<F: BlockScalar>(map: &AffineMap<F>) -> bool {
    map.rows() == map.cols()
        && (0..map.rows()).all(|row| {
            (0..map.cols()).all(|col| {
                let coefficient = &map.matrix()[row * map.cols() + col];
                if row == col {
                    is_one(coefficient)
                } else {
                    is_zero(coefficient)
                }
            })
        })
}

fn effective_meta<F: BlockScalar>(
    coefficients: &[crate::algebra::Coefficient<F>],
    requested: CoeffsMeta,
) -> Result<CoeffsMeta> {
    let mut exact_log_delta = 0usize;
    for coefficient in coefficients {
        if let Some((_, _, log_den)) = coefficient.exact_parts() {
            exact_log_delta = exact_log_delta.max(log_den as usize);
        }
        let value = coefficient.value();
        ensure!(
            value.re.is_finite() && value.im.is_finite(),
            "affine coefficient is not finite"
        );
    }
    ensure!(
        requested.log_delta() >= exact_log_delta,
        "coefficient precision {} cannot represent an exact dyadic denominator 2^{exact_log_delta}",
        requested.log_delta()
    );
    let mut meta = requested.meta;
    meta.log_sparsity = 0;
    meta.slots = poulpy_ckks::SlotsKind::Complex;
    meta.slot_layout = SlotLayout::Full;
    Ok(CoeffsMeta {
        k: (requested.log_delta() + requested.log_budget()).into(),
        meta,
        fewest_limbs: false,
    })
}

fn build_diagonals<F: BlockScalar>(
    layout: PackedLayout,
    map: &AffineMap<F>,
) -> ComplexDiagonals<F> {
    if !layout.is_interleaved() {
        return build_contiguous_diagonals(layout, map);
    }
    let mut real = Diagonals::new(layout.slots());
    let mut imag = Diagonals::new(layout.slots());
    let mut diagonals = BTreeMap::new();
    for row in 0..map.rows() {
        for col in 0..map.cols() {
            let value = map.matrix()[row * map.cols() + col].value();
            if value.re == F::zero() && value.im == F::zero() {
                continue;
            }
            let lane_rotation = (col + layout.lane_width() - row) % layout.lane_width();
            let diagonal = (lane_rotation * layout.block_count()) as i64;
            let (re, im) = diagonals.entry(diagonal).or_insert_with(|| {
                (
                    vec![F::zero(); layout.slots()],
                    vec![F::zero(); layout.slots()],
                )
            });
            for block in 0..layout.block_count() {
                let slot = layout.slot(block, row);
                re[slot] = value.re;
                im[slot] = value.im;
            }
        }
    }
    for (diagonal, (re, im)) in diagonals {
        if re.iter().any(|&value| value != F::zero()) {
            real.set(galois_of_rotation(diagonal), re);
        }
        if im.iter().any(|&value| value != F::zero()) {
            imag.set(galois_of_rotation(diagonal), im);
        }
    }
    ComplexDiagonals::new(real, imag)
}

fn build_contiguous_diagonals<F: BlockScalar>(
    layout: PackedLayout,
    map: &AffineMap<F>,
) -> ComplexDiagonals<F> {
    let mut real = Diagonals::new(layout.slots());
    let mut imag = Diagonals::new(layout.slots());
    for diagonal in -(map.rows() as i64 - 1)..map.cols() as i64 {
        let mut re = vec![F::zero(); layout.slots()];
        let mut im = vec![F::zero(); layout.slots()];
        let mut has_re = false;
        let mut has_im = false;
        for block in 0..layout.block_count() {
            for row in 0..map.rows() {
                let col = row as i64 + diagonal;
                if !(0..map.cols() as i64).contains(&col) {
                    continue;
                }
                let value = map.matrix()[row * map.cols() + col as usize].value();
                let slot = layout.slot(block, row);
                re[slot] = value.re;
                im[slot] = value.im;
                has_re |= value.re != F::zero();
                has_im |= value.im != F::zero();
            }
        }
        if has_re {
            real.set(galois_of_rotation(diagonal), re);
        }
        if has_im {
            imag.set(galois_of_rotation(diagonal), im);
        }
    }
    ComplexDiagonals::new(real, imag)
}

fn encode_bias<BE, F>(
    module: &Module<BE>,
    layout: PackedLayout,
    map: &AffineMap<F>,
    base2k: poulpy_core::layouts::Base2K,
    coeffs_meta: CoeffsMeta,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<Option<CKKSPlaintextOwned<BE>>>
where
    BE: Backend,
    F: BlockScalar + CKKSEncodingScalar,
    Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F> + ModuleN,
{
    if map.bias().iter().all(is_zero) {
        return Ok(None);
    }
    let mut re = vec![F::zero(); layout.slots()];
    let mut im = vec![F::zero(); layout.slots()];
    for block in 0..layout.block_count() {
        for (row, coefficient) in map.bias().iter().enumerate() {
            let value = coefficient.value();
            let slot = layout.slot(block, row);
            re[slot] = value.re;
            im[slot] = value.im;
        }
    }
    let mut bias = module.ckks_plaintext_alloc(module.n().into(), base2k, coeffs_meta.k);
    bias.set_meta_checked(coeffs_meta.meta)?;
    module.ckks_encode_slots_host_into(&mut bias, &re, &im, scratch)?;
    Ok(Some(bias))
}

#[cfg(test)]
mod tests {
    use poulpy_ckks::CoeffsMeta;

    use super::effective_meta;
    use crate::algebra::Coefficient;

    #[test]
    fn exact_coefficients_preserve_bit_granular_requested_precision() {
        let requested = CoeffsMeta::from_delta_budget(6, 4);
        let effective = effective_meta(&[Coefficient::<f64>::exact(1, 0, 6)], requested).unwrap();
        assert_eq!(effective.log_delta(), 6);
        assert_eq!(effective.k.as_usize(), 10);
    }

    #[test]
    fn approximate_coefficients_use_the_requested_precision() {
        let requested = CoeffsMeta::from_delta_budget(24, 4);
        let effective =
            effective_meta(&[Coefficient::<f64>::approximate(0.1, 0.0)], requested).unwrap();
        assert_eq!(effective.log_delta(), 24);
        assert_eq!(effective.k.as_usize(), 28);
    }
}
