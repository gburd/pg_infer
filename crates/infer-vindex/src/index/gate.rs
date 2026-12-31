//! Gate KNN search — brute-force and batched.
//!
//! All gate KNN methods for VectorIndex: single-query, batched,
//! score computation, and top-K selection.

use infer_compute::ComputeBackend;
use ndarray::{Array1, Array2, ArrayView2};

use super::core::VectorIndex;
use super::types::*;

/// Gate scores batch: gate[N, hidden] × x[seq, hidden]^T → [N, seq].
/// Equivalent to original gate.dot(&x.t()).
fn gate_matmul(gate: &ArrayView2<f32>, x: &ArrayView2<f32>) -> Array2<f32> {
    let cpu = infer_compute::CpuBackend;
    // gate[N, hidden] @ x[seq, hidden]^T = matmul_transb(gate, x) → [N, seq]
    cpu.matmul_transb(*gate, *x)
}

/// GPU-accelerated gate matmul for the single-position decode case.
///
/// When `x` is a single row (seq_len == 1) and the caller passes a Metal
/// backend, route the gate gemv through `f32_gemv` — the dedicated
/// row-per-simdgroup kernel that closed lm_head on the 4B. Returns
/// `None` if the gemv threshold isn't met or seq_len > 1; caller falls
/// back to `gate_matmul` (CPU BLAS).
///
/// Shape note: returns the [N, 1] column vector laid out as [N]; caller
/// wraps it into Array2 shape (N, 1) at the seam.
fn gate_gemv_gpu(
    gate: &ArrayView2<f32>,
    x: &ArrayView2<f32>,
    backend: &dyn infer_compute::ComputeBackend,
) -> Option<Array2<f32>> {
    if x.shape()[0] != 1 {
        return None;
    }
    let x_row = x.row(0);
    let x_slice = x_row.as_slice()?;
    // Force GPU dispatch regardless of the backend's flop_threshold —
    // per-layer gate gemvs are ~50–200 M FLOPs, below the default 500 M
    // threshold that protects tiny one-off gemvs. At 34/60 layers × every
    // decode token the aggregated saving is real even if each call alone
    // would be dispatch-bound.
    let scores = backend.f32_gemv_force(*gate, x_slice)?;
    Array2::from_shape_vec((gate.shape()[0], 1), scores).ok()
}

/// Resolved gate matrix data — owned f32 with feature count.
pub(crate) struct GateData {
    pub(crate) data: Vec<f32>,
    pub(crate) num_features: usize,
}

impl GateData {
    fn view(&self, hidden_size: usize) -> ArrayView2<'_, f32> {
        ArrayView2::from_shape((self.num_features, hidden_size), &self.data).unwrap()
    }
}

/// Gate KNN methods for VectorIndex.
impl VectorIndex {
    /// The layer's gate matrix as owned, contiguous f32.  Copies; the scan in
    /// `gate_scores()` does not, so prefer that for a single query.
    pub(crate) fn resolve_gate(&self, layer: usize) -> Option<GateData> {
        if let Some(Some(ref matrix)) = self.gate_vectors.get(layer) {
            return Some(GateData {
                data: matrix.as_slice()?.to_vec(),
                num_features: matrix.shape()[0],
            });
        }
        let (raw, num_features) = self.gate_layer_bytes(layer)?;
        let data = crate::config::dtype::decode_floats(raw, self.gate_mmap_dtype);
        Some(GateData { data, num_features })
    }

    /// The mmap'd bytes of one layer's gate matrix, and its row count.
    /// `None` when the layer is absent, empty, or runs past the file.
    fn gate_layer_bytes(&self, layer: usize) -> Option<(&[u8], usize)> {
        use crate::config::dtype::{bytes_per_float, StorageDtype};
        let mmap = self.gate_mmap_bytes.as_ref()?;
        let slice = self.gate_mmap_slices.get(layer)?;
        if slice.num_features == 0 {
            return None;
        }
        // Ternary slices store a byte offset and pack four weights per byte.
        let (start, row_bytes) = match self.gate_mmap_dtype {
            StorageDtype::Ternary => (slice.float_offset, self.hidden_size / 4),
            dtype => {
                let bpf = bytes_per_float(dtype);
                (slice.float_offset * bpf, self.hidden_size * bpf)
            }
        };
        let raw = mmap.get(start..start + slice.num_features * row_bytes)?;
        Some((raw, slice.num_features))
    }

    /// Dot product of every gate row at `layer` with `residual`.
    ///
    /// Reads the mmap in place and allocates only the scores.  f16 rows are
    /// widened one at a time into a buffer that stays in L1, so memory
    /// bandwidth is spent on the f16 bytes rather than on an f32 copy of the
    /// layer, and nothing needs caching between queries.
    fn gate_scores(&self, layer: usize, residual: &Array1<f32>) -> Option<Array1<f32>> {
        use crate::config::dtype::StorageDtype;
        if let Some(Some(ref matrix)) = self.gate_vectors.get(layer) {
            return Some(matrix.dot(residual));
        }
        let (raw, num_features) = self.gate_layer_bytes(layer)?;
        match self.gate_mmap_dtype {
            StorageDtype::F32 => {
                // SAFETY: any bit pattern is a valid f32; the emptiness checks
                // reject a slice that is not 4-byte aligned.
                let (head, floats, tail) = unsafe { raw.align_to::<f32>() };
                if !head.is_empty() || !tail.is_empty() {
                    return None;
                }
                let gate = ArrayView2::from_shape((num_features, self.hidden_size), floats).ok()?;
                Some(gate.dot(residual))
            }
            StorageDtype::F16 => {
                let mut row = Array1::<f32>::zeros(self.hidden_size);
                let mut scores = Vec::with_capacity(num_features);
                for bytes in raw.chunks_exact(self.hidden_size * 2) {
                    infer_models::quant::half::decode_f16_into(bytes, row.as_slice_mut()?);
                    scores.push(row.dot(residual));
                }
                Some(Array1::from_vec(scores))
            }
            StorageDtype::Ternary => infer_compute::CpuBackend
                .ternary_matvec(raw, residual.as_slice()?, num_features, self.hidden_size)
                .map(Array1::from_vec),
        }
    }

    /// Gate KNN: the top-K features at a layer by magnitude of the dot product
    /// with `residual`.
    ///
    /// Returns (feature_index, dot_product) sorted by absolute magnitude
    /// descending, so a strong negative score ranks with a strong positive one.
    pub fn gate_knn(
        &self,
        layer: usize,
        residual: &Array1<f32>,
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        self.gate_scores(layer, residual)
            .map(|scores| Self::top_k_from_scores(&scores, top_k))
            .unwrap_or_default()
    }

    /// `gate_knn()` that reports a layer without gate vectors as `None`.
    pub fn gate_walk(
        &self,
        layer: usize,
        residual: &Array1<f32>,
        top_k: usize,
    ) -> Option<Vec<(usize, f32)>> {
        self.gate_scores(layer, residual)
            .map(|scores| Self::top_k_from_scores(&scores, top_k))
    }

    /// NaN scores are dropped: one damaged gate row must not hide the layer's
    /// other features, and NaN has no place in a ranking.
    fn top_k_from_scores(scores: &Array1<f32>, top_k: usize) -> Vec<(usize, f32)> {
        let by_magnitude = |a: &(usize, f32), b: &(usize, f32)| b.1.abs().total_cmp(&a.1.abs());
        let mut indexed: Vec<(usize, f32)> = scores
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, score)| !score.is_nan())
            .collect();
        if top_k < indexed.len() {
            indexed.select_nth_unstable_by(top_k, by_magnitude);
            indexed.truncate(top_k);
        }
        indexed.sort_unstable_by(by_magnitude);
        indexed
    }

    /// Full walk: gate KNN at each layer, annotated with down token metadata.
    pub fn walk(&self, residual: &Array1<f32>, layers: &[usize], top_k: usize) -> WalkTrace {
        let mut trace_layers = Vec::with_capacity(layers.len());

        for &layer in layers {
            let hits = self.gate_knn(layer, residual, top_k);
            let walk_hits: Vec<WalkHit> = hits
                .into_iter()
                .filter_map(|(feature, gate_score)| {
                    let meta = self.feature_meta(layer, feature)?;
                    Some(WalkHit {
                        layer,
                        feature,
                        gate_score,
                        meta,
                    })
                })
                .collect();
            trace_layers.push((layer, walk_hits));
        }

        WalkTrace {
            layers: trace_layers,
        }
    }

    /// Batched gate KNN: compute scores for ALL sequence positions in one BLAS gemm.
    ///
    /// Input: x is [seq_len, hidden]. Computes gate_vectors @ x^T = [features, seq_len].
    /// Returns the union of per-position top-K feature indices (sorted).
    /// One gemm replaces seq_len separate gemv calls.
    pub fn gate_knn_batch(&self, layer: usize, x: &Array2<f32>, top_k: usize) -> Vec<usize> {
        let seq_len = x.shape()[0];
        if seq_len == 0 {
            return vec![];
        }

        // Fast path: zero-copy f32 mmap
        let scores_2d = if let Some(s) = self.gate_scores_2d_fast(layer, x) {
            s
        } else if let Some(gate) = self.resolve_gate(layer) {
            gate_matmul(&gate.view(self.hidden_size), &x.view())
        } else {
            return vec![];
        };

        // scores_2d is [num_features, seq_len]
        // For each position, take top-K features and union them
        let mut feature_set = std::collections::BTreeSet::new();

        for s in 0..seq_len {
            let hits = Self::top_k_from_scores(&scores_2d.column(s).to_owned(), top_k);
            feature_set.extend(hits.into_iter().map(|(idx, _)| idx));
        }

        feature_set.into_iter().collect()
    }

    // Feature store methods (load_down/up_features, down/up_layer_matrix)
    // are in feature_store.rs

    /// Compute gate scores for all features × all positions in one BLAS gemm.
    /// Returns [seq_len, intermediate] matrix = x @ gate_vectors^T.
    /// These scores are the gate projections — the same as x @ W_gate.T.
    pub fn gate_scores_batch(&self, layer: usize, x: &Array2<f32>) -> Option<Array2<f32>> {
        self.gate_scores_batch_backend(layer, x, None)
    }

    /// Backend-aware gate scores. When `backend` is present and `x` is
    /// a single row (seq_len == 1), route through `f32_gemv` — the
    /// same row-per-simdgroup path that closed lm_head. On Gemma 4 31B
    /// decode (hidden = 5376, ~18 K features, 60 layers) the CPU-BLAS
    /// path clocks ~4.3 ms/layer × 60 = 258 ms/token = 60 % of decode.
    /// Metal f32_gemv was measured at ~1 ms/layer on the lm_head of
    /// similar shape, so the upside is ~200 ms/token.
    pub fn gate_scores_batch_backend(
        &self,
        layer: usize,
        x: &Array2<f32>,
        backend: Option<&dyn infer_compute::ComputeBackend>,
    ) -> Option<Array2<f32>> {
        if x.shape()[0] == 0 {
            return None;
        }

        // Metal gemv fast path (decode / single-row prefill).
        if let Some(be) = backend {
            if x.shape()[0] == 1 {
                if let Some(scores_2d) = self.gate_scores_2d_gpu(layer, x, be) {
                    return Some(scores_2d.t().to_owned());
                }
            }
        }

        // BLAS paths.
        let scores_2d = if let Some(s) = self.gate_scores_2d_fast(layer, x) {
            s
        } else {
            let gate = self.resolve_gate(layer)?;
            gate_matmul(&gate.view(self.hidden_size), &x.view())
        };
        Some(scores_2d.t().to_owned())
    }

    /// Zero-copy GPU gate scores for the f32 mmap, single-row `x`.
    /// Matches `gate_scores_2d_fast` shape contract: returns [N, 1].
    fn gate_scores_2d_gpu(
        &self,
        layer: usize,
        x: &Array2<f32>,
        backend: &dyn infer_compute::ComputeBackend,
    ) -> Option<Array2<f32>> {
        // An edited layer lives on the heap; the mmap still has the old rows.
        if matches!(self.gate_vectors.get(layer), Some(Some(_))) {
            return None;
        }
        // f32 mmap (zero-copy, the production path for f32 gate vectors).
        if self.gate_mmap_dtype == crate::config::dtype::StorageDtype::F32 {
            if let Some(ref mmap) = self.gate_mmap_bytes {
                if let Some(slice) = self.gate_mmap_slices.get(layer) {
                    if slice.num_features == 0 {
                        return None;
                    }
                    let byte_offset = slice.float_offset * 4;
                    let byte_end = byte_offset + slice.num_features * self.hidden_size * 4;
                    if byte_end > mmap.len() {
                        return None;
                    }
                    let data = unsafe {
                        let ptr = mmap[byte_offset..byte_end].as_ptr() as *const f32;
                        std::slice::from_raw_parts(ptr, slice.num_features * self.hidden_size)
                    };
                    let view = ArrayView2::from_shape((slice.num_features, self.hidden_size), data)
                        .unwrap();
                    if let Some(scores) = gate_gemv_gpu(&view, &x.view(), backend) {
                        return Some(scores);
                    }
                }
            }
        }
        // f16 mmap: zero-copy pass of raw f16 bytes to Metal's f16_gemv
        // shader, skipping the f16→f32 decode cache entirely. On 31B with
        // an ~18 K × 5376 gate matrix (387 MB f32, 194 MB f16) halving
        // the memory bandwidth is the difference between hitting the
        // CPU-BLAS ceiling and going faster on Metal.
        if self.gate_mmap_dtype == crate::config::dtype::StorageDtype::F16 && x.shape()[0] == 1 {
            let slice = self.gate_mmap_slices.get(layer)?;
            if slice.num_features == 0 {
                return None;
            }
            let mmap = self.gate_mmap_bytes.as_ref()?;
            let byte_offset = slice.float_offset * 2;
            let byte_end = byte_offset + slice.num_features * self.hidden_size * 2;
            if byte_end <= mmap.len() {
                let raw = &mmap[byte_offset..byte_end];
                let x_row = x.row(0);
                if let Some(x_slice) = x_row.as_slice() {
                    if let Some(scores) =
                        backend.f16_gemv_force(raw, x_slice, slice.num_features, self.hidden_size)
                    {
                        return Array2::from_shape_vec((slice.num_features, 1), scores).ok();
                    }
                }
            }
        }
        None
    }

    /// Zero-copy batch gate scores for the f32 mmap — returns [features, seq].
    fn gate_scores_2d_fast(&self, layer: usize, x: &Array2<f32>) -> Option<Array2<f32>> {
        // An edited layer lives on the heap; the mmap still has the old rows.
        if matches!(self.gate_vectors.get(layer), Some(Some(_))) {
            return None;
        }
        // f32 mmap
        if self.gate_mmap_dtype == crate::config::dtype::StorageDtype::F32 {
            if let Some(ref mmap) = self.gate_mmap_bytes {
                if let Some(slice) = self.gate_mmap_slices.get(layer) {
                    if slice.num_features == 0 {
                        return None;
                    }
                    let byte_offset = slice.float_offset * 4;
                    let byte_end = byte_offset + slice.num_features * self.hidden_size * 4;
                    if byte_end > mmap.len() {
                        return None;
                    }
                    let data = unsafe {
                        let ptr = mmap[byte_offset..byte_end].as_ptr() as *const f32;
                        std::slice::from_raw_parts(ptr, slice.num_features * self.hidden_size)
                    };
                    let view = ArrayView2::from_shape((slice.num_features, self.hidden_size), data)
                        .unwrap();
                    return Some(gate_matmul(&view, &x.view()));
                }
            }
        }
        None
    }

    /// Adaptive gate KNN — automatically picks the fastest path per layer.
    ///
    /// Dispatch order:
    /// 1. Pinned Q4 → backend.q4_matvec (pre-loaded, no page faults)
    /// 2. Mmap Q4 → backend.q4_matvec (paged on demand)
    /// 3. f32 mmap/heap → BLAS brute-force (fallback)
    ///
    /// The residency manager tracks which layers are pinned.
    /// More memory budget → more pinned layers → faster walk.
    pub fn gate_knn_adaptive(
        &self,
        layer: usize,
        residual: &Array1<f32>,
        top_k: usize,
        residency: &mut super::residency::ResidencyManager,
        backend: &dyn infer_compute::ComputeBackend,
    ) -> Vec<(usize, f32)> {
        residency.record_access(layer);

        // 1. Pinned Q4 (fastest — data already in RAM)
        if let Some(q4_data) = residency.pinned_q4(layer) {
            if backend.has_q4() {
                let x = residual.as_slice().unwrap();
                let (q8_x, q8_scales) = infer_compute::cpu::q4::quantize_to_q8(x);
                let num_features = self.num_features(layer);
                if let Some(scores_vec) =
                    backend.q4_matvec(q4_data, &q8_x, &q8_scales, num_features, self.hidden_size)
                {
                    return Self::top_k_from_scores(&Array1::from_vec(scores_vec), top_k);
                }
            }
        }

        // 2. Mmap Q4 (Q4 file loaded but not pinned — OS pages on demand)
        if let Some(hits) = self.gate_knn_q4(layer, residual, top_k, backend) {
            return hits;
        }

        // 3. f32 brute-force (fallback)
        self.gate_knn(layer, residual, top_k)
    }

    /// Gate KNN via Q4 matvec — scored by a ComputeBackend.
    ///
    /// The vindex provides the raw Q4 data. The backend scores it.
    /// Works with any backend: CPU C kernel, Metal GPU, CUDA, WASM.
    ///
    /// Returns None if Q4 gate data isn't loaded or backend doesn't support Q4.
    pub fn gate_knn_q4(
        &self,
        layer: usize,
        residual: &Array1<f32>,
        top_k: usize,
        backend: &dyn infer_compute::ComputeBackend,
    ) -> Option<Vec<(usize, f32)>> {
        if !backend.has_q4() {
            return None;
        }
        let q4_data = self.gate_q4_data(layer)?;
        let slice = self.gate_q4_slices.get(layer)?;
        if slice.num_features == 0 {
            return None;
        }

        let (q8_x, q8_scales) =
            infer_compute::cpu::q4::quantize_to_q8(residual.as_slice().unwrap());
        let scores_vec = backend.q4_matvec(
            q4_data,
            &q8_x,
            &q8_scales,
            slice.num_features,
            self.hidden_size,
        )?;

        let scores = Array1::from_vec(scores_vec);
        Some(Self::top_k_from_scores(&scores, top_k))
    }
}

// ══════════════════════════════════════════════════════════════
// Ternary gate KNN integration tests
//
// End-to-end: build synthetic ternary mmap-backed VectorIndex,
// query via gate_knn, verify correct results. Follows the
// same pattern as the other mmap-backed tests.
// ══════════════════════════════════════════════════════════════

#[cfg(test)]
mod ternary_gate_tests {
    use super::super::core::VectorIndex;
    use super::super::types::GateLayerSlice;
    use crate::config::dtype::{self, StorageDtype};
    use ndarray::Array1;

    /// Build a minimal ternary mmap-backed VectorIndex.
    /// Each layer has `num_features` features over `hidden` dims.
    /// Row i has weight +1 at dim (i % hidden), all others 0.
    fn ternary_mmap_index(num_layers: usize, num_features: usize, hidden: usize) -> VectorIndex {
        let bytes_per_feature = hidden / 4;
        let per_layer_bytes = num_features * bytes_per_feature;
        let total_bytes = per_layer_bytes * num_layers;

        let mut anon = memmap2::MmapMut::map_anon(total_bytes).unwrap();

        let mut slices = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut ternary_vals = vec![0i8; num_features * hidden];
            for i in 0..num_features {
                ternary_vals[i * hidden + (i % hidden)] = 1; // +1 at diagonal
            }
            let packed = dtype::encode_ternary(&ternary_vals);
            let off = l * per_layer_bytes;
            anon[off..off + per_layer_bytes].copy_from_slice(&packed);
            slices.push(GateLayerSlice {
                float_offset: off, // raw byte offset for Ternary
                num_features,
            });
        }

        let mmap = anon.make_read_only().unwrap();
        VectorIndex::new_mmap(
            mmap,
            slices,
            StorageDtype::Ternary,
            None,
            num_layers,
            hidden,
        )
    }

    #[test]
    fn ternary_gate_knn_basic() {
        let idx = ternary_mmap_index(4, 8, 16);
        // Query: 1.0 at dim 0, zeros elsewhere → feature 0 should score highest
        let mut q = Array1::zeros(16);
        q[0] = 1.0;
        let results = idx.gate_knn(0, &q, 3);
        assert!(!results.is_empty());
        assert_eq!(results[0].0, 0); // feature 0 = +1 at dim 0
        assert!((results[0].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ternary_gate_knn_multiple_layers() {
        let idx = ternary_mmap_index(4, 8, 16);
        for layer in 0..4 {
            let mut q = Array1::zeros(16);
            q[3] = 2.5;
            let results = idx.gate_knn(layer, &q, 2);
            assert!(!results.is_empty());
            // Feature 3 has +1 at dim 3 → score = 2.5
            assert_eq!(results[0].0, 3);
            assert!((results[0].1 - 2.5).abs() < 1e-6);
        }
    }

    #[test]
    fn ternary_gate_knn_negative_weights() {
        // Build index with negative ternary values
        let hidden = 8;
        let num_features = 4;
        let bytes_per_feature = hidden / 4;
        let per_layer_bytes = num_features * bytes_per_feature;

        let mut anon = memmap2::MmapMut::map_anon(per_layer_bytes).unwrap();
        // Feature 0: +1 at dim 0
        // Feature 1: -1 at dim 0
        // Feature 2: +1 at dim 0, -1 at dim 1
        // Feature 3: all zeros
        let mut vals = vec![0i8; num_features * hidden];
        vals[0 * hidden + 0] = 1;
        vals[1 * hidden + 0] = -1;
        vals[2 * hidden + 0] = 1;
        vals[2 * hidden + 1] = -1;
        let packed = dtype::encode_ternary(&vals);
        anon[..per_layer_bytes].copy_from_slice(&packed);

        let slices = vec![GateLayerSlice {
            float_offset: 0,
            num_features,
        }];
        let mmap = anon.make_read_only().unwrap();
        let idx = VectorIndex::new_mmap(mmap, slices, StorageDtype::Ternary, None, 1, hidden);

        let mut q = Array1::zeros(hidden);
        q[0] = 3.0;
        q[1] = 1.0;
        let results = idx.gate_knn(0, &q, 4);

        // Feature 0: +3.0, Feature 1: -3.0, Feature 2: 3.0 - 1.0 = 2.0, Feature 3: 0
        // Sorted by abs magnitude: Feature 0 (3.0), Feature 1 (3.0), Feature 2 (2.0), Feature 3 (0)
        assert_eq!(results.len(), 4);
        // Top two both have |score| = 3.0
        let top_features: Vec<usize> = results.iter().take(2).map(|(f, _)| *f).collect();
        assert!(top_features.contains(&0));
        assert!(top_features.contains(&1));
        // Feature 2 should be third with score 2.0
        assert_eq!(results[2].0, 2);
        assert!((results[2].1 - 2.0).abs() < 1e-6);
    }

    #[test]
    fn ternary_encode_decode_roundtrip() {
        let vals: Vec<i8> = vec![0, 1, -1, 0, 1, 1, -1, -1, 0, 0, 1, -1, 1, 0, -1, 1];
        let packed = dtype::encode_ternary(&vals);
        let decoded = dtype::decode_ternary(&packed, vals.len());
        assert_eq!(vals, decoded);
    }
}

#[cfg(test)]
mod gate_scan_tests {
    use super::super::core::VectorIndex;
    use super::super::types::GateLayerSlice;
    use crate::config::dtype::{encode_floats, StorageDtype};
    use ndarray::{Array1, Array2};

    /// One layer of `gates`, stored as `dtype` in a mapped file.
    fn mapped(gates: &Array2<f32>, dtype: StorageDtype) -> VectorIndex {
        let bytes = encode_floats(gates.as_slice().unwrap(), dtype);
        let mut anon = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        anon.copy_from_slice(&bytes);
        let slice = GateLayerSlice {
            float_offset: 0,
            num_features: gates.nrows(),
        };
        let mmap = anon.make_read_only().unwrap();
        VectorIndex::new_mmap(mmap, vec![slice], dtype, None, 1, gates.ncols())
    }

    /// Eighths, which f16 stores exactly, in an order that is not sorted.
    fn gates() -> Array2<f32> {
        Array2::from_shape_fn((50, 37), |(i, j)| ((i * 7 + j * 3) % 41) as f32 / 8.0 - 2.5)
    }

    #[test]
    fn f16_and_f32_scans_match_a_plain_dot_product() {
        let gates = gates();
        let query = Array1::from_shape_fn(37, |j| (j % 5) as f32 - 2.0);
        let expected = gates.dot(&query);
        for dtype in [StorageDtype::F32, StorageDtype::F16] {
            let hits = mapped(&gates, dtype).gate_knn(0, &query, 50);
            assert_eq!(hits.len(), 50);
            for (feature, score) in &hits {
                assert!((score - expected[*feature]).abs() < 1e-3, "{dtype}");
            }
            assert!(hits.windows(2).all(|w| w[0].1.abs() >= w[1].1.abs()));
        }
    }

    #[test]
    fn a_nan_row_does_not_hide_the_others() {
        let mut gates = gates();
        gates[[3, 0]] = f32::NAN;
        let hits = mapped(&gates, StorageDtype::F32).gate_knn(0, &Array1::ones(37), 50);
        assert_eq!(hits.len(), 49);
        assert!(hits.iter().all(|(feature, _)| *feature != 3));
    }

    #[test]
    fn batch_scores_see_an_edited_layer() {
        let mut index = mapped(&gates(), StorageDtype::F32);
        index.set_gate_vector(0, 4, &Array1::from_elem(37, 9.0));
        let batch = index.gate_scores_batch(0, &Array2::ones((1, 37))).unwrap();
        assert_eq!(batch[[0, 4]], 9.0 * 37.0);
    }
}
