//! Pass-2 spectrogram masking.
//!
//! Follows MATLAB `computeTFPeaks.m:maskSpectrogram`:
//!
//! 1. For each pass-2 time column, find the nearest pass-1 column and
//!    look up its label vector.
//! 2. Keep spect2[f,t] wherever the pass-1 label is > 0, and zero elsewhere.
//! 3. Zero each region's contour, MATLAB's `spect_masked(border_inds) = 0`.
//!    `border_inds` are the `trimmed_borders` of `trimWshedRegions.m`:
//!    the 8-connected outer boundary that `bwtraceboundary` walks from the
//!    region's first pixel. A region pixel that touches the outside only
//!    at a corner is not on that walk and is kept.

use ndarray::{Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis};
use std::collections::HashSet;

use crate::baseline::nearest_indices;
use crate::extract_pipeline::moore_trace;
use crate::parallel::*;

/// Width, in columns, of the blocks that are scanned on separate threads
/// for the first pixel of each label.
const FIRST_PIXEL_BLOCK_COLS: usize = 256;

/// Number of region contours traced per parallel batch. The walks of one
/// batch are held in memory until they are marked, so the batch size
/// bounds that memory.
const CONTOUR_TRACE_BATCH: usize = 16_384;

/// First pixel `(row, col)` of each label in column-major order (down each
/// column, columns left to right), as `(label, pixel)` pairs in the order
/// the labels first appear.
///
/// The image is cut into column blocks and each block is scanned on its
/// own thread. A label's first pixel lies in the leftmost block that holds
/// the label, so the blocks are merged left to right and a label keeps the
/// pixel from the first block that reports it.
fn first_pixel_of_each_label(labels: ArrayView2<i64>) -> Vec<(i64, (usize, usize))> {
    let (n_rows, n_cols) = labels.dim();
    let n_blocks = n_cols.div_ceil(FIRST_PIXEL_BLOCK_COLS);

    let per_block: Vec<Vec<(i64, (usize, usize))>> = (0..n_blocks)
        .into_par_iter()
        .map(|block| {
            let col_start = block * FIRST_PIXEL_BLOCK_COLS;
            let col_end = (col_start + FIRST_PIXEL_BLOCK_COLS).min(n_cols);
            let mut seen_in_block: HashSet<i64> = HashSet::new();
            let mut first_in_block: Vec<(i64, (usize, usize))> = Vec::new();
            for c in col_start..col_end {
                for r in 0..n_rows {
                    let label = labels[[r, c]];
                    if label > 0 && seen_in_block.insert(label) {
                        first_in_block.push((label, (r, c)));
                    }
                }
            }
            first_in_block
        })
        .collect();

    let mut seen: HashSet<i64> = HashSet::new();
    let mut first_pixels: Vec<(i64, (usize, usize))> = Vec::new();
    for first_in_block in per_block {
        for (label, pixel) in first_in_block {
            if seen.insert(label) {
                first_pixels.push((label, pixel));
            }
        }
    }
    first_pixels
}

/// Contour pixels of every labeled region, on the label image's own grid.
///
/// For each label the walk starts at the region's first pixel in
/// column-major order (top of its leftmost column), as `trimWshedRegions.m`
/// seeds `bwtraceboundary(cc_mask, seed, 'N', 8)`, and follows the
/// 8-connected outer boundary all the way around. Every pixel the walk
/// visits is marked.
fn region_contour_mask(labels: ArrayView2<i64>) -> Array2<bool> {
    let (n_rows, n_cols) = labels.dim();

    // First pixel of each label, scanning down each column, left to right.
    let first_pixels = first_pixel_of_each_label(labels);

    // Each walk reads the label image only, so the walks of a batch run on
    // separate threads. Marking sets pixels to true and nothing else, so
    // the result does not depend on the order of the walks.
    let mut on_contour = Array2::<bool>::from_elem((n_rows, n_cols), false);
    for batch in first_pixels.chunks(CONTOUR_TRACE_BATCH) {
        let walks: Vec<Vec<(usize, usize)>> = batch
            .par_iter()
            .map(|&(label, (start_r, start_c))| moore_trace(labels, label, start_r, start_c))
            .collect();
        for walk in walks {
            for (r, c) in walk {
                on_contour[[r, c]] = true;
            }
        }
    }
    on_contour
}

/// Build the pass-2 masked spectrogram (see module doc).
///
/// `spect_2s` (F, T2) with column times `stimes_2s` is the pass-2
/// spectrogram. `labels_1s` (F, T1) with column times `stimes_1s` is the
/// pass-1 region label image (0 = no region). Returns an (F, T2) array
/// that is zero outside regions and on region contours.
pub fn mask_spectrogram(
    spect_2s: ArrayView2<f64>,
    stimes_2s: ArrayView1<f64>,
    labels_1s: ArrayView2<i64>,
    stimes_1s: ArrayView1<f64>,
) -> Result<Array2<f64>, String> {
    let (f_count, t_count_2) = spect_2s.dim();
    if labels_1s.nrows() != f_count {
        return Err(format!(
            "labels_1s.nrows {} != spect_2s.nrows {}",
            labels_1s.nrows(),
            f_count
        ));
    }
    if stimes_2s.len() != t_count_2 {
        return Err(format!(
            "stimes_2s.len {} != spect_2s.ncols {}",
            stimes_2s.len(),
            t_count_2
        ));
    }
    if stimes_1s.len() != labels_1s.ncols() {
        return Err(format!(
            "stimes_1s.len {} != labels_1s.ncols {}",
            stimes_1s.len(),
            labels_1s.ncols()
        ));
    }

    // Map each pass-2 column to the nearest pass-1 column. A pass-2 time
    // exactly halfway between two pass-1 times takes the later column.
    let nearest = nearest_indices(stimes_2s, stimes_1s);

    // Region contours are traced on the pass-1 grid, where the regions
    // were found, and carried to the pass-2 grid with the labels. MATLAB
    // does the same: borders are pass-1 pixel indices shifted in time.
    let on_contour_1s = region_contour_mask(labels_1s);

    // Keep a pass-2 pixel when its pass-1 pixel is inside a region and
    // not on that region's contour. Each frequency row is filled on its
    // own, so the rows are spread over threads.
    let mut masked = Array2::<f64>::zeros((f_count, t_count_2));
    let masked_rows: Vec<ArrayViewMut1<f64>> = masked.axis_iter_mut(Axis(0)).collect();
    masked_rows
        .into_par_iter()
        .enumerate()
        .for_each(|(f, mut masked_row)| {
            for t in 0..t_count_2 {
                let pass1_col = nearest[t];
                let in_region = labels_1s[[f, pass1_col]] > 0;
                if in_region && !on_contour_1s[[f, pass1_col]] {
                    masked_row[t] = spect_2s[[f, t]];
                }
            }
        });

    Ok(masked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn mask_interior_keeps_strict_interior() {
        // 3x3 region of label 1 surrounded by 0.
        // Inner perimeter = the 8 outer pixels of the 3x3. Only the center
        // survives.
        let labels = array![
            [0i64, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ];
        let spect = array![
            [1.0f64, 2.0, 3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0, 9.0, 10.0],
            [11.0, 12.0, 13.0, 14.0, 15.0],
            [16.0, 17.0, 18.0, 19.0, 20.0],
            [21.0, 22.0, 23.0, 24.0, 25.0],
        ];
        let stimes = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let masked = mask_spectrogram(spect.view(), stimes.view(), labels.view(), stimes.view())
            .unwrap();
        // Only the center pixel (2,2) should be non-zero.
        let mut kept: Vec<(usize, usize)> = Vec::new();
        for r in 0..masked.nrows() {
            for c in 0..masked.ncols() {
                if masked[[r, c]] != 0.0 {
                    kept.push((r, c));
                }
            }
        }
        assert_eq!(kept, vec![(2, 2)]);
        assert_eq!(masked[[2, 2]], 13.0);
    }

    #[test]
    fn a_pixel_touching_outside_only_at_a_corner_is_kept() {
        // The region's top-right corner is cut off, so pixel (2,3) has the
        // outside pixel (1,4) as a diagonal neighbor and region pixels on
        // all four sides. The contour walk goes (1,3) -> (2,4) and steps
        // past it, as MATLAB's bwtraceboundary does, so it is kept.
        let labels = array![
            [0i64, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ];
        let spect = Array2::<f64>::from_elem((6, 6), 7.0);
        let stimes = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let masked = mask_spectrogram(spect.view(), stimes.view(), labels.view(), stimes.view())
            .unwrap();
        let mut kept: Vec<(usize, usize)> = Vec::new();
        for r in 0..6 {
            for c in 0..6 {
                if masked[[r, c]] != 0.0 {
                    kept.push((r, c));
                }
            }
        }
        assert_eq!(kept, vec![(2, 2), (2, 3), (3, 2), (3, 3)]);
    }

    #[test]
    fn touching_regions_each_lose_their_own_contour() {
        // Two regions side by side with no gap. Each contour is traced on
        // its own region, so both facing columns are zeroed and only the
        // two interior pixels survive.
        let labels = array![
            [1i64, 1, 1, 2, 2, 2],
            [1, 1, 1, 2, 2, 2],
            [1, 1, 1, 2, 2, 2],
        ];
        let spect = Array2::<f64>::from_elem((3, 6), 5.0);
        let stimes = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let masked = mask_spectrogram(spect.view(), stimes.view(), labels.view(), stimes.view())
            .unwrap();
        let mut kept: Vec<(usize, usize)> = Vec::new();
        for r in 0..3 {
            for c in 0..6 {
                if masked[[r, c]] != 0.0 {
                    kept.push((r, c));
                }
            }
        }
        assert_eq!(kept, vec![(1, 1), (1, 4)]);
    }

    #[test]
    fn nearest_mapping_different_stimes() {
        // 2×2 label at time 1. Pass-2 stimes land at 0.5 and 1.5 (tie → right).
        let labels = array![[1i64, 2], [1, 2]];
        let stimes_1s = array![1.0, 2.0];
        let spect_2s = array![[10.0f64, 20.0, 30.0], [40.0, 50.0, 60.0]];
        let stimes_2s = array![0.5, 1.5, 2.0];
        let masked = mask_spectrogram(
            spect_2s.view(),
            stimes_2s.view(),
            labels.view(),
            stimes_1s.view(),
        )
        .unwrap();
        assert_eq!(masked.dim(), (2, 3));
    }

    // ---- comparison with a plain single-thread version ----

    /// Single-thread mask, written the plain way: one scan down every
    /// column for the first pixel of each label, one walk per label, one
    /// pass over the pass-2 pixels.
    fn mask_spectrogram_plain(
        spect_2s: ArrayView2<f64>,
        stimes_2s: ArrayView1<f64>,
        labels_1s: ArrayView2<i64>,
        stimes_1s: ArrayView1<f64>,
    ) -> Array2<f64> {
        let (n_rows, n_cols_1) = labels_1s.dim();
        let mut first_pixel: std::collections::HashMap<i64, (usize, usize)> =
            std::collections::HashMap::new();
        for c in 0..n_cols_1 {
            for r in 0..n_rows {
                let label = labels_1s[[r, c]];
                if label > 0 && !first_pixel.contains_key(&label) {
                    first_pixel.insert(label, (r, c));
                }
            }
        }
        let mut on_contour = Array2::<bool>::from_elem((n_rows, n_cols_1), false);
        for (&label, &(start_r, start_c)) in first_pixel.iter() {
            for (r, c) in moore_trace(labels_1s, label, start_r, start_c) {
                on_contour[[r, c]] = true;
            }
        }
        let nearest = nearest_indices(stimes_2s, stimes_1s);
        let n_cols_2 = spect_2s.ncols();
        let mut masked = Array2::<f64>::zeros((n_rows, n_cols_2));
        for t in 0..n_cols_2 {
            let pass1_col = nearest[t];
            for f in 0..n_rows {
                if labels_1s[[f, pass1_col]] > 0 && !on_contour[[f, pass1_col]] {
                    masked[[f, t]] = spect_2s[[f, t]];
                }
            }
        }
        masked
    }

    fn next_pseudo_random(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    /// Label image of random rectangles. Later rectangles overwrite earlier
    /// ones, which leaves regions of every shape, some in several pieces.
    /// Label ids are spread out so they are not 1..n.
    fn random_label_image(n_rows: usize, n_cols: usize, n_rectangles: usize, seed: u64) -> Array2<i64> {
        let mut state = seed;
        let mut labels = Array2::<i64>::zeros((n_rows, n_cols));
        if n_rows == 0 || n_cols == 0 {
            return labels;
        }
        for rectangle in 0..n_rectangles {
            let height = 1 + (next_pseudo_random(&mut state) as usize) % n_rows.min(9);
            let width = 1 + (next_pseudo_random(&mut state) as usize) % n_cols.min(40);
            let top = (next_pseudo_random(&mut state) as usize) % (n_rows - height + 1);
            let left = (next_pseudo_random(&mut state) as usize) % (n_cols - width + 1);
            let label = 5 + 7 * rectangle as i64;
            for r in top..top + height {
                for c in left..left + width {
                    labels[[r, c]] = label;
                }
            }
        }
        labels
    }

    fn check_mask_case(n_rows: usize, n_cols_1: usize, n_cols_2: usize, n_rectangles: usize, seed: u64) {
        let labels = random_label_image(n_rows, n_cols_1, n_rectangles, seed);
        let mut state = seed ^ 0x5555;
        let mut spect = Array2::<f64>::zeros((n_rows, n_cols_2));
        for v in spect.iter_mut() {
            *v = 1.0 + (next_pseudo_random(&mut state) % 1000) as f64 / 3.0;
        }
        // Pass-1 columns one second apart. Pass-2 columns cover the same
        // span with their own spacing, so they do not line up one to one.
        let stimes_1: ndarray::Array1<f64> = (0..n_cols_1).map(|i| i as f64).collect();
        let span = (n_cols_1.max(1) - 1) as f64;
        let stimes_2: ndarray::Array1<f64> = (0..n_cols_2)
            .map(|i| if n_cols_2 > 1 { span * i as f64 / (n_cols_2 - 1) as f64 } else { 0.0 })
            .collect();

        let expected = mask_spectrogram_plain(spect.view(), stimes_2.view(), labels.view(), stimes_1.view());
        let masked = mask_spectrogram(spect.view(), stimes_2.view(), labels.view(), stimes_1.view()).unwrap();
        assert_eq!(masked.dim(), expected.dim());
        for (i, (a, b)) in masked.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {} differs: {} vs {}", i, a, b);
        }

        // The first pixel of each label is the one the plain column scan finds.
        let mut plain_first: std::collections::HashMap<i64, (usize, usize)> = std::collections::HashMap::new();
        for c in 0..n_cols_1 {
            for r in 0..n_rows {
                let label = labels[[r, c]];
                if label > 0 && !plain_first.contains_key(&label) {
                    plain_first.insert(label, (r, c));
                }
            }
        }
        let found = first_pixel_of_each_label(labels.view());
        assert_eq!(found.len(), plain_first.len());
        for (label, pixel) in found {
            assert_eq!(plain_first.get(&label), Some(&pixel), "first pixel of label {}", label);
        }
    }

    #[test]
    fn mask_matches_plain_version() {
        // Narrower than one column block, exactly one block, and several
        // blocks with a last one narrower than the others.
        check_mask_case(12, 40, 40, 15, 1);
        check_mask_case(12, FIRST_PIXEL_BLOCK_COLS, 300, 60, 2);
        check_mask_case(20, 3 * FIRST_PIXEL_BLOCK_COLS + 17, 2 * FIRST_PIXEL_BLOCK_COLS + 5, 400, 3);
        // More pass-2 columns than pass-1 columns.
        check_mask_case(9, 2 * FIRST_PIXEL_BLOCK_COLS + 1, 5 * FIRST_PIXEL_BLOCK_COLS, 200, 4);
        // One row, one pass-1 column, and one pass-2 column.
        check_mask_case(1, 600, 600, 50, 5);
        check_mask_case(15, 1, 30, 3, 6);
        check_mask_case(15, 700, 1, 100, 7);
    }

    #[test]
    fn mask_with_no_regions_is_all_zero() {
        check_mask_case(10, 2 * FIRST_PIXEL_BLOCK_COLS + 3, 500, 0, 8);
    }

    #[test]
    fn mask_regions_across_block_edges() {
        // Rectangles as wide as two column blocks, so most regions cross a
        // block edge and one label is seen by several blocks.
        let n_rows = 16;
        let n_cols = 6 * FIRST_PIXEL_BLOCK_COLS;
        let mut labels = Array2::<i64>::zeros((n_rows, n_cols));
        let mut label = 1;
        let mut left = 100;
        while left + 2 * FIRST_PIXEL_BLOCK_COLS < n_cols {
            let top = (label as usize * 3) % (n_rows - 5);
            for r in top..top + 5 {
                for c in left..left + 2 * FIRST_PIXEL_BLOCK_COLS {
                    labels[[r, c]] = label;
                }
            }
            label += 1;
            left += FIRST_PIXEL_BLOCK_COLS + 31;
        }
        let spect = Array2::<f64>::from_elem((n_rows, n_cols), 2.5);
        let stimes: ndarray::Array1<f64> = (0..n_cols).map(|i| i as f64).collect();
        let expected = mask_spectrogram_plain(spect.view(), stimes.view(), labels.view(), stimes.view());
        let masked = mask_spectrogram(spect.view(), stimes.view(), labels.view(), stimes.view()).unwrap();
        assert_eq!(masked, expected);
    }
}
