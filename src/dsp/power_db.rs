//! `power_to_db(S, ref=np.median, amin=1e-10, top_db=None)`.
//!
//! librosa computes:
//!     log_spec = 10 * log10(max(amin, S)) - 10 * log10(max(amin, ref))
//! with `ref = np.median(S)` (over the whole matrix) when a callable is given.
//!
//! We mirror this element-wise in f64.

const AMIN: f64 = 1e-10;

fn median(values: &[f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        return nth_element(values, n / 2);
    }
    let lo = nth_element(values, n / 2 - 1);
    let hi = nth_element(values, n / 2);
    (lo + hi) * 0.5
}

/// Return the element that would be at index `k` if the slice were sorted.
/// Uses introselect (median-of-three pivot, fallback to heap-select on degenerate input).
fn nth_element(values: &[f64], k: usize) -> f64 {
    let mut v = values.to_vec();
    introselect(&mut v, k);
    v[k]
}

fn introselect(v: &mut [f64], k: usize) {
    let mut lo = 0usize;
    let mut hi = v.len();
    let mut depth = (v.len() as f64).log2().floor() as u32 * 2;
    loop {
        let len = hi - lo;
        if len <= 1 {
            return;
        }
        if depth == 0 {
            heap_select(v, lo, hi, k);
            return;
        }
        depth -= 1;
        let p = partition(v, lo, hi);
        if k < p {
            hi = p;
        } else if k > p {
            lo = p + 1;
        } else {
            return;
        }
    }
}

/// Median-of-three partition. Returns the final position of the pivot.
fn partition(v: &mut [f64], lo: usize, hi: usize) -> usize {
    let mid = lo + (hi - lo) / 2;
    // Sort v[lo], v[mid], v[hi-1] so that v[lo] <= v[mid] <= v[hi-1]
    if v[lo] > v[mid] {
        v.swap(lo, mid);
    }
    if v[lo] > v[hi - 1] {
        v.swap(lo, hi - 1);
    }
    if v[mid] > v[hi - 1] {
        v.swap(mid, hi - 1);
    }
    // Place sentinel at hi-1
    v.swap(mid, hi - 1);
    let pivot = v[hi - 1];
    let mut i = lo;
    let mut j = hi - 1;
    loop {
        loop {
            i += 1;
            if v[i] >= pivot {
                break;
            }
        }
        loop {
            j -= 1;
            if v[j] <= pivot {
                break;
            }
        }
        if i < j {
            v.swap(i, j);
        } else {
            break;
        }
    }
    v.swap(i, hi - 1);
    i
}

/// Heap-select for degenerate cases (fallback when introselect depth runs out).
fn heap_select(v: &mut [f64], lo: usize, hi: usize, k: usize) {
    // Build max-heap on v[lo..hi], then extract k-lo+1 times
    let n = hi - lo;
    fn sift_down(v: &mut [f64], lo: usize, root: usize, len: usize) {
        let mut r = root;
        loop {
            let child = 2 * r + 1;
            if child >= len {
                break;
            }
            let mut largest = child;
            if child + 1 < len && v[lo + child + 1] > v[lo + child] {
                largest = child + 1;
            }
            if v[lo + r] >= v[lo + largest] {
                break;
            }
            v.swap(lo + r, lo + largest);
            r = largest;
        }
    }
    for i in (0..n / 2).rev() {
        sift_down(v, lo, i, n);
    }
    let target = k - lo;
    for i in 0..=target {
        v.swap(lo, hi - 1 - i);
        if i < target {
            sift_down(v, lo, 0, n - 1 - i);
        }
    }
}

/// In-place convert a power matrix to dB relative to its median.
pub fn power_to_db_ref_median(db: &mut [f64]) {
    let ref_value = median(db);
    let log_ref = 10.0 * (ref_value.max(AMIN)).log10();
    for v in db.iter_mut() {
        let p = (*v).max(AMIN);
        *v = 10.0 * p.log10() - log_ref;
    }
}

/// In-place convert a power matrix to dB with `ref=1.0` and `top_db=80.0`
/// (librosa `power_to_db` defaults).
///
/// Mirrors librosa `power_to_db(S)` with default arguments:
///     db = 10 * log10(max(amin, S))
///     db = db.clip(lower = db.max() - top_db)
pub fn power_to_db_ref_peak(db: &mut [f64]) {
    const TOP_DB: f64 = 80.0;
    // Single pass: compute log10 and track max simultaneously.
    let mut mx = f64::NEG_INFINITY;
    for v in db.iter_mut() {
        let p = (*v).max(AMIN);
        let db_val = 10.0 * p.log10();
        *v = db_val;
        if db_val > mx {
            mx = db_val;
        }
    }
    let floor = mx - TOP_DB;
    for v in db.iter_mut() {
        *v = (*v).max(floor);
    }
}
