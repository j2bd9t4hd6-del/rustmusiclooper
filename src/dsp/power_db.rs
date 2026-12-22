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
        let mut v = values.to_vec();
        let (_, pivot, _) = v.select_nth_unstable_by(n / 2, |a, b| a.partial_cmp(b).unwrap());
        *pivot
    } else {
        let mut v = values.to_vec();
        let (_, pivot, _) = v.select_nth_unstable_by(n / 2 - 1, |a, b| a.partial_cmp(b).unwrap());
        let lo = *pivot;
        let (_, pivot2, _) = v.select_nth_unstable_by(n / 2, |a, b| a.partial_cmp(b).unwrap());
        (lo + *pivot2) * 0.5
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
