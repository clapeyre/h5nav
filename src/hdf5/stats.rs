use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use hdf5::types::{FloatSize, IntSize, TypeDescriptor};
use hdf5::{Dataset, Hyperslab, Selection, SliceOrIndex};

use super::{H5Handle, HistogramResult, StatsResult, classify_dataset_type};

const MAX_CHUNK_ELEMENTS: usize = 1_000_000;

#[derive(Default)]
struct Welford {
    valid_count: usize,
    nan_count: usize,
    inf_count: usize,
    min: f64,
    max: f64,
    mean: f64,
    m2: f64,
}

impl Welford {
    fn push(&mut self, v: f64) {
        if v.is_nan() {
            self.nan_count += 1;
            return;
        }
        if v.is_infinite() {
            self.inf_count += 1;
            return;
        }
        if self.valid_count == 0 {
            self.min = v;
            self.max = v;
        } else {
            if v < self.min {
                self.min = v;
            }
            if v > self.max {
                self.max = v;
            }
        }
        self.valid_count += 1;
        let delta = v - self.mean;
        self.mean += delta / self.valid_count as f64;
        let delta2 = v - self.mean;
        self.m2 += delta * delta2;
    }

    fn into_result(
        self,
        path: &str,
        dtype: String,
        shape: Vec<usize>,
        total: usize,
    ) -> StatsResult {
        if self.valid_count == 0 {
            return StatsResult {
                path: path.to_string(),
                dtype,
                shape,
                count: total,
                valid_count: 0,
                nan_count: self.nan_count,
                inf_count: self.inf_count,
                min: None,
                max: None,
                mean: None,
                std: None,
                std2: None,
            };
        }
        // Population std (ddof=0) to match NumPy's np.std() used in h5nav v0.1.
        let std = (self.m2 / self.valid_count as f64).max(0.0).sqrt();
        StatsResult {
            path: path.to_string(),
            dtype,
            shape,
            count: total,
            valid_count: self.valid_count,
            nan_count: self.nan_count,
            inf_count: self.inf_count,
            min: Some(self.min),
            max: Some(self.max),
            mean: Some(self.mean),
            std: Some(std),
            std2: Some(std * 2.0),
        }
    }
}

/// Iterate over numeric values of `ds` in bounded chunks along axis 0, invoking `f` for each value.
/// Returns `Ok(false)` if cancelled via `cancel`.
pub fn visit_numeric_chunks<F>(ds: &Dataset, cancel: &AtomicBool, mut f: F) -> Result<bool>
where
    F: FnMut(f64),
{
    let shape = ds.shape();
    let total: usize = if shape.is_empty() {
        1
    } else {
        shape.iter().copied().product()
    };
    if total == 0 {
        return Ok(true);
    }

    let dt = ds.dtype()?;
    let desc = dt.to_descriptor()?;

    if shape.is_empty() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let val = read_scalar_as_f64(ds, &desc)?;
        f(val);
        return Ok(true);
    }

    let outer = shape[0];
    let stride_elems: usize = shape[1..].iter().copied().product::<usize>().max(1);
    let rows_per_chunk = (MAX_CHUNK_ELEMENTS / stride_elems).max(1).min(outer);

    let mut start = 0usize;
    while start < outer {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let count = (outer - start).min(rows_per_chunk);
        let mut sel: Vec<SliceOrIndex> = Vec::with_capacity(shape.len());
        sel.push(SliceOrIndex::SliceCount {
            start,
            step: 1,
            count,
            block: 1,
        });
        for &dim in &shape[1..] {
            sel.push(SliceOrIndex::SliceCount {
                start: 0,
                step: 1,
                count: dim,
                block: 1,
            });
        }
        let selection = Selection::Hyperslab(Hyperslab::from(sel));
        read_chunk_as_f64(ds, &desc, selection, &mut f)?;
        start += count;
    }

    Ok(true)
}

fn read_scalar_as_f64(ds: &Dataset, desc: &TypeDescriptor) -> Result<f64> {
    let val = match desc {
        TypeDescriptor::Integer(IntSize::U1) => ds.read_scalar::<i8>()? as f64,
        TypeDescriptor::Integer(IntSize::U2) => ds.read_scalar::<i16>()? as f64,
        TypeDescriptor::Integer(IntSize::U4) => ds.read_scalar::<i32>()? as f64,
        TypeDescriptor::Integer(IntSize::U8) => ds.read_scalar::<i64>()? as f64,
        TypeDescriptor::Unsigned(IntSize::U1) => ds.read_scalar::<u8>()? as f64,
        TypeDescriptor::Unsigned(IntSize::U2) => ds.read_scalar::<u16>()? as f64,
        TypeDescriptor::Unsigned(IntSize::U4) => ds.read_scalar::<u32>()? as f64,
        TypeDescriptor::Unsigned(IntSize::U8) => ds.read_scalar::<u64>()? as f64,
        TypeDescriptor::Float(FloatSize::U4) => ds.read_scalar::<f32>()? as f64,
        TypeDescriptor::Float(FloatSize::U8) => ds.read_scalar::<f64>()?,
        TypeDescriptor::Boolean => {
            if ds.read_scalar::<bool>()? {
                1.0
            } else {
                0.0
            }
        }
        _ => bail!("Statistics do not apply to non-numeric dataset type '{desc}'"),
    };
    Ok(val)
}

fn read_chunk_as_f64<F: FnMut(f64)>(
    ds: &Dataset,
    desc: &TypeDescriptor,
    selection: Selection,
    f: &mut F,
) -> Result<()> {
    macro_rules! read_typed {
        ($t:ty, $conv:expr) => {{
            let arr = ds
                .as_reader()
                .read_slice::<$t, _, ndarray::IxDyn>(selection)?;
            for v in arr.iter() {
                f($conv(*v));
            }
        }};
    }
    match desc {
        TypeDescriptor::Integer(IntSize::U1) => read_typed!(i8, |v: i8| v as f64),
        TypeDescriptor::Integer(IntSize::U2) => read_typed!(i16, |v: i16| v as f64),
        TypeDescriptor::Integer(IntSize::U4) => read_typed!(i32, |v: i32| v as f64),
        TypeDescriptor::Integer(IntSize::U8) => read_typed!(i64, |v: i64| v as f64),
        TypeDescriptor::Unsigned(IntSize::U1) => read_typed!(u8, |v: u8| v as f64),
        TypeDescriptor::Unsigned(IntSize::U2) => read_typed!(u16, |v: u16| v as f64),
        TypeDescriptor::Unsigned(IntSize::U4) => read_typed!(u32, |v: u32| v as f64),
        TypeDescriptor::Unsigned(IntSize::U8) => read_typed!(u64, |v: u64| v as f64),
        TypeDescriptor::Float(FloatSize::U4) => read_typed!(f32, |v: f32| v as f64),
        TypeDescriptor::Float(FloatSize::U8) => read_typed!(f64, |v: f64| v),
        TypeDescriptor::Boolean => read_typed!(bool, |v: bool| if v { 1.0 } else { 0.0 }),
        _ => bail!("Statistics do not apply to non-numeric dataset type '{desc}'"),
    }
    Ok(())
}

pub fn compute_stats(
    handle: &H5Handle,
    path: &str,
    cancel: &AtomicBool,
) -> Result<Option<StatsResult>> {
    let ds = handle.open_dataset_exact(path)?;
    let (dtype_label, _, is_numeric, _, _) = classify_dataset_type(&ds);
    if !is_numeric {
        bail!("Statistics do not apply to dataset type '{dtype_label}'");
    }
    let shape = ds.shape();
    let total = if shape.is_empty() {
        1
    } else {
        shape.iter().copied().product()
    };

    let mut welford = Welford::default();
    let finished = visit_numeric_chunks(&ds, cancel, |v| welford.push(v))?;
    if !finished {
        return Ok(None);
    }
    Ok(Some(welford.into_result(path, dtype_label, shape, total)))
}

pub fn compute_stats_and_histogram(
    handle: &H5Handle,
    path: &str,
    bins: usize,
    cancel: &AtomicBool,
) -> Result<Option<(StatsResult, Option<HistogramResult>)>> {
    let Some(stats) = compute_stats(handle, path, cancel)? else {
        return Ok(None);
    };
    let hist = match (stats.min, stats.max) {
        (Some(min), Some(max)) if stats.valid_count > 0 => {
            let Some(h) =
                compute_histogram_with_range(handle, path, min, max, bins.max(1), cancel)?
            else {
                return Ok(None);
            };
            Some(h)
        }
        _ => None,
    };
    Ok(Some((stats, hist)))
}

pub fn compute_histogram(
    handle: &H5Handle,
    path: &str,
    bins: usize,
    cancel: &AtomicBool,
) -> Result<Option<HistogramResult>> {
    let Some(stats) = compute_stats(handle, path, cancel)? else {
        return Ok(None);
    };
    let (Some(min), Some(max)) = (stats.min, stats.max) else {
        bail!("Dataset has no finite values for histogram");
    };
    compute_histogram_with_range(handle, path, min, max, bins.max(1), cancel)
}

pub fn compute_histogram_with_range(
    handle: &H5Handle,
    path: &str,
    min: f64,
    max: f64,
    bins: usize,
    cancel: &AtomicBool,
) -> Result<Option<HistogramResult>> {
    let ds = handle.open_dataset_exact(path)?;
    let bins = bins.max(1);

    // Match NumPy's degenerate range handling when min == max.
    let (lo, hi) = if (max - min).abs() == 0.0 {
        (min - 0.5, max + 0.5)
    } else {
        (min, max)
    };
    let span = hi - lo;
    let edges: Vec<f64> = (0..=bins)
        .map(|i| lo + span * (i as f64) / (bins as f64))
        .collect();
    let mut counts = vec![0u64; bins];
    let mut total = 0u64;

    let finished = visit_numeric_chunks(&ds, cancel, |v| {
        if !v.is_finite() {
            return;
        }
        if v < lo || v > hi {
            return;
        }
        let idx = if v == hi {
            bins - 1
        } else {
            (((v - lo) / span) * (bins as f64)).floor() as usize
        };
        let clamped = idx.min(bins - 1);
        counts[clamped] += 1;
        total += 1;
    })?;
    if !finished {
        return Ok(None);
    }

    Ok(Some(HistogramResult {
        path: path.to_string(),
        min,
        max,
        edges,
        counts,
        total,
    }))
}
