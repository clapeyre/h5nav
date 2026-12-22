use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};
use hdf5::types::{FloatSize, IntSize, TypeDescriptor};
use hdf5::{Dataset, Hyperslab, Selection, SliceOrIndex};
use npyz::WriterBuilder;

use crate::format::{format_shape, sanitize_filename};
use crate::hdf5::{H5Handle, classify_dataset_type, preview};

const EXPORT_CHUNK_ELEMENTS: usize = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    Npy,
    Txt,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Npy => "npy",
            ExportFormat::Txt => "txt",
        }
    }
}

pub fn default_export_name(dataset_path: &str, format: ExportFormat) -> String {
    let base = dataset_path.rsplit('/').next().unwrap_or("dataset");
    format!("{}.{}", sanitize_filename(base), format.extension())
}

pub fn export_dataset(
    handle: &H5Handle,
    dataset_path: &str,
    out_path: &Path,
    format: ExportFormat,
) -> Result<()> {
    match format {
        ExportFormat::Npy => dump_npy(handle, dataset_path, out_path),
        ExportFormat::Txt => dump_txt(handle, dataset_path, out_path),
    }
}

/// Stream a numeric or boolean HDF5 dataset into a NumPy `.npy` file loadable with `np.load()`.
pub fn dump_npy(handle: &H5Handle, dataset_path: &str, out_path: &Path) -> Result<()> {
    let ds = handle.open_dataset_exact(dataset_path)?;
    let dt = ds.dtype()?;
    let desc = dt.to_descriptor()?;
    let shape_u64: Vec<u64> = ds.shape().into_iter().map(|d| d as u64).collect();

    let file = File::create(out_path)
        .with_context(|| format!("Failed to create '{}'", out_path.display()))?;
    let writer = BufWriter::new(file);

    macro_rules! stream_npy {
        ($t:ty) => {{
            let mut npy_writer = npyz::WriteOptions::new()
                .default_dtype()
                .shape(&shape_u64)
                .writer(writer)
                .begin_nd()
                .with_context(|| {
                    format!(
                        "Failed to initialize .npy header for '{}'",
                        out_path.display()
                    )
                })?;
            let shape = ds.shape();
            if shape.is_empty() {
                let v = ds.read_scalar::<$t>()?;
                npy_writer.push(&v)?;
            } else {
                let total: usize = shape.iter().copied().product();
                if total > 0 {
                    let outer = shape[0];
                    let stride: usize = shape[1..].iter().copied().product::<usize>().max(1);
                    let rows_per_chunk = (EXPORT_CHUNK_ELEMENTS / stride).max(1).min(outer);
                    let mut start = 0usize;
                    while start < outer {
                        let count = (outer - start).min(rows_per_chunk);
                        let mut sel = Vec::with_capacity(shape.len());
                        sel.push(SliceOrIndex::SliceCount {
                            start,
                            step: 1,
                            count,
                            block: 1,
                        });
                        for &d in &shape[1..] {
                            sel.push(SliceOrIndex::SliceCount {
                                start: 0,
                                step: 1,
                                count: d,
                                block: 1,
                            });
                        }
                        let arr = ds.as_reader().read_slice::<$t, _, ndarray::IxDyn>(
                            Selection::Hyperslab(Hyperslab::from(sel)),
                        )?;
                        for v in arr.iter() {
                            npy_writer.push(v)?;
                        }
                        start += count;
                    }
                }
            }
            npy_writer.finish()?;
        }};
    }

    match desc {
        TypeDescriptor::Integer(IntSize::U1) => stream_npy!(i8),
        TypeDescriptor::Integer(IntSize::U2) => stream_npy!(i16),
        TypeDescriptor::Integer(IntSize::U4) => stream_npy!(i32),
        TypeDescriptor::Integer(IntSize::U8) => stream_npy!(i64),
        TypeDescriptor::Unsigned(IntSize::U1) => stream_npy!(u8),
        TypeDescriptor::Unsigned(IntSize::U2) => stream_npy!(u16),
        TypeDescriptor::Unsigned(IntSize::U4) => stream_npy!(u32),
        TypeDescriptor::Unsigned(IntSize::U8) => stream_npy!(u64),
        TypeDescriptor::Float(FloatSize::U4) => stream_npy!(f32),
        TypeDescriptor::Float(FloatSize::U8) => stream_npy!(f64),
        TypeDescriptor::Boolean => stream_npy!(bool),
        _ => bail!(
            ".npy export supports numeric and boolean datasets (got '{desc}' for '{dataset_path}')"
        ),
    }

    Ok(())
}

/// Export a numeric or string HDF5 dataset into a plain text file.
/// 1D/2D numeric arrays are strictly compatible with `numpy.loadtxt()`.
pub fn dump_txt(handle: &H5Handle, dataset_path: &str, out_path: &Path) -> Result<()> {
    let ds = handle.open_dataset_exact(dataset_path)?;
    let (dtype_label, _, is_numeric, is_string, _) = classify_dataset_type(&ds);
    let shape = ds.shape();
    let file = File::create(out_path)
        .with_context(|| format!("Failed to create '{}'", out_path.display()))?;
    let mut out = BufWriter::new(file);

    if is_string {
        let desc = ds.dtype()?.to_descriptor()?;
        let lines = preview::read_string_dataset_all(&ds, &desc)?;
        for line in lines {
            writeln!(out, "{line}")?;
        }
        out.flush()?;
        return Ok(());
    }

    if !is_numeric {
        bail!(
            ".txt export supports numeric and string datasets (got '{dtype_label}' for '{dataset_path}')"
        );
    }

    match shape.len() {
        0 => {
            let cancel = AtomicBool::new(false);
            let mut val = None;
            crate::hdf5::stats::visit_numeric_chunks(&ds, &cancel, |v| val = Some(v))?;
            if let Some(v) = val {
                writeln!(out, "{v:.18e}")?;
            }
        }
        1 => {
            let cancel = AtomicBool::new(false);
            crate::hdf5::stats::visit_numeric_chunks(&ds, &cancel, |v| {
                let _ = writeln!(out, "{v:.18e}");
            })?;
        }
        2 => {
            let rows = shape[0];
            let cols = shape[1];
            write_2d_numeric_txt(&ds, rows, cols, &mut out)?;
        }
        _ => {
            writeln!(out, "# shape: {}", format_shape(&shape))?;
            let cancel = AtomicBool::new(false);
            crate::hdf5::stats::visit_numeric_chunks(&ds, &cancel, |v| {
                let _ = writeln!(out, "{v:.18e}");
            })?;
        }
    }

    out.flush()?;
    Ok(())
}

fn write_2d_numeric_txt<W: Write>(
    ds: &Dataset,
    rows: usize,
    cols: usize,
    out: &mut W,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let desc = ds.dtype()?.to_descriptor()?;
    let rows_per_chunk = (EXPORT_CHUNK_ELEMENTS / cols).max(1).min(rows);
    let mut start = 0usize;
    while start < rows {
        let count = (rows - start).min(rows_per_chunk);
        let sel = Selection::Hyperslab(Hyperslab::from(vec![
            SliceOrIndex::SliceCount {
                start,
                step: 1,
                count,
                block: 1,
            },
            SliceOrIndex::SliceCount {
                start: 0,
                step: 1,
                count: cols,
                block: 1,
            },
        ]));
        let mut flat: Vec<f64> = Vec::with_capacity(count * cols);
        match desc {
            TypeDescriptor::Integer(IntSize::U1) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<i8, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Integer(IntSize::U2) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<i16, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Integer(IntSize::U4) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<i32, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Integer(IntSize::U8) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<i64, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Unsigned(IntSize::U1) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<u8, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Unsigned(IntSize::U2) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<u16, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Unsigned(IntSize::U4) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<u32, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Unsigned(IntSize::U8) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<u64, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Float(FloatSize::U4) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<f32, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| v as f64),
                );
            }
            TypeDescriptor::Float(FloatSize::U8) => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<f64, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .copied(),
                );
            }
            TypeDescriptor::Boolean => {
                flat.extend(
                    ds.as_reader()
                        .read_slice::<bool, _, ndarray::IxDyn>(sel)?
                        .iter()
                        .map(|&v| if v { 1.0 } else { 0.0 }),
                );
            }
            _ => bail!("Unsupported numeric type '{desc}'"),
        }
        for row in flat.chunks_exact(cols) {
            for (i, v) in row.iter().enumerate() {
                if i > 0 {
                    write!(out, " ")?;
                }
                write!(out, "{v:.18e}")?;
            }
            writeln!(out)?;
        }
        start += count;
    }
    Ok(())
}
