use anyhow::{Result, bail};
use hdf5::types::{
    CompoundField, CompoundType, FixedAscii, FixedUnicode, FloatSize, IntSize, TypeDescriptor,
    VarLenAscii, VarLenUnicode,
};
use hdf5::{Attribute, Dataset, Hyperslab, Selection, SliceOrIndex};
use hdf5_sys::h5d::H5Dread;
use hdf5_sys::h5p::H5P_DEFAULT;
use hdf5_sys::h5s::{H5S_ALL, H5S_SELECT_SET, H5Sselect_hyperslab};

use super::{AttrInfo, H5Handle, classify_type_descriptor};
use crate::format::{format_cell_f64, format_shape};

#[derive(Clone, Debug)]
pub struct PreviewRequest {
    pub fixed_indices: Vec<usize>,
    pub row_axis: usize,
    pub col_axis: usize,
    pub row_offset: usize,
    pub col_offset: usize,
    pub max_rows: usize,
    pub max_cols: usize,
}

impl PreviewRequest {
    pub fn for_shape(shape: &[usize], max_rows: usize, max_cols: usize) -> Self {
        let ndim = shape.len();
        let (row_axis, col_axis) = if ndim >= 2 {
            (ndim - 2, ndim - 1)
        } else {
            (0, 0)
        };
        Self {
            fixed_indices: vec![0; ndim],
            row_axis,
            col_axis,
            row_offset: 0,
            col_offset: 0,
            max_rows,
            max_cols,
        }
    }
}

#[derive(Clone, Debug)]
pub enum PreviewData {
    Empty,
    Scalar(String),
    Strings {
        start: usize,
        total: usize,
        values: Vec<String>,
    },
    Table1D {
        start: usize,
        total: usize,
        values: Vec<String>,
    },
    Matrix2D {
        shape: Vec<usize>,
        fixed_indices: Vec<usize>,
        row_axis: usize,
        col_axis: usize,
        row_offset: usize,
        col_offset: usize,
        rows: Vec<Vec<String>>,
    },
    Compound {
        fields: Vec<String>,
        start: usize,
        total: usize,
        rows: Vec<Vec<String>>,
    },
    Unsupported(String),
}

pub fn read_preview(handle: &H5Handle, path: &str, req: &PreviewRequest) -> Result<PreviewData> {
    let ds = handle.open_dataset_exact(path)?;
    let shape = ds.shape();
    let total: usize = if shape.is_empty() {
        1
    } else {
        shape.iter().copied().product()
    };
    if total == 0 {
        return Ok(PreviewData::Empty);
    }

    let dt = ds.dtype()?;
    let desc = match dt.to_descriptor() {
        Ok(d) => d,
        Err(e) => {
            return Ok(PreviewData::Unsupported(format!(
                "Unsupported datatype: {e}"
            )));
        }
    };

    // String types
    if matches!(
        desc,
        TypeDescriptor::VarLenAscii
            | TypeDescriptor::VarLenUnicode
            | TypeDescriptor::FixedAscii(_)
            | TypeDescriptor::FixedUnicode(_)
    ) {
        return read_string_preview(&ds, &desc, &shape, req.row_offset, req.max_rows);
    }

    // Compound types
    if let TypeDescriptor::Compound(compound) = &desc {
        return read_compound_preview(&ds, &shape, compound, req.row_offset, req.max_rows);
    }

    // Check numeric / bool
    let is_numeric = matches!(
        desc,
        TypeDescriptor::Integer(_)
            | TypeDescriptor::Unsigned(_)
            | TypeDescriptor::Float(_)
            | TypeDescriptor::Boolean
    );
    if !is_numeric {
        return Ok(PreviewData::Unsupported(format!(
            "Preview not yet supported for type '{desc}' {}",
            format_shape(&shape)
        )));
    }

    match shape.len() {
        0 => Ok(PreviewData::Scalar(read_scalar_string(&ds, &desc)?)),
        1 => {
            let len = shape[0];
            let start = req.row_offset.min(len);
            let count = (len - start).min(req.max_rows);
            let sel = Selection::Hyperslab(Hyperslab::from(vec![SliceOrIndex::SliceCount {
                start,
                step: 1,
                count,
                block: 1,
            }]));
            let values = read_slice_strings(&ds, &desc, sel)?;
            Ok(PreviewData::Table1D {
                start,
                total: len,
                values,
            })
        }
        ndim => {
            let row_axis = req.row_axis.min(ndim - 1);
            let col_axis = if req.col_axis == row_axis {
                if row_axis + 1 < ndim {
                    row_axis + 1
                } else {
                    row_axis - 1
                }
            } else {
                req.col_axis.min(ndim - 1)
            };

            let n_rows_total = shape[row_axis];
            let n_cols_total = shape[col_axis];
            let row_offset = req.row_offset.min(n_rows_total);
            let col_offset = req.col_offset.min(n_cols_total);
            let row_count = (n_rows_total - row_offset).min(req.max_rows);
            let col_count = (n_cols_total - col_offset).min(req.max_cols);

            let mut fixed = req.fixed_indices.clone();
            fixed.resize(ndim, 0);
            for (ax, idx) in fixed.iter_mut().enumerate() {
                if *idx >= shape[ax] {
                    *idx = shape[ax].saturating_sub(1);
                }
            }

            let mut sel: Vec<SliceOrIndex> = Vec::with_capacity(ndim);
            for (ax, &fixed_idx) in fixed.iter().enumerate().take(ndim) {
                if ax == row_axis {
                    sel.push(SliceOrIndex::SliceCount {
                        start: row_offset,
                        step: 1,
                        count: row_count,
                        block: 1,
                    });
                } else if ax == col_axis {
                    sel.push(SliceOrIndex::SliceCount {
                        start: col_offset,
                        step: 1,
                        count: col_count,
                        block: 1,
                    });
                } else {
                    sel.push(SliceOrIndex::Index(fixed_idx));
                }
            }
            let flat = read_slice_strings(&ds, &desc, Selection::Hyperslab(Hyperslab::from(sel)))?;

            // HDF5 returns data in axis order (whichever of row_axis/col_axis comes first).
            let mut rows = vec![vec![String::new(); col_count]; row_count];
            if row_axis < col_axis {
                for r in 0..row_count {
                    for c in 0..col_count {
                        rows[r][c] = flat[r * col_count + c].clone();
                    }
                }
            } else {
                for c in 0..col_count {
                    for r in 0..row_count {
                        rows[r][c] = flat[c * row_count + r].clone();
                    }
                }
            }

            Ok(PreviewData::Matrix2D {
                shape,
                fixed_indices: fixed,
                row_axis,
                col_axis,
                row_offset,
                col_offset,
                rows,
            })
        }
    }
}

fn read_scalar_string(ds: &Dataset, desc: &TypeDescriptor) -> Result<String> {
    let s = match desc {
        TypeDescriptor::Integer(IntSize::U1) => ds.read_scalar::<i8>()?.to_string(),
        TypeDescriptor::Integer(IntSize::U2) => ds.read_scalar::<i16>()?.to_string(),
        TypeDescriptor::Integer(IntSize::U4) => ds.read_scalar::<i32>()?.to_string(),
        TypeDescriptor::Integer(IntSize::U8) => ds.read_scalar::<i64>()?.to_string(),
        TypeDescriptor::Unsigned(IntSize::U1) => ds.read_scalar::<u8>()?.to_string(),
        TypeDescriptor::Unsigned(IntSize::U2) => ds.read_scalar::<u16>()?.to_string(),
        TypeDescriptor::Unsigned(IntSize::U4) => ds.read_scalar::<u32>()?.to_string(),
        TypeDescriptor::Unsigned(IntSize::U8) => ds.read_scalar::<u64>()?.to_string(),
        TypeDescriptor::Float(FloatSize::U4) => format_cell_f64(ds.read_scalar::<f32>()? as f64),
        TypeDescriptor::Float(FloatSize::U8) => format_cell_f64(ds.read_scalar::<f64>()?),
        TypeDescriptor::Boolean => ds.read_scalar::<bool>()?.to_string(),
        _ => bail!("Unsupported scalar type: {desc}"),
    };
    Ok(s)
}

fn read_slice_strings(
    ds: &Dataset,
    desc: &TypeDescriptor,
    selection: Selection,
) -> Result<Vec<String>> {
    macro_rules! read_fmt {
        ($t:ty, $fmt:expr) => {{
            let arr = ds
                .as_reader()
                .read_slice::<$t, _, ndarray::IxDyn>(selection)?;
            Ok(arr.iter().map($fmt).collect())
        }};
    }
    match desc {
        TypeDescriptor::Integer(IntSize::U1) => read_fmt!(i8, |v: &i8| v.to_string()),
        TypeDescriptor::Integer(IntSize::U2) => read_fmt!(i16, |v: &i16| v.to_string()),
        TypeDescriptor::Integer(IntSize::U4) => read_fmt!(i32, |v: &i32| v.to_string()),
        TypeDescriptor::Integer(IntSize::U8) => read_fmt!(i64, |v: &i64| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U1) => read_fmt!(u8, |v: &u8| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U2) => read_fmt!(u16, |v: &u16| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U4) => read_fmt!(u32, |v: &u32| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U8) => read_fmt!(u64, |v: &u64| v.to_string()),
        TypeDescriptor::Float(FloatSize::U4) => {
            read_fmt!(f32, |v: &f32| format_cell_f64(*v as f64))
        }
        TypeDescriptor::Float(FloatSize::U8) => read_fmt!(f64, |v: &f64| format_cell_f64(*v)),
        TypeDescriptor::Boolean => read_fmt!(bool, |v: &bool| v.to_string()),
        _ => bail!("Unsupported numeric type: {desc}"),
    }
}

fn read_string_preview(
    ds: &Dataset,
    desc: &TypeDescriptor,
    shape: &[usize],
    offset: usize,
    max_rows: usize,
) -> Result<PreviewData> {
    if shape.is_empty() {
        let s = read_scalar_string_any(ds, desc)?;
        return Ok(PreviewData::Scalar(s));
    }
    // For 1D string datasets, slice directly; for higher-D, cap read count cleanly.
    if shape.len() == 1 {
        let total = shape[0];
        let start = offset.min(total);
        let count = (total - start).min(max_rows);
        let sel = Selection::Hyperslab(Hyperslab::from(vec![SliceOrIndex::SliceCount {
            start,
            step: 1,
            count,
            block: 1,
        }]));
        let values = read_string_slice(ds, desc, sel)?;
        return Ok(PreviewData::Strings {
            start,
            total,
            values,
        });
    }
    // Higher-D string array: read bounded prefix if small enough.
    let total: usize = shape.iter().copied().product();
    if total > 100_000 {
        return Ok(PreviewData::Unsupported(format!(
            "Multi-dimensional string array too large for preview: {}",
            format_shape(shape)
        )));
    }
    let all = read_string_all(ds, desc)?;
    let start = offset.min(all.len());
    let end = (start + max_rows).min(all.len());
    Ok(PreviewData::Strings {
        start,
        total: all.len(),
        values: all[start..end].to_vec(),
    })
}

pub fn read_string_dataset_all(ds: &Dataset, desc: &TypeDescriptor) -> Result<Vec<String>> {
    if ds.shape().is_empty() {
        Ok(vec![read_scalar_string_any(ds, desc)?])
    } else {
        read_string_all(ds, desc)
    }
}

fn read_scalar_string_any(ds: &Dataset, desc: &TypeDescriptor) -> Result<String> {
    match desc {
        TypeDescriptor::VarLenUnicode => Ok(ds.read_scalar::<VarLenUnicode>()?.to_string()),
        TypeDescriptor::VarLenAscii => Ok(ds.read_scalar::<VarLenAscii>()?.to_string()),
        TypeDescriptor::FixedUnicode(_) | TypeDescriptor::FixedAscii(_) => {
            read_fixed_string_scalar_bytes(ds)
        }
        _ => bail!("Not a string dataset: {desc}"),
    }
}

fn read_fixed_string_scalar_bytes(ds: &Dataset) -> Result<String> {
    let dt = ds.dtype()?;
    let nbytes = dt.size();
    let mut buf = vec![0u8; nbytes];
    // SAFETY: reading raw fixed-length string bytes using dataset's own file datatype.
    let rc = unsafe {
        H5Dread(
            ds.id(),
            dt.id(),
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            buf.as_mut_ptr().cast(),
        )
    };
    if rc < 0 {
        bail!("Failed to read fixed-length string scalar");
    }
    Ok(decode_fixed_bytes(&buf))
}

fn decode_fixed_bytes(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn read_string_all(ds: &Dataset, desc: &TypeDescriptor) -> Result<Vec<String>> {
    match desc {
        TypeDescriptor::VarLenUnicode => Ok(ds
            .read_raw::<VarLenUnicode>()?
            .into_iter()
            .map(|s| s.to_string())
            .collect()),
        TypeDescriptor::VarLenAscii => Ok(ds
            .read_raw::<VarLenAscii>()?
            .into_iter()
            .map(|s| s.to_string())
            .collect()),
        TypeDescriptor::FixedUnicode(n) if *n <= 256 => {
            let raw = ds.read_raw::<FixedUnicode<256>>();
            if let Ok(v) = raw {
                return Ok(v.into_iter().map(|s| s.to_string()).collect());
            }
            read_fixed_string_all_raw(ds)
        }
        TypeDescriptor::FixedAscii(n) if *n <= 256 => {
            let raw = ds.read_raw::<FixedAscii<256>>();
            if let Ok(v) = raw {
                return Ok(v.into_iter().map(|s| s.to_string()).collect());
            }
            read_fixed_string_all_raw(ds)
        }
        TypeDescriptor::FixedUnicode(_) | TypeDescriptor::FixedAscii(_) => {
            read_fixed_string_all_raw(ds)
        }
        _ => bail!("Not a string dataset: {desc}"),
    }
}

fn read_fixed_string_all_raw(ds: &Dataset) -> Result<Vec<String>> {
    let dt = ds.dtype()?;
    let elem_size = dt.size();
    let count = ds.size();
    if elem_size == 0 || count == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; elem_size.saturating_mul(count)];
    // SAFETY: reading using dataset's own datatype and allocated buffer matching size * count.
    let rc = unsafe {
        H5Dread(
            ds.id(),
            dt.id(),
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            buf.as_mut_ptr().cast(),
        )
    };
    if rc < 0 {
        bail!("Failed to read fixed-length string dataset");
    }
    Ok(buf
        .chunks_exact(elem_size)
        .map(decode_fixed_bytes)
        .collect())
}

fn read_string_slice(
    ds: &Dataset,
    desc: &TypeDescriptor,
    selection: Selection,
) -> Result<Vec<String>> {
    match desc {
        TypeDescriptor::VarLenUnicode => {
            let arr = ds
                .as_reader()
                .read_slice::<VarLenUnicode, _, ndarray::IxDyn>(selection)?;
            Ok(arr.iter().map(|s| s.to_string()).collect())
        }
        TypeDescriptor::VarLenAscii => {
            let arr = ds
                .as_reader()
                .read_slice::<VarLenAscii, _, ndarray::IxDyn>(selection)?;
            Ok(arr.iter().map(|s| s.to_string()).collect())
        }
        TypeDescriptor::FixedUnicode(_) | TypeDescriptor::FixedAscii(_) => {
            // Fall back to raw slice read using the dataset's native datatype.
            let dt = ds.dtype()?;
            let elem_size = dt.size();
            let space = ds.space()?;
            let out_shape = selection.out_shape(space.shape())?;
            let count: usize = out_shape.iter().copied().product();
            if count == 0 || elem_size == 0 {
                return Ok(Vec::new());
            }
            let fspace = space.select(selection)?;
            let mspace = hdf5::Dataspace::try_new(&out_shape)?;
            let mut buf = vec![0u8; elem_size.saturating_mul(count)];
            let rc = unsafe {
                H5Dread(
                    ds.id(),
                    dt.id(),
                    mspace.id(),
                    fspace.id(),
                    H5P_DEFAULT,
                    buf.as_mut_ptr().cast(),
                )
            };
            if rc < 0 {
                bail!("Failed to read fixed-length string slice");
            }
            Ok(buf
                .chunks_exact(elem_size)
                .map(decode_fixed_bytes)
                .collect())
        }
        _ => bail!("Not a string dataset: {desc}"),
    }
}

fn read_compound_preview(
    ds: &Dataset,
    shape: &[usize],
    compound: &CompoundType,
    offset: usize,
    max_rows: usize,
) -> Result<PreviewData> {
    let fields: Vec<String> = compound.fields.iter().map(|f| f.name.clone()).collect();
    if shape.is_empty() {
        let dt = ds.dtype()?;
        let mut buf = vec![0u8; compound.size];
        let rc = unsafe {
            H5Dread(
                ds.id(),
                dt.id(),
                H5S_ALL,
                H5S_ALL,
                H5P_DEFAULT,
                buf.as_mut_ptr().cast(),
            )
        };
        if rc < 0 {
            bail!("Failed to read compound scalar");
        }
        let row = decode_compound_row(&buf, &compound.fields);
        return Ok(PreviewData::Compound {
            fields,
            start: 0,
            total: 1,
            rows: vec![row],
        });
    }
    if shape.len() != 1 {
        return Ok(PreviewData::Unsupported(format!(
            "Compound preview supports 0D/1D datasets (got {})",
            format_shape(shape)
        )));
    }

    let total = shape[0];
    let start = offset.min(total);
    let count = (total - start).min(max_rows);
    if count == 0 {
        return Ok(PreviewData::Compound {
            fields,
            start,
            total,
            rows: Vec::new(),
        });
    }

    let dt = ds.dtype()?;
    let fspace = ds.space()?;
    let hstart = [start as u64];
    let hcount = [count as u64];
    let rc_sel = unsafe {
        H5Sselect_hyperslab(
            fspace.id(),
            H5S_SELECT_SET,
            hstart.as_ptr(),
            std::ptr::null(),
            hcount.as_ptr(),
            std::ptr::null(),
        )
    };
    if rc_sel < 0 {
        bail!("Failed to select compound hyperslab");
    }
    let mspace = hdf5::Dataspace::try_new([count])?;
    let mut buf = vec![0u8; compound.size.saturating_mul(count)];
    let rc = unsafe {
        H5Dread(
            ds.id(),
            dt.id(),
            mspace.id(),
            fspace.id(),
            H5P_DEFAULT,
            buf.as_mut_ptr().cast(),
        )
    };
    if rc < 0 {
        bail!("Failed to read compound dataset slice");
    }

    let rows = buf
        .chunks_exact(compound.size)
        .map(|chunk| decode_compound_row(chunk, &compound.fields))
        .collect();

    Ok(PreviewData::Compound {
        fields,
        start,
        total,
        rows,
    })
}

fn decode_compound_row(bytes: &[u8], fields: &[CompoundField]) -> Vec<String> {
    fields
        .iter()
        .map(|f| decode_field_bytes(bytes, f.offset, &f.ty))
        .collect()
}

fn decode_field_bytes(bytes: &[u8], offset: usize, ty: &TypeDescriptor) -> String {
    let slice = match bytes.get(offset..) {
        Some(s) => s,
        None => return "<oob>".to_string(),
    };
    match ty {
        TypeDescriptor::Integer(IntSize::U1) if !slice.is_empty() => (slice[0] as i8).to_string(),
        TypeDescriptor::Integer(IntSize::U2) if slice.len() >= 2 => {
            i16::from_ne_bytes([slice[0], slice[1]]).to_string()
        }
        TypeDescriptor::Integer(IntSize::U4) if slice.len() >= 4 => {
            i32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]).to_string()
        }
        TypeDescriptor::Integer(IntSize::U8) if slice.len() >= 8 => i64::from_ne_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
        .to_string(),
        TypeDescriptor::Unsigned(IntSize::U1) if !slice.is_empty() => slice[0].to_string(),
        TypeDescriptor::Unsigned(IntSize::U2) if slice.len() >= 2 => {
            u16::from_ne_bytes([slice[0], slice[1]]).to_string()
        }
        TypeDescriptor::Unsigned(IntSize::U4) if slice.len() >= 4 => {
            u32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]).to_string()
        }
        TypeDescriptor::Unsigned(IntSize::U8) if slice.len() >= 8 => u64::from_ne_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
        .to_string(),
        TypeDescriptor::Float(FloatSize::U4) if slice.len() >= 4 => {
            let v = f32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]);
            format_cell_f64(v as f64)
        }
        TypeDescriptor::Float(FloatSize::U8) if slice.len() >= 8 => {
            let v = f64::from_ne_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]);
            format_cell_f64(v)
        }
        TypeDescriptor::Boolean if !slice.is_empty() => (slice[0] != 0).to_string(),
        TypeDescriptor::FixedAscii(n) | TypeDescriptor::FixedUnicode(n) => {
            let len = (*n).min(slice.len());
            decode_fixed_bytes(&slice[..len])
        }
        TypeDescriptor::VarLenAscii | TypeDescriptor::VarLenUnicode => {
            if slice.len() >= std::mem::size_of::<*const i8>() {
                // VarLen string pointer written by H5Dread is best avoided without libc free; show placeholder.
                "<vlen str>".to_string()
            } else {
                "<vlen>".to_string()
            }
        }
        _ => format!("<{ty}>"),
    }
}

/// Format an HDF5 attribute into a displayable `AttrInfo`.
pub fn format_attribute(name: &str, attr: &Attribute) -> AttrInfo {
    let shape = attr.shape();
    let total: usize = if shape.is_empty() {
        1
    } else {
        shape.iter().copied().product()
    };
    let Ok(dt) = attr.dtype() else {
        return AttrInfo {
            name: name.to_string(),
            dtype: "unknown".to_string(),
            shape,
            value: "<unknown dtype>".to_string(),
        };
    };
    let Ok(desc) = dt.to_descriptor() else {
        return AttrInfo {
            name: name.to_string(),
            dtype: format!("opaque({}B)", dt.size()),
            shape,
            value: "<unprintable>".to_string(),
        };
    };
    let (dtype_label, _, _, _, _) = classify_type_descriptor(&desc, dt.size());
    if total == 0 {
        return AttrInfo {
            name: name.to_string(),
            dtype: dtype_label,
            shape,
            value: "[]".to_string(),
        };
    }

    let value = format_attr_value(attr, &desc, shape.is_empty(), total);
    AttrInfo {
        name: name.to_string(),
        dtype: dtype_label,
        shape,
        value,
    }
}

fn format_attr_value(
    attr: &Attribute,
    desc: &TypeDescriptor,
    is_scalar: bool,
    total: usize,
) -> String {
    const MAX_PREVIEW: usize = 16;

    macro_rules! fmt_num_attr {
        ($t:ty, $to_str:expr) => {{
            if is_scalar {
                attr.read_scalar::<$t>()
                    .map(|v| $to_str(v))
                    .unwrap_or_else(|_| "<error>".to_string())
            } else if total <= 4096 {
                match attr.read_raw::<$t>() {
                    Ok(vals) => {
                        let shown: Vec<String> =
                            vals.iter().take(MAX_PREVIEW).map(|v| $to_str(*v)).collect();
                        if vals.len() > MAX_PREVIEW {
                            format!("[{}, ... ({} total)]", shown.join(", "), vals.len())
                        } else {
                            format!("[{}]", shown.join(", "))
                        }
                    }
                    Err(_) => "<error>".to_string(),
                }
            } else {
                format!("<{} elements>", total)
            }
        }};
    }

    match desc {
        TypeDescriptor::Integer(IntSize::U1) => fmt_num_attr!(i8, |v: i8| v.to_string()),
        TypeDescriptor::Integer(IntSize::U2) => fmt_num_attr!(i16, |v: i16| v.to_string()),
        TypeDescriptor::Integer(IntSize::U4) => fmt_num_attr!(i32, |v: i32| v.to_string()),
        TypeDescriptor::Integer(IntSize::U8) => fmt_num_attr!(i64, |v: i64| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U1) => fmt_num_attr!(u8, |v: u8| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U2) => fmt_num_attr!(u16, |v: u16| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U4) => fmt_num_attr!(u32, |v: u32| v.to_string()),
        TypeDescriptor::Unsigned(IntSize::U8) => fmt_num_attr!(u64, |v: u64| v.to_string()),
        TypeDescriptor::Float(FloatSize::U4) => {
            fmt_num_attr!(f32, |v: f32| format_cell_f64(v as f64))
        }
        TypeDescriptor::Float(FloatSize::U8) => fmt_num_attr!(f64, format_cell_f64),
        TypeDescriptor::Boolean => fmt_num_attr!(bool, |v: bool| v.to_string()),
        TypeDescriptor::VarLenUnicode => {
            if is_scalar {
                attr.read_scalar::<VarLenUnicode>()
                    .map(|s| format!("\"{s}\""))
                    .unwrap_or_else(|_| "<error>".to_string())
            } else {
                attr.read_raw::<VarLenUnicode>()
                    .map(|v| {
                        let shown: Vec<String> = v
                            .iter()
                            .take(MAX_PREVIEW)
                            .map(|s| format!("\"{s}\""))
                            .collect();
                        if v.len() > MAX_PREVIEW {
                            format!("[{}, ... ({} total)]", shown.join(", "), v.len())
                        } else {
                            format!("[{}]", shown.join(", "))
                        }
                    })
                    .unwrap_or_else(|_| "<error>".to_string())
            }
        }
        TypeDescriptor::VarLenAscii => {
            if is_scalar {
                attr.read_scalar::<VarLenAscii>()
                    .map(|s| format!("\"{s}\""))
                    .unwrap_or_else(|_| "<error>".to_string())
            } else {
                attr.read_raw::<VarLenAscii>()
                    .map(|v| {
                        let shown: Vec<String> = v
                            .iter()
                            .take(MAX_PREVIEW)
                            .map(|s| format!("\"{s}\""))
                            .collect();
                        if v.len() > MAX_PREVIEW {
                            format!("[{}, ... ({} total)]", shown.join(", "), v.len())
                        } else {
                            format!("[{}]", shown.join(", "))
                        }
                    })
                    .unwrap_or_else(|_| "<error>".to_string())
            }
        }
        TypeDescriptor::FixedUnicode(_) | TypeDescriptor::FixedAscii(_) => {
            let Ok(dt) = attr.dtype() else {
                return "<error>".to_string();
            };
            let elem_size = dt.size();
            let mut buf = vec![0u8; elem_size.saturating_mul(total)];
            let rc = unsafe { hdf5_sys::h5a::H5Aread(attr.id(), dt.id(), buf.as_mut_ptr().cast()) };
            if rc < 0 {
                return "<error>".to_string();
            }
            if is_scalar {
                format!("\"{}\"", decode_fixed_bytes(&buf))
            } else {
                let shown: Vec<String> = buf
                    .chunks_exact(elem_size)
                    .take(MAX_PREVIEW)
                    .map(|c| format!("\"{}\"", decode_fixed_bytes(c)))
                    .collect();
                if total > MAX_PREVIEW {
                    format!("[{}, ... ({total} total)]", shown.join(", "))
                } else {
                    format!("[{}]", shown.join(", "))
                }
            }
        }
        _ => format!("<{desc}>"),
    }
}
