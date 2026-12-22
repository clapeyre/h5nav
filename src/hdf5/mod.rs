pub mod info;
pub mod preview;
pub mod stats;

use std::ffi::{CStr, CString};
use std::io::Read;
use std::os::raw::{c_char, c_uint, c_void};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use hdf5::filters::{Filter, SZip, ScaleOffset};
use hdf5::plist::dataset_create::Layout;
use hdf5::types::{FloatSize, IntSize, TypeDescriptor};
use hdf5::{Dataset, File, Group, LinkType, Location, LocationType};
use hdf5_sys::h5l::{H5L_info_t, H5Lget_info, H5Lget_val, H5Lunpack_elink_val};
use hdf5_sys::h5p::H5P_DEFAULT;
use serde::Serialize;

use crate::format::{join_h5_path, normalize_h5_path, split_h5_path};

pub const AUTO_STATS_ELEMENT_LIMIT: usize = 50_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenMode {
    ReadOnly,
    ReadWrite,
}

impl OpenMode {
    pub fn label(self) -> &'static str {
        match self {
            OpenMode::ReadOnly => "RO",
            OpenMode::ReadWrite => "RW",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodeKind {
    Group,
    Dataset,
    SoftLink {
        target: String,
    },
    ExternalLink {
        filename: String,
        target: String,
    },
    DanglingLink {
        link_kind: String,
        target: Option<String>,
    },
    Other {
        detail: String,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct ChildEntry {
    pub name: String,
    pub path: String,
    pub kind: NodeKind,
    pub dtype: Option<String>,
    pub shape: Option<Vec<usize>>,
    pub logical_bytes: Option<u64>,
    pub storage_bytes: Option<u64>,
    pub attr_count: usize,
    pub child_count: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DatasetMeta {
    pub path: String,
    pub dtype_label: String,
    pub is_numeric: bool,
    pub is_string: bool,
    pub is_compound: bool,
    pub shape: Vec<usize>,
    pub num_elements: usize,
    pub elem_size: usize,
    pub logical_bytes: u64,
    pub storage_bytes: u64,
    pub compression_ratio: Option<f64>,
    pub layout: String,
    pub chunks: Option<Vec<usize>>,
    pub filters: Vec<String>,
    pub attr_count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct AttrInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub value: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct StatsResult {
    pub path: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub count: usize,
    pub valid_count: usize,
    pub nan_count: usize,
    pub inf_count: usize,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub std2: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct HistogramResult {
    pub path: String,
    pub min: f64,
    pub max: f64,
    pub edges: Vec<f64>,
    pub counts: Vec<u64>,
    pub total: u64,
}

pub struct H5Handle {
    pub file: File,
    pub path: PathBuf,
    pub mode: OpenMode,
}

impl H5Handle {
    pub fn open(path: impl AsRef<Path>, mode: OpenMode) -> Result<Self> {
        hdf5::silence_errors(true);
        let path_buf = path.as_ref().to_path_buf();
        if !path_buf.exists() {
            bail!("File does not exist: {}", path_buf.display());
        }
        check_not_netcdf3(&path_buf)?;
        let file = match mode {
            // Disable HDF5 advisory file locking on read-only opens so files on
            // HPC filesystems (NFS/Lustre/GPFS) or opened concurrently by our
            // background worker never fail with EAGAIN ("unable to lock file").
            OpenMode::ReadOnly => File::with_options()
                .with_fapl(|p| p.file_locking(false))
                .open(&path_buf)
                .with_context(|| format!("Failed to open '{}' read-only", path_buf.display()))?,
            OpenMode::ReadWrite => File::open_rw(&path_buf)
                .with_context(|| format!("Failed to open '{}' read-write", path_buf.display()))?,
        };
        Ok(Self {
            file,
            path: path_buf,
            mode,
        })
    }

    pub fn reopen_read_only(&self) -> Result<Self> {
        Self::open(&self.path, OpenMode::ReadOnly)
    }

    pub fn hdf5_version() -> String {
        let (maj, min, rel) = hdf5::library_version();
        format!("{maj}.{min}.{rel}")
    }

    /// Resolve a user-supplied HDF5 path, trying exact match first and then leading-space
    /// fallback (1..=4 spaces) per path segment for CGNS/AVBP compatibility.
    pub fn resolve_path(&self, raw_path: &str) -> Result<String> {
        let normalized = normalize_h5_path(raw_path);
        if normalized == "/" {
            return Ok("/".to_string());
        }
        if self.link_exists_exact(&normalized) {
            return Ok(normalized);
        }

        // Segment-by-segment fallback matching legacy get_whitespace_name().
        let mut current = "/".to_string();
        for seg in normalized.split('/').filter(|s| !s.is_empty()) {
            let group = self.open_group_exact(&current).with_context(|| {
                format!("Cannot open group '{current}' while resolving '{raw_path}'")
            })?;
            let exact_candidate = join_h5_path(&current, seg);
            if group.link_exists(seg) {
                current = exact_candidate;
                continue;
            }
            let mut found = None;
            for pad in 1..=4 {
                let padded = format!("{}{seg}", " ".repeat(pad));
                if group.link_exists(&padded) {
                    found = Some(join_h5_path(&current, &padded));
                    break;
                }
            }
            match found {
                Some(next) => current = next,
                None => bail!("Object not found: '{raw_path}'"),
            }
        }
        Ok(current)
    }

    pub fn link_exists_exact(&self, path: &str) -> bool {
        let norm = normalize_h5_path(path);
        if norm == "/" {
            return true;
        }
        let Some((parent, name)) = split_h5_path(&norm) else {
            return false;
        };
        self.open_group_exact(&parent)
            .map(|g| g.link_exists(&name))
            .unwrap_or(false)
    }

    pub fn open_group_exact(&self, path: &str) -> Result<Group> {
        let norm = normalize_h5_path(path);
        if norm == "/" {
            Ok(self.file.as_group()?)
        } else {
            self.file
                .group(&norm)
                .with_context(|| format!("Failed to open group '{norm}'"))
        }
    }

    pub fn open_dataset_exact(&self, path: &str) -> Result<Dataset> {
        let norm = normalize_h5_path(path);
        self.file
            .dataset(&norm)
            .with_context(|| format!("Failed to open dataset '{norm}'"))
    }

    pub fn classify_exact(&self, path: &str) -> Result<NodeKind> {
        let norm = normalize_h5_path(path);
        if norm == "/" {
            return Ok(NodeKind::Group);
        }
        let (parent_path, name) =
            split_h5_path(&norm).ok_or_else(|| anyhow!("Invalid HDF5 path: '{path}'"))?;
        let parent = self.open_group_exact(&parent_path)?;
        let info = parent
            .link_info(&name)
            .with_context(|| format!("Link not found: '{norm}'"))?;
        Ok(classify_link(&parent, &name, info.link_type))
    }

    /// List direct children of `group_path` without following soft or external links.
    pub fn list_children(&self, group_path: &str) -> Result<Vec<ChildEntry>> {
        let norm = normalize_h5_path(group_path);
        let group = self.open_group_exact(&norm)?;

        let mut raw_links: Vec<(String, LinkType)> = Vec::new();
        group
            .iter_visit_default(|name, info| {
                raw_links.push((name.to_string(), info.link_type));
                Ok(())
            })
            .with_context(|| format!("Failed to list links in '{norm}'"))?;

        let mut entries = Vec::with_capacity(raw_links.len());
        for (name, link_type) in raw_links {
            let child_path = join_h5_path(&norm, &name);
            let kind = classify_link(&group, &name, link_type);
            let mut dtype = None;
            let mut shape = None;
            let mut logical_bytes = None;
            let mut storage_bytes = None;
            let mut attr_count = 0;
            let mut child_count = None;

            match &kind {
                NodeKind::Group => {
                    if let Ok(sub) = group.group(&name) {
                        child_count = Some(sub.len());
                        attr_count = sub.attr_names().map(|a| a.len()).unwrap_or(0);
                    }
                }
                NodeKind::Dataset => {
                    if let Ok(ds) = group.dataset(&name) {
                        let sh = ds.shape();
                        let num_elems: usize = sh
                            .iter()
                            .copied()
                            .product::<usize>()
                            .max(usize::from(sh.is_empty()));
                        let (dt_label, elem_size) = describe_dataset_dtype(&ds);
                        dtype = Some(dt_label);
                        shape = Some(sh);
                        logical_bytes = Some((num_elems as u64).saturating_mul(elem_size as u64));
                        storage_bytes = Some(ds.storage_size());
                        attr_count = ds.attr_names().map(|a| a.len()).unwrap_or(0);
                    }
                }
                _ => {}
            }

            entries.push(ChildEntry {
                name,
                path: child_path,
                kind,
                dtype,
                shape,
                logical_bytes,
                storage_bytes,
                attr_count,
                child_count,
            });
        }

        // Deterministic sort: groups first, then datasets, then links; within each, by exact name.
        entries.sort_by(|a, b| {
            let rank = |k: &NodeKind| match k {
                NodeKind::Group => 0u8,
                NodeKind::Dataset => 1u8,
                NodeKind::SoftLink { .. } => 2u8,
                NodeKind::ExternalLink { .. } => 3u8,
                NodeKind::DanglingLink { .. } => 4u8,
                NodeKind::Other { .. } => 5u8,
            };
            rank(&a.kind)
                .cmp(&rank(&b.kind))
                .then_with(|| a.name.cmp(&b.name))
        });

        Ok(entries)
    }

    pub fn dataset_meta(&self, path: &str) -> Result<DatasetMeta> {
        let norm = normalize_h5_path(path);
        let ds = self.open_dataset_exact(&norm)?;
        Ok(extract_dataset_meta(&norm, &ds))
    }

    pub fn read_attrs(&self, path: &str) -> Result<Vec<AttrInfo>> {
        let norm = normalize_h5_path(path);
        let attr_names = if norm == "/" {
            self.file.attr_names()?
        } else {
            let kind = self.classify_exact(&norm)?;
            match kind {
                NodeKind::Group => self.open_group_exact(&norm)?.attr_names()?,
                NodeKind::Dataset => self.open_dataset_exact(&norm)?.attr_names()?,
                _ => return Ok(Vec::new()),
            }
        };

        let mut names = attr_names;
        names.sort();

        let mut out = Vec::with_capacity(names.len());
        let loc_open = |name: &str| -> Result<hdf5::Attribute> {
            if norm == "/" {
                Ok(self.file.attr(name)?)
            } else {
                match self.classify_exact(&norm)? {
                    NodeKind::Group => Ok(self.open_group_exact(&norm)?.attr(name)?),
                    NodeKind::Dataset => Ok(self.open_dataset_exact(&norm)?.attr(name)?),
                    _ => bail!("Object has no attributes"),
                }
            }
        };

        for name in names {
            match loc_open(&name) {
                Ok(attr) => out.push(preview::format_attribute(&name, &attr)),
                Err(e) => out.push(AttrInfo {
                    name,
                    dtype: "unknown".to_string(),
                    shape: vec![],
                    value: format!("<error: {e}>"),
                }),
            }
        }
        Ok(out)
    }

    pub fn unlink(&self, path: &str) -> Result<()> {
        if self.mode != OpenMode::ReadWrite {
            bail!("File is opened read-only; reopen with --write to delete objects");
        }
        let norm = normalize_h5_path(path);
        let (parent_path, name) =
            split_h5_path(&norm).ok_or_else(|| anyhow!("Cannot delete root group '/'"))?;
        let parent = self.open_group_exact(&parent_path)?;
        parent
            .unlink(&name)
            .with_context(|| format!("Failed to delete '{norm}'"))?;
        Ok(())
    }
}

pub fn extract_dataset_meta(path: &str, ds: &Dataset) -> DatasetMeta {
    let shape = ds.shape();
    let num_elements = if shape.is_empty() {
        1
    } else {
        shape.iter().copied().fold(1usize, usize::saturating_mul)
    };
    let (dtype_label, elem_size, is_numeric, is_string, is_compound) = classify_dataset_type(ds);
    let logical_bytes = (num_elements as u64).saturating_mul(elem_size as u64);
    let storage_bytes = ds.storage_size();
    let compression_ratio = if storage_bytes > 0 && logical_bytes > 0 {
        Some(logical_bytes as f64 / storage_bytes as f64)
    } else {
        None
    };

    let layout = match ds.layout() {
        Layout::Compact => "Compact".to_string(),
        Layout::Contiguous => "Contiguous".to_string(),
        Layout::Chunked => "Chunked".to_string(),
        Layout::Virtual => "Virtual".to_string(),
    };
    let chunks = ds.chunk();
    let filters: Vec<String> = ds.filters().into_iter().map(format_filter).collect();
    let attr_count = ds.attr_names().map(|a| a.len()).unwrap_or(0);

    DatasetMeta {
        path: path.to_string(),
        dtype_label,
        is_numeric,
        is_string,
        is_compound,
        shape,
        num_elements,
        elem_size,
        logical_bytes,
        storage_bytes,
        compression_ratio,
        layout,
        chunks,
        filters,
        attr_count,
    }
}

pub fn describe_dataset_dtype(ds: &Dataset) -> (String, usize) {
    let (label, elem_size, _, _, _) = classify_dataset_type(ds);
    (label, elem_size)
}

pub fn classify_dataset_type(ds: &Dataset) -> (String, usize, bool, bool, bool) {
    let Ok(dt) = ds.dtype() else {
        return ("unknown".to_string(), 0, false, false, false);
    };
    let size = dt.size();
    match dt.to_descriptor() {
        Ok(desc) => classify_type_descriptor(&desc, size),
        Err(_) => (format!("opaque({size}B)"), size, false, false, false),
    }
}

pub fn classify_type_descriptor(
    desc: &TypeDescriptor,
    size: usize,
) -> (String, usize, bool, bool, bool) {
    match desc {
        TypeDescriptor::Integer(IntSize::U1) => ("int8".to_string(), size, true, false, false),
        TypeDescriptor::Integer(IntSize::U2) => ("int16".to_string(), size, true, false, false),
        TypeDescriptor::Integer(IntSize::U4) => ("int32".to_string(), size, true, false, false),
        TypeDescriptor::Integer(IntSize::U8) => ("int64".to_string(), size, true, false, false),
        TypeDescriptor::Unsigned(IntSize::U1) => ("uint8".to_string(), size, true, false, false),
        TypeDescriptor::Unsigned(IntSize::U2) => ("uint16".to_string(), size, true, false, false),
        TypeDescriptor::Unsigned(IntSize::U4) => ("uint32".to_string(), size, true, false, false),
        TypeDescriptor::Unsigned(IntSize::U8) => ("uint64".to_string(), size, true, false, false),
        TypeDescriptor::Float(FloatSize::U4) => ("float32".to_string(), size, true, false, false),
        TypeDescriptor::Float(FloatSize::U8) => ("float64".to_string(), size, true, false, false),
        TypeDescriptor::Boolean => ("bool".to_string(), size, true, false, false),
        TypeDescriptor::FixedAscii(n) => (format!("str(S{n})"), size, false, true, false),
        TypeDescriptor::FixedUnicode(n) => (format!("str(U{n})"), size, false, true, false),
        TypeDescriptor::VarLenAscii => ("str(ascii)".to_string(), size, false, true, false),
        TypeDescriptor::VarLenUnicode => ("str(utf8)".to_string(), size, false, true, false),
        TypeDescriptor::Compound(c) => (
            format!("compound({})", c.fields.len()),
            c.size,
            false,
            false,
            true,
        ),
        TypeDescriptor::Enum(e) => (
            format!("enum({})", e.base_type()),
            size,
            false,
            false,
            false,
        ),
        TypeDescriptor::FixedArray(inner, n) => {
            let (inner_name, _, _, _, _) = classify_type_descriptor(inner, 0);
            (format!("[{inner_name}; {n}]"), size, false, false, false)
        }
        TypeDescriptor::VarLenArray(inner) => {
            let (inner_name, _, _, _, _) = classify_type_descriptor(inner, 0);
            (format!("vlen[{inner_name}]"), size, false, false, false)
        }
        TypeDescriptor::Reference(_) => ("ref".to_string(), size, false, false, false),
        #[allow(unreachable_patterns)]
        _ => (format!("{desc}"), size, false, false, false),
    }
}

pub fn format_filter(filter: Filter) -> String {
    match filter {
        Filter::Deflate(level) => format!("gzip({level})"),
        Filter::Shuffle => "shuffle".to_string(),
        Filter::Fletcher32 => "fletcher32".to_string(),
        Filter::SZip(coding, px) => {
            let mode = match coding {
                SZip::Entropy => "ec",
                SZip::NearestNeighbor => "nn",
            };
            format!("szip({mode},{px})")
        }
        Filter::NBit => "nbit".to_string(),
        Filter::ScaleOffset(mode) => match mode {
            ScaleOffset::Integer(bits) => format!("scaleoffset(i,{bits})"),
            ScaleOffset::FloatDScale(d) => format!("scaleoffset(f,{d})"),
        },
        Filter::LZF => "lzf".to_string(),
        Filter::Blosc(comp, level, shuffle) => format!("blosc({comp:?},{level},{shuffle:?})"),
        Filter::User(id, _) => format!("filter({id})"),
        #[allow(unreachable_patterns)]
        other => format!("{other:?}"),
    }
}

/// Normalize filter name to a concise family name for summary counts in `FileInfo`.
pub fn filter_family(filter: &Filter) -> String {
    match filter {
        Filter::Deflate(_) => "gzip".to_string(),
        Filter::Shuffle => "shuffle".to_string(),
        Filter::Fletcher32 => "fletcher32".to_string(),
        Filter::SZip(_, _) => "szip".to_string(),
        Filter::NBit => "nbit".to_string(),
        Filter::ScaleOffset(_) => "scaleoffset".to_string(),
        Filter::LZF => "lzf".to_string(),
        Filter::Blosc(_, _, _) => "blosc".to_string(),
        Filter::User(id, _) => format!("filter({id})"),
        #[allow(unreachable_patterns)]
        other => format!("{other:?}"),
    }
}

/// Classify a link inside `parent` without following soft/external links.
pub fn classify_link(parent: &Group, name: &str, link_type: LinkType) -> NodeKind {
    match link_type {
        LinkType::Hard => match parent.loc_type_by_name(name) {
            Ok(LocationType::Group) => NodeKind::Group,
            Ok(LocationType::Dataset) => NodeKind::Dataset,
            Ok(LocationType::NamedDatatype) => NodeKind::Other {
                detail: "datatype".to_string(),
            },
            Ok(other) => NodeKind::Other {
                detail: format!("{other:?}"),
            },
            Err(_) => NodeKind::DanglingLink {
                link_kind: "hard".to_string(),
                target: None,
            },
        },
        LinkType::Soft => match read_soft_link_target(parent, name) {
            Some(target) => NodeKind::SoftLink { target },
            None => NodeKind::DanglingLink {
                link_kind: "soft".to_string(),
                target: None,
            },
        },
        LinkType::External => match read_external_link_target(parent, name) {
            Some((filename, target)) => NodeKind::ExternalLink { filename, target },
            None => NodeKind::DanglingLink {
                link_kind: "external".to_string(),
                target: None,
            },
        },
    }
}

fn read_link_val_bytes(parent: &Group, name: &str) -> Option<Vec<u8>> {
    let cname = CString::new(name).ok()?;
    let loc_id = parent.id();
    let mut info = std::mem::MaybeUninit::<H5L_info_t>::uninit();
    // SAFETY: loc_id is a valid open HDF5 group handle and cname is NUL-terminated.
    let rc = unsafe { H5Lget_info(loc_id, cname.as_ptr(), info.as_mut_ptr(), H5P_DEFAULT) };
    if rc < 0 {
        return None;
    }
    let mut info = unsafe { info.assume_init() };
    let val_size = unsafe { *info.u.val_size() };
    if val_size == 0 {
        return None;
    }
    let mut buf = vec![0u8; val_size];
    // SAFETY: buf is allocated to exact val_size returned by H5Lget_info.
    let rc2 = unsafe {
        H5Lget_val(
            loc_id,
            cname.as_ptr(),
            buf.as_mut_ptr() as *mut c_void,
            val_size,
            H5P_DEFAULT,
        )
    };
    if rc2 < 0 {
        return None;
    }
    Some(buf)
}

fn read_soft_link_target(parent: &Group, name: &str) -> Option<String> {
    let buf = read_link_val_bytes(parent, name)?;
    let cstr = CStr::from_bytes_until_nul(&buf).ok()?;
    Some(cstr.to_string_lossy().into_owned())
}

fn read_external_link_target(parent: &Group, name: &str) -> Option<(String, String)> {
    let buf = read_link_val_bytes(parent, name)?;
    let mut flags: c_uint = 0;
    let mut filename_ptr: *const c_char = std::ptr::null();
    let mut obj_path_ptr: *const c_char = std::ptr::null();
    // SAFETY: buf contains a valid external link value of length buf.len().
    let rc = unsafe {
        H5Lunpack_elink_val(
            buf.as_ptr() as *const c_void,
            buf.len(),
            &mut flags,
            &mut filename_ptr,
            &mut obj_path_ptr,
        )
    };
    if rc < 0 || filename_ptr.is_null() || obj_path_ptr.is_null() {
        return None;
    }
    let filename = unsafe { CStr::from_ptr(filename_ptr) }
        .to_string_lossy()
        .into_owned();
    let target = unsafe { CStr::from_ptr(obj_path_ptr) }
        .to_string_lossy()
        .into_owned();
    Some((filename, target))
}

fn check_not_netcdf3(path: &Path) -> Result<()> {
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return Ok(()),
    };
    let mut magic = [0u8; 4];
    let n = f.read(&mut magic).unwrap_or(0);
    if n == 4 && matches!(&magic, b"CDF\x01" | b"CDF\x02" | b"CDF\x05") {
        bail!(
            "'{}' is a NetCDF-3 (classic/64-bit) file, not HDF5 — only HDF5 and NetCDF-4 files are supported",
            path.display()
        );
    }
    Ok(())
}

/// Helper for checking if a path points to a Group, Dataset, or Link.
pub fn open_location(handle: &H5Handle, path: &str) -> Result<Location> {
    let norm = normalize_h5_path(path);
    match handle.classify_exact(&norm)? {
        NodeKind::Group => Ok((*handle.open_group_exact(&norm)?).clone()),
        NodeKind::Dataset => {
            let ds = handle.open_dataset_exact(&norm)?;
            let container: &hdf5::Container = &ds;
            let loc: &Location = container;
            Ok(loc.clone())
        }
        _ => bail!("'{norm}' is not a group or dataset"),
    }
}
