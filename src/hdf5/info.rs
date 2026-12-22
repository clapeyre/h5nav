use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use hdf5::plist::dataset_create::Layout;
use hdf5::{Group, LinkType};
use serde::Serialize;

use super::{AttrInfo, H5Handle, NodeKind, classify_dataset_type, classify_link, filter_family};
use crate::format::{format_system_time_utc, join_h5_path};

pub const DEFAULT_INFO_MAX_NODES: usize = 250_000;

#[derive(Clone, Debug, Serialize)]
pub struct DatasetSummary {
    pub path: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub logical_bytes: u64,
    pub storage_bytes: u64,
    pub filters: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FileInfo {
    pub file_path: String,
    pub file_size_bytes: u64,
    pub modified: Option<String>,
    pub mode: String,
    pub hdf5_version: String,
    pub num_groups: usize,
    pub num_datasets: usize,
    pub num_soft_links: usize,
    pub num_external_links: usize,
    pub num_dangling_links: usize,
    pub total_attrs: usize,
    pub max_depth: usize,
    pub total_logical_bytes: u64,
    pub total_storage_bytes: u64,
    pub compression_ratio: Option<f64>,
    pub layouts: BTreeMap<String, usize>,
    pub filters: BTreeMap<String, usize>,
    pub dtypes: BTreeMap<String, usize>,
    pub root_attrs: Vec<AttrInfo>,
    pub largest_datasets: Vec<DatasetSummary>,
    pub truncated: bool,
}

/// Perform a metadata-only recursive walk of the HDF5 file (never reads dataset payloads
/// and never follows soft or external links to avoid cycles).
/// Returns `Ok(None)` if cancelled via `cancel`.
pub fn scan_file_info(
    handle: &H5Handle,
    top_n: usize,
    max_nodes: usize,
    cancel: &AtomicBool,
) -> Result<Option<FileInfo>> {
    let fs_meta = fs::metadata(&handle.path).ok();
    let file_size_bytes = fs_meta
        .as_ref()
        .map(|m| m.len())
        .unwrap_or_else(|| handle.file.size());
    let modified = fs_meta
        .and_then(|m| m.modified().ok())
        .and_then(format_system_time_utc);

    let root_attrs = handle.read_attrs("/").unwrap_or_default();

    let mut info = FileInfo {
        file_path: handle.path.display().to_string(),
        file_size_bytes,
        modified,
        mode: handle.mode.label().to_string(),
        hdf5_version: H5Handle::hdf5_version(),
        num_groups: 0,
        num_datasets: 0,
        num_soft_links: 0,
        num_external_links: 0,
        num_dangling_links: 0,
        total_attrs: root_attrs.len(),
        max_depth: 0,
        total_logical_bytes: 0,
        total_storage_bytes: 0,
        compression_ratio: None,
        layouts: BTreeMap::new(),
        filters: BTreeMap::new(),
        dtypes: BTreeMap::new(),
        root_attrs,
        largest_datasets: Vec::new(),
        truncated: false,
    };

    let mut visited = 0usize;
    let mut datasets: Vec<DatasetSummary> = Vec::new();
    let root = handle.file.as_group()?;
    let finished = walk_group(
        &root,
        "/",
        0,
        max_nodes,
        cancel,
        &mut visited,
        &mut info,
        &mut datasets,
    );
    if !finished {
        return Ok(None);
    }

    if info.total_storage_bytes > 0 && info.total_logical_bytes > 0 {
        info.compression_ratio =
            Some(info.total_logical_bytes as f64 / info.total_storage_bytes as f64);
    }

    datasets.sort_by(|a, b| {
        b.logical_bytes
            .cmp(&a.logical_bytes)
            .then_with(|| b.storage_bytes.cmp(&a.storage_bytes))
            .then_with(|| a.path.cmp(&b.path))
    });
    datasets.truncate(top_n);
    info.largest_datasets = datasets;

    Ok(Some(info))
}

#[allow(clippy::too_many_arguments)]
fn walk_group(
    group: &Group,
    group_path: &str,
    depth: usize,
    max_nodes: usize,
    cancel: &AtomicBool,
    visited: &mut usize,
    info: &mut FileInfo,
    datasets: &mut Vec<DatasetSummary>,
) -> bool {
    let mut entries: Vec<(String, LinkType)> = Vec::new();
    if group
        .iter_visit_default(|name, link_info| {
            entries.push((name.to_string(), link_info.link_type));
            Ok(())
        })
        .is_err()
    {
        return true;
    }

    for (name, link_type) in entries {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        if *visited >= max_nodes {
            info.truncated = true;
            return true;
        }
        *visited += 1;

        let child_depth = depth + 1;
        if child_depth > info.max_depth {
            info.max_depth = child_depth;
        }
        let child_path = join_h5_path(group_path, &name);
        match classify_link(group, &name, link_type) {
            NodeKind::Group => {
                info.num_groups += 1;
                if let Ok(sub) = group.group(&name) {
                    info.total_attrs += sub.attr_names().map(|a| a.len()).unwrap_or(0);
                    if !walk_group(
                        &sub,
                        &child_path,
                        child_depth,
                        max_nodes,
                        cancel,
                        visited,
                        info,
                        datasets,
                    ) {
                        return false;
                    }
                }
            }
            NodeKind::Dataset => {
                info.num_datasets += 1;
                if let Ok(ds) = group.dataset(&name) {
                    let shape = ds.shape();
                    let num_elems = if shape.is_empty() {
                        1
                    } else {
                        shape.iter().copied().fold(1usize, usize::saturating_mul)
                    };
                    let (dtype_label, elem_size, _, _, _) = classify_dataset_type(&ds);
                    let logical_bytes = (num_elems as u64).saturating_mul(elem_size as u64);
                    let storage_bytes = ds.storage_size();
                    info.total_logical_bytes =
                        info.total_logical_bytes.saturating_add(logical_bytes);
                    info.total_storage_bytes =
                        info.total_storage_bytes.saturating_add(storage_bytes);
                    info.total_attrs += ds.attr_names().map(|a| a.len()).unwrap_or(0);

                    let layout_name = match ds.layout() {
                        Layout::Compact => "Compact",
                        Layout::Contiguous => "Contiguous",
                        Layout::Chunked => "Chunked",
                        Layout::Virtual => "Virtual",
                    };
                    *info.layouts.entry(layout_name.to_string()).or_insert(0) += 1;
                    *info.dtypes.entry(dtype_label.clone()).or_insert(0) += 1;

                    let mut ds_filters = Vec::new();
                    for f in ds.filters() {
                        let fam = filter_family(&f);
                        *info.filters.entry(fam.clone()).or_insert(0) += 1;
                        ds_filters.push(fam);
                    }

                    datasets.push(DatasetSummary {
                        path: child_path,
                        dtype: dtype_label,
                        shape,
                        logical_bytes,
                        storage_bytes,
                        filters: ds_filters,
                    });
                }
            }
            NodeKind::SoftLink { .. } => {
                info.num_soft_links += 1;
            }
            NodeKind::ExternalLink { .. } => {
                info.num_external_links += 1;
            }
            NodeKind::DanglingLink { .. } => {
                info.num_dangling_links += 1;
            }
            NodeKind::Other { .. } => {}
        }
    }
    true
}
