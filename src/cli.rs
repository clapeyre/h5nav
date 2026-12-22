use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand, ValueEnum};

use crate::export::{ExportFormat, default_export_name, export_dataset};
use crate::format::{format_bytes, format_sci, format_shape, render_bar};
use crate::hdf5::info::{DEFAULT_INFO_MAX_NODES, scan_file_info};
use crate::hdf5::preview::{PreviewData, PreviewRequest, read_preview};
use crate::hdf5::stats::{compute_histogram, compute_stats};
use crate::hdf5::{H5Handle, NodeKind, OpenMode};

#[derive(Parser, Debug)]
#[command(
    name = "h5nav",
    version,
    about = "Fast interactive TUI and CLI for exploring HDF5 files on local and remote machines",
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// HDF5 file to open in the interactive TUI (opens a file picker if omitted)
    pub file: Option<PathBuf>,

    /// Open file in read-write mode (enables deleting groups/datasets in the TUI)
    #[arg(short, long)]
    pub write: bool,

    /// Force ASCII-only box drawing and symbols (useful on legacy SSH terminals)
    #[arg(long)]
    pub ascii: bool,

    /// Disable mouse capture in the interactive TUI
    #[arg(long)]
    pub no_mouse: bool,

    /// Hide the top file-info summary banner on TUI startup (toggle anytime with 'i')
    #[arg(long)]
    pub no_info: bool,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Print file-level summary information (h5info-style metadata overview)
    Info {
        /// HDF5 file path
        file: PathBuf,
        /// Number of largest datasets to list
        #[arg(long, default_value_t = 5)]
        top: usize,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Print the hierarchical tree of an HDF5 file
    Tree {
        /// HDF5 file path
        file: PathBuf,
        /// Root path inside the HDF5 file
        #[arg(default_value = "/")]
        path: String,
        /// Maximum recursion depth (unlimited if omitted)
        #[arg(long)]
        depth: Option<usize>,
        /// Use ASCII tree connectors
        #[arg(long)]
        ascii: bool,
    },
    /// List direct children of a group
    Ls {
        /// HDF5 file path
        file: PathBuf,
        /// Group path inside the HDF5 file
        #[arg(default_value = "/")]
        path: String,
        /// Show detailed metadata columns
        #[arg(short = 'l', long)]
        long: bool,
    },
    /// Display HDF5 attributes on a group or dataset
    Attrs {
        /// HDF5 file path
        file: PathBuf,
        /// Object path inside the HDF5 file
        #[arg(default_value = "/")]
        path: String,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute streaming summary statistics for a numeric dataset
    Stats {
        /// HDF5 file path
        file: PathBuf,
        /// Dataset path inside the HDF5 file
        path: String,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute histogram / PDF for a numeric dataset
    Pdf {
        /// HDF5 file path
        file: PathBuf,
        /// Dataset path inside the HDF5 file
        path: String,
        /// Number of histogram buckets
        #[arg(long, default_value_t = 10)]
        bins: usize,
        /// Use ASCII histogram bars
        #[arg(long)]
        ascii: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Print dataset contents
    Cat {
        /// HDF5 file path
        file: PathBuf,
        /// Dataset path inside the HDF5 file
        path: String,
        /// Maximum number of elements/rows to display
        #[arg(long)]
        head: Option<usize>,
    },
    /// Export a dataset to NumPy (.npy) or plain text (.txt)
    Dump {
        /// HDF5 file path
        file: PathBuf,
        /// Dataset path inside the HDF5 file
        path: String,
        /// Output file path (defaults to <dataset_name>.<ext>)
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Output format
        #[arg(short, long, value_enum, default_value_t = CliExportFormat::Npy)]
        format: CliExportFormat,
    },
    /// Delete a group or dataset in-place (opens file read-write)
    Rm {
        /// HDF5 file path
        file: PathBuf,
        /// Group or dataset path to delete
        path: String,
        /// Skip confirmation prompt
        #[arg(short = 'y', long)]
        yes: bool,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum CliExportFormat {
    Npy,
    Txt,
}

impl From<CliExportFormat> for ExportFormat {
    fn from(v: CliExportFormat) -> Self {
        match v {
            CliExportFormat::Npy => ExportFormat::Npy,
            CliExportFormat::Txt => ExportFormat::Txt,
        }
    }
}

pub fn run_subcommand(cmd: Commands) -> Result<()> {
    match cmd {
        Commands::Info { file, top, json } => cmd_info(&file, top, json),
        Commands::Tree {
            file,
            path,
            depth,
            ascii,
        } => cmd_tree(&file, &path, depth, ascii),
        Commands::Ls { file, path, long } => cmd_ls(&file, &path, long),
        Commands::Attrs { file, path, json } => cmd_attrs(&file, &path, json),
        Commands::Stats { file, path, json } => cmd_stats(&file, &path, json),
        Commands::Pdf {
            file,
            path,
            bins,
            ascii,
            json,
        } => cmd_pdf(&file, &path, bins, ascii, json),
        Commands::Cat { file, path, head } => cmd_cat(&file, &path, head),
        Commands::Dump {
            file,
            path,
            output,
            format,
        } => cmd_dump(&file, &path, output, format.into()),
        Commands::Rm { file, path, yes } => cmd_rm(&file, &path, yes),
    }
}

fn cmd_info(file: &PathBuf, top: usize, json: bool) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let cancel = AtomicBool::new(false);
    let info =
        scan_file_info(&handle, top, DEFAULT_INFO_MAX_NODES, &cancel)?.expect("non-cancelled scan");

    if json {
        println!("{}", serde_json::to_string_pretty(&info)?);
        return Ok(());
    }

    println!("File:       {}", info.file_path);
    println!(
        "Size:       {} ({} bytes)",
        format_bytes(info.file_size_bytes),
        info.file_size_bytes
    );
    if let Some(m) = &info.modified {
        println!("Modified:   {m}");
    }
    println!(
        "Mode:       {}    HDF5 lib: {}",
        info.mode, info.hdf5_version
    );
    println!();
    println!(
        "Objects:    {} groups, {} datasets, {} soft links, {} external links, {} dangling",
        info.num_groups,
        info.num_datasets,
        info.num_soft_links,
        info.num_external_links,
        info.num_dangling_links
    );
    println!(
        "Max depth:  {}    Attributes: {}",
        info.max_depth, info.total_attrs
    );
    let ratio_str = info
        .compression_ratio
        .map(|r| format!("{r:.2}x"))
        .unwrap_or_else(|| "n/a".to_string());
    println!(
        "Data size:  {} raw -> {} on disk ({ratio_str})",
        format_bytes(info.total_logical_bytes),
        format_bytes(info.total_storage_bytes)
    );
    if !info.layouts.is_empty() {
        let items: Vec<String> = info
            .layouts
            .iter()
            .map(|(k, v)| format!("{k}: {v}"))
            .collect();
        println!("Layouts:    {}", items.join(", "));
    }
    if !info.filters.is_empty() {
        let items: Vec<String> = info
            .filters
            .iter()
            .map(|(k, v)| format!("{k}: {v}"))
            .collect();
        println!("Filters:    {}", items.join(", "));
    }
    if !info.dtypes.is_empty() {
        let items: Vec<String> = info
            .dtypes
            .iter()
            .map(|(k, v)| format!("{k}: {v}"))
            .collect();
        println!("Dtypes:     {}", items.join(", "));
    }
    if info.truncated {
        println!("Note:       scan truncated at {DEFAULT_INFO_MAX_NODES} objects");
    }

    if !info.root_attrs.is_empty() {
        println!("\nRoot attributes:");
        for a in &info.root_attrs {
            println!(
                "  {} ({} {}): {}",
                a.name,
                a.dtype,
                format_shape(&a.shape),
                a.value
            );
        }
    }

    if !info.largest_datasets.is_empty() {
        println!("\nLargest datasets:");
        for ds in &info.largest_datasets {
            let filters = if ds.filters.is_empty() {
                String::new()
            } else {
                format!(" [{}]", ds.filters.join(","))
            };
            println!(
                "  {:<36} {:<12} {:<14} {:>10} (disk {}){filters}",
                ds.path,
                ds.dtype,
                format_shape(&ds.shape),
                format_bytes(ds.logical_bytes),
                format_bytes(ds.storage_bytes),
            );
        }
    }

    Ok(())
}

fn cmd_tree(file: &PathBuf, raw_path: &str, max_depth: Option<usize>, ascii: bool) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let root = handle.resolve_path(raw_path)?;
    let kind = handle.classify_exact(&root)?;
    if kind != NodeKind::Group {
        bail!("'{root}' is not a group");
    }
    println!("{root}");
    print_tree_recursive(&handle, &root, "", 0, max_depth, ascii)?;
    Ok(())
}

fn print_tree_recursive(
    handle: &H5Handle,
    group_path: &str,
    prefix: &str,
    depth: usize,
    max_depth: Option<usize>,
    ascii: bool,
) -> Result<()> {
    if let Some(max) = max_depth
        && depth >= max
    {
        return Ok(());
    }
    let children = handle.list_children(group_path)?;
    let count = children.len();
    for (idx, child) in children.into_iter().enumerate() {
        let is_last = idx + 1 == count;
        let branch = if ascii {
            if is_last { "`-- " } else { "|-- " }
        } else if is_last {
            "└── "
        } else {
            "├── "
        };
        let next_prefix = if ascii {
            if is_last {
                format!("{prefix}    ")
            } else {
                format!("{prefix}|   ")
            }
        } else if is_last {
            format!("{prefix}    ")
        } else {
            format!("{prefix}│   ")
        };

        match child.kind {
            NodeKind::Group => {
                println!("{prefix}{branch}{}/", child.name);
                print_tree_recursive(
                    handle,
                    &child.path,
                    &next_prefix,
                    depth + 1,
                    max_depth,
                    ascii,
                )?;
            }
            NodeKind::Dataset => {
                let dt = child.dtype.as_deref().unwrap_or("?");
                let sh = child
                    .shape
                    .as_deref()
                    .map(format_shape)
                    .unwrap_or_else(|| "?".to_string());
                println!("{prefix}{branch}{}  [{dt} {sh}]", child.name);
            }
            NodeKind::SoftLink { target } => {
                let arrow = if ascii { "->" } else { "→" };
                println!("{prefix}{branch}{} {arrow} {target}", child.name);
            }
            NodeKind::ExternalLink { filename, target } => {
                let arrow = if ascii { "=>" } else { "⇒" };
                println!(
                    "{prefix}{branch}{} {arrow} {filename}::{target}",
                    child.name
                );
            }
            NodeKind::DanglingLink { link_kind, .. } => {
                println!("{prefix}{branch}{} [dangling {link_kind} link]", child.name);
            }
            NodeKind::Other { detail } => {
                println!("{prefix}{branch}{} [{detail}]", child.name);
            }
        }
    }
    Ok(())
}

fn cmd_ls(file: &PathBuf, raw_path: &str, long: bool) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let path = handle.resolve_path(raw_path)?;
    let children = handle.list_children(&path)?;

    if !long {
        let mut names: Vec<String> = children
            .into_iter()
            .map(|c| match c.kind {
                NodeKind::Group => format!("{}/", c.name),
                _ => c.name,
            })
            .collect();
        names.sort();
        if !names.is_empty() {
            println!("{}", names.join(" "));
        }
        return Ok(());
    }

    for c in children {
        match c.kind {
            NodeKind::Group => {
                let count = c.child_count.unwrap_or(0);
                println!(
                    "{:<12} {:<16} {:>10}  {}/ ({} items)",
                    "group", "-", "-", c.name, count
                );
            }
            NodeKind::Dataset => {
                let dt = c.dtype.as_deref().unwrap_or("?");
                let sh = c
                    .shape
                    .as_deref()
                    .map(format_shape)
                    .unwrap_or_else(|| "?".to_string());
                let size = c
                    .logical_bytes
                    .map(format_bytes)
                    .unwrap_or_else(|| "-".to_string());
                println!("{dt:<12} {sh:<16} {size:>10}  {}", c.name);
            }
            NodeKind::SoftLink { target } => {
                println!(
                    "{:<12} {:<16} {:>10}  {} -> {target}",
                    "softlink", "-", "-", c.name
                );
            }
            NodeKind::ExternalLink { filename, target } => {
                println!(
                    "{:<12} {:<16} {:>10}  {} => {filename}::{target}",
                    "extlink", "-", "-", c.name
                );
            }
            NodeKind::DanglingLink { link_kind, .. } => {
                println!(
                    "{:<12} {:<16} {:>10}  {} (dangling)",
                    link_kind, "-", "-", c.name
                );
            }
            NodeKind::Other { detail } => {
                println!("{detail:<12} {:<16} {:>10}  {}", "-", "-", c.name);
            }
        }
    }
    Ok(())
}

fn cmd_attrs(file: &PathBuf, raw_path: &str, json: bool) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let path = handle.resolve_path(raw_path)?;
    let attrs = handle.read_attrs(&path)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&attrs)?);
        return Ok(());
    }
    if attrs.is_empty() {
        println!("No attributes on '{path}'");
        return Ok(());
    }
    for a in attrs {
        println!(
            "{} ({} {}): {}",
            a.name,
            a.dtype,
            format_shape(&a.shape),
            a.value
        );
    }
    Ok(())
}

fn cmd_stats(file: &PathBuf, raw_path: &str, json: bool) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let path = handle.resolve_path(raw_path)?;
    let meta = handle.dataset_meta(&path)?;
    let cancel = AtomicBool::new(false);
    let stats = compute_stats(&handle, &path, &cancel)?.expect("non-cancelled scan");

    if json {
        let payload = serde_json::json!({
            "meta": meta,
            "stats": stats,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("Dataset:  {path}");
    println!(
        "Type:     {}    Shape: {} ({} elements)",
        meta.dtype_label,
        format_shape(&meta.shape),
        meta.num_elements
    );
    let filters = if meta.filters.is_empty() {
        "none".to_string()
    } else {
        meta.filters.join(", ")
    };
    println!(
        "Storage:  {} | {} raw / {} disk | Filters: {filters}",
        meta.layout,
        format_bytes(meta.logical_bytes),
        format_bytes(meta.storage_bytes)
    );
    println!();
    println!("Type         mean +/- std*2             [        min, max        ] (Shape)");
    println!("{}", "-".repeat(76));
    let mean = stats
        .mean
        .map(format_sci)
        .unwrap_or_else(|| "     Undef".to_string());
    let std2 = stats
        .std2
        .map(format_sci)
        .unwrap_or_else(|| "     Undef".to_string());
    let min = stats
        .min
        .map(format_sci)
        .unwrap_or_else(|| "     Undef".to_string());
    let max = stats
        .max
        .map(format_sci)
        .unwrap_or_else(|| "     Undef".to_string());
    println!(
        "{:<10} {} +/- {} [{}, {}] {}",
        stats.dtype,
        mean,
        std2,
        min,
        max,
        format_shape(&stats.shape)
    );
    if stats.nan_count > 0 || stats.inf_count > 0 {
        println!("NaN: {}    Inf: {}", stats.nan_count, stats.inf_count);
    }
    Ok(())
}

fn cmd_pdf(file: &PathBuf, raw_path: &str, bins: usize, ascii: bool, json: bool) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let path = handle.resolve_path(raw_path)?;
    let cancel = AtomicBool::new(false);
    let hist = compute_histogram(&handle, &path, bins, &cancel)?.expect("non-cancelled scan");

    if json {
        println!("{}", serde_json::to_string_pretty(&hist)?);
        return Ok(());
    }

    let max_count = hist.counts.iter().copied().max().unwrap_or(0);
    println!(
        "Dataset: {path}  ({} buckets, {} values)",
        hist.counts.len(),
        hist.total
    );
    println!(
        "Range:   [ {}, {} ]",
        format_sci(hist.min).trim(),
        format_sci(hist.max).trim()
    );
    println!("{}", "-".repeat(72));
    for i in 0..hist.counts.len() {
        let lo = hist.edges[i];
        let hi = hist.edges[i + 1];
        let c = hist.counts[i];
        let bar = render_bar(c, max_count, 32, false, ascii);
        println!("[{:>10.3e}, {:>10.3e}] | {:<32} {c}", lo, hi, bar);
    }
    Ok(())
}

fn cmd_cat(file: &PathBuf, raw_path: &str, head: Option<usize>) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let path = handle.resolve_path(raw_path)?;
    let meta = handle.dataset_meta(&path)?;
    let limit = head.unwrap_or(usize::MAX);

    let max_rows = if meta.shape.len() >= 2 {
        limit.min(meta.shape[0].max(1))
    } else {
        limit.min(meta.num_elements.max(1))
    };
    let max_cols = if meta.shape.len() >= 2 {
        meta.shape[meta.shape.len() - 1].max(1)
    } else {
        1
    };

    let req = PreviewRequest::for_shape(&meta.shape, max_rows.min(100_000), max_cols.min(100_000));
    match read_preview(&handle, &path, &req)? {
        PreviewData::Empty => {}
        PreviewData::Scalar(v) => println!("{v}"),
        PreviewData::Strings { values, .. } => {
            for v in values {
                println!("{v}");
            }
        }
        PreviewData::Table1D { values, total, .. } => {
            println!("[{}]", values.join(" "));
            if values.len() < total {
                println!("... ({} of {total} elements shown)", values.len());
            }
        }
        PreviewData::Matrix2D { rows, .. } => {
            for row in rows {
                println!("{}", row.join(" "));
            }
        }
        PreviewData::Compound { fields, rows, .. } => {
            println!("{}", fields.join("\t"));
            for row in rows {
                println!("{}", row.join("\t"));
            }
        }
        PreviewData::Unsupported(msg) => {
            bail!("{msg}");
        }
    }
    Ok(())
}

fn cmd_dump(
    file: &PathBuf,
    raw_path: &str,
    output: Option<PathBuf>,
    format: ExportFormat,
) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadOnly)?;
    let path = handle.resolve_path(raw_path)?;
    let out_path = output.unwrap_or_else(|| PathBuf::from(default_export_name(&path, format)));
    export_dataset(&handle, &path, &out_path, format)?;
    println!("Saved {}", out_path.display());
    Ok(())
}

fn cmd_rm(file: &PathBuf, raw_path: &str, yes: bool) -> Result<()> {
    let handle = H5Handle::open(file, OpenMode::ReadWrite)?;
    let path = handle.resolve_path(raw_path)?;
    if path == "/" {
        bail!("Refusing to delete root group '/'");
    }
    if !yes {
        print!("Delete '{path}' from '{}'? [y/N] ", file.display());
        io::stdout().flush()?;
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            println!("Cancelled.");
            return Ok(());
        }
    }
    handle.unlink(&path)?;
    println!("Deleted {path}");
    Ok(())
}
