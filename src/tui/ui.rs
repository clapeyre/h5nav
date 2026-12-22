use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Modifier;
use ratatui::symbols::border;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};

use crate::format::{format_bytes, format_sci, format_shape, render_bar};
use crate::hdf5::info::FileInfo;
use crate::hdf5::preview::PreviewData;
use crate::hdf5::{NodeKind, OpenMode};

use super::app::{App, FocusPane, InspectorTab, LoadState, Modal};

pub fn render(f: &mut Frame, app: &mut App) {
    let area = f.area();
    app.layout_rects = Default::default();

    let banner_height = if app.show_info_banner { 3 } else { 0 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(banner_height),
            Constraint::Min(5),
            Constraint::Length(1),
        ])
        .split(area);

    render_header(f, app, chunks[0]);
    if app.show_info_banner {
        app.layout_rects.info_banner = chunks[1];
        render_info_banner(f, app, chunks[1]);
    }

    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
        .split(chunks[2]);

    app.layout_rects.tree_area = body[0];
    app.layout_rects.inspector_area = body[1];

    render_tree_pane(f, app, body[0]);
    render_inspector_pane(f, app, body[1]);
    render_footer(f, app, chunks[3]);

    if let Some(modal) = app.modal.clone() {
        render_modal(f, app, area, &modal);
    }
}

fn render_header(f: &mut Frame, app: &App, area: Rect) {
    let file_name = app
        .handle
        .as_ref()
        .and_then(|h| h.path.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "(no file)".to_string());
    let selected_path = app
        .tree
        .as_ref()
        .and_then(|t| t.selected_row())
        .map(|r| r.path.as_str())
        .unwrap_or("/");
    let mode_style = match app.mode {
        OpenMode::ReadOnly => app.theme.badge_ro,
        OpenMode::ReadWrite => app.theme.badge_rw,
    };

    let line = Line::from(vec![
        Span::styled(
            format!(" h5nav {} ", env!("CARGO_PKG_VERSION")),
            app.theme.header,
        ),
        Span::raw(" "),
        Span::styled(format!(" {file_name} "), app.theme.label),
        Span::styled(format!(" [{}] ", app.mode.label()), mode_style),
        Span::raw("  "),
        Span::styled(selected_path.to_string(), app.theme.value),
    ]);
    f.render_widget(Paragraph::new(line), area);
}

fn border_set(use_ascii: bool) -> border::Set<'static> {
    if use_ascii {
        border::Set {
            top_left: "+",
            top_right: "+",
            bottom_left: "+",
            bottom_right: "+",
            vertical_left: "|",
            vertical_right: "|",
            horizontal_top: "-",
            horizontal_bottom: "-",
        }
    } else {
        border::PLAIN
    }
}

fn bordered_block<'a>(
    use_ascii: bool,
    style: ratatui::style::Style,
    title: impl Into<ratatui::text::Line<'a>>,
) -> Block<'a> {
    Block::default()
        .borders(Borders::ALL)
        .border_set(border_set(use_ascii))
        .border_style(style)
        .title(title)
}

fn render_info_banner(f: &mut Frame, app: &App, area: Rect) {
    let block = bordered_block(
        app.caps.use_ascii,
        app.theme.dim,
        Span::styled(" File Info [i: hide | I: details] ", app.theme.dim),
    );
    let inner = block.inner(area);
    f.render_widget(block, area);

    let text = match &app.file_info {
        LoadState::Idle | LoadState::Loading => {
            Line::from(Span::styled(" Scanning file metadata...", app.theme.dim))
        }
        LoadState::Error(e) => {
            Line::from(Span::styled(format!(" Info error: {e}"), app.theme.error))
        }
        LoadState::Deferred { reason } => {
            Line::from(Span::styled(format!(" {reason}"), app.theme.dim))
        }
        LoadState::Ready(info) => {
            let ratio = info
                .compression_ratio
                .map(|r| format!("{r:.2}x"))
                .unwrap_or_else(|| "n/a".to_string());
            let filters = if info.filters.is_empty() {
                "none".to_string()
            } else {
                info.filters.keys().cloned().collect::<Vec<_>>().join(",")
            };
            let links = info.num_soft_links + info.num_external_links + info.num_dangling_links;
            Line::from(vec![
                Span::styled(" Size ", app.theme.label),
                Span::styled(format_bytes(info.file_size_bytes), app.theme.value),
                Span::styled(" | ", app.theme.dim),
                Span::styled(
                    format!(
                        "{} grp, {} ds, {} links, {} attrs",
                        info.num_groups, info.num_datasets, links, info.total_attrs
                    ),
                    app.theme.value,
                ),
                Span::styled(" | ", app.theme.dim),
                Span::styled(
                    format!(
                        "{} -> {} ({ratio}, filters: {filters})",
                        format_bytes(info.total_logical_bytes),
                        format_bytes(info.total_storage_bytes)
                    ),
                    app.theme.value,
                ),
            ])
        }
    };
    f.render_widget(Paragraph::new(text), inner);
}

fn render_tree_pane(f: &mut Frame, app: &mut App, area: Rect) {
    let border_style = if app.focus == FocusPane::Tree {
        app.theme.border_focused
    } else {
        app.theme.border_unfocused
    };
    let title = match app.tree.as_ref().map(|t| t.filter_query()).unwrap_or("") {
        "" => " Tree (/ to filter) ".to_string(),
        q => format!(" Tree [filter: {q}] "),
    };
    let block = bordered_block(app.caps.use_ascii, border_style, title);
    let inner = block.inner(area);
    app.layout_rects.tree_inner = inner;
    f.render_widget(block, area);

    let Some(tree) = app.tree.as_mut() else {
        f.render_widget(Paragraph::new("No file open. Press [o] to open."), inner);
        return;
    };

    let view_h = inner.height as usize;
    let view_w = inner.width as usize;
    tree.ensure_visible(view_h);
    let start = tree.scroll_offset();
    let selected = tree.selected_index();
    let sym = app.symbols;

    let mut lines: Vec<Line> = Vec::with_capacity(view_h);
    for (idx, row) in tree.rows().iter().enumerate().skip(start).take(view_h) {
        let is_sel = idx == selected;
        let indent = "  ".repeat(row.depth);

        // Visually hint leading whitespace in CGNS/AVBP names without altering the underlying name.
        let leading_spaces = row.name.len() - row.name.trim_start_matches(' ').len();
        let display_name = if leading_spaces > 0 {
            format!(
                "{}{}",
                sym.bullet.repeat(leading_spaces),
                &row.name[leading_spaces..]
            )
        } else {
            row.name.clone()
        };

        let (prefix, suffix, name_style) = match &row.kind {
            NodeKind::Group => {
                let marker = if row.is_expanded {
                    sym.expanded
                } else {
                    sym.collapsed
                };
                let count = row
                    .child_count
                    .map(|c| format!(" [{c}]"))
                    .unwrap_or_default();
                let label = if row.path == "/" {
                    format!("{marker} /")
                } else {
                    format!("{marker} {display_name}/")
                };
                (label, count, app.theme.group)
            }
            NodeKind::Dataset => {
                let dt = row.dtype.as_deref().unwrap_or("");
                let sh = row.shape.as_deref().map(format_shape).unwrap_or_default();
                let suffix = if !dt.is_empty() || !sh.is_empty() {
                    format!("  {dt} {sh}")
                } else {
                    String::new()
                };
                (format!("  {display_name}"), suffix, app.theme.dataset)
            }
            NodeKind::SoftLink { target } => (
                format!("  {display_name}"),
                format!(" {} {target}", sym.soft_arrow),
                app.theme.link,
            ),
            NodeKind::ExternalLink { filename, target } => (
                format!("  {display_name}"),
                format!(" {} {filename}::{target}", sym.ext_arrow),
                app.theme.link,
            ),
            NodeKind::DanglingLink { link_kind, .. } => (
                format!("  {display_name}"),
                format!(" [dangling {link_kind}]"),
                app.theme.dangling,
            ),
            NodeKind::Other { detail } => (
                format!("  {display_name}"),
                format!(" [{detail}]"),
                app.theme.dim,
            ),
        };

        let left = format!("{indent}{prefix}");
        let left_len = left.chars().count();
        let suf_len = suffix.chars().count();
        let gap = if left_len + suf_len < view_w {
            " ".repeat(view_w - left_len - suf_len)
        } else {
            " ".to_string()
        };

        if is_sel {
            let line = Line::from(Span::styled(
                format!("{left}{gap}{suffix}"),
                app.theme.selected,
            ));
            lines.push(line);
        } else {
            let line = Line::from(vec![
                Span::styled(left, name_style),
                Span::raw(gap),
                Span::styled(suffix, app.theme.dim),
            ]);
            lines.push(line);
        }
    }

    f.render_widget(Paragraph::new(lines), inner);
}

fn render_inspector_pane(f: &mut Frame, app: &mut App, area: Rect) {
    let border_style = if app.focus == FocusPane::Inspector {
        app.theme.border_focused
    } else {
        app.theme.border_unfocused
    };
    let block = bordered_block(app.caps.use_ascii, border_style, " Inspector ");
    let inner = block.inner(area);
    app.layout_rects.inspector_inner = inner;
    f.render_widget(block, area);

    let Some(row) = app.tree.as_ref().and_then(|t| t.selected_row()).cloned() else {
        return;
    };

    match row.kind {
        NodeKind::Group if row.path == "/" => {
            render_root_inspector(f, app, inner);
        }
        NodeKind::Group => {
            render_group_inspector(f, app, inner, &row.path);
        }
        NodeKind::Dataset => {
            render_dataset_inspector(f, app, inner);
        }
        NodeKind::SoftLink { target } => {
            let lines = vec![
                Line::from(vec![
                    Span::styled("Soft Link: ", app.theme.label),
                    Span::styled(row.path, app.theme.value),
                ]),
                Line::from(vec![
                    Span::styled("Target:    ", app.theme.label),
                    Span::styled(target, app.theme.link),
                ]),
                Line::from(""),
                Line::from(Span::styled(
                    "Links are not followed automatically to prevent cycles.",
                    app.theme.dim,
                )),
            ];
            f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
        }
        NodeKind::ExternalLink { filename, target } => {
            let lines = vec![
                Line::from(vec![
                    Span::styled("External Link: ", app.theme.label),
                    Span::styled(row.path, app.theme.value),
                ]),
                Line::from(vec![
                    Span::styled("File:          ", app.theme.label),
                    Span::styled(filename, app.theme.link),
                ]),
                Line::from(vec![
                    Span::styled("Target:        ", app.theme.label),
                    Span::styled(target, app.theme.link),
                ]),
            ];
            f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
        }
        NodeKind::DanglingLink { link_kind, .. } => {
            let lines = vec![
                Line::from(vec![
                    Span::styled("Dangling Link: ", app.theme.error),
                    Span::styled(row.path, app.theme.value),
                ]),
                Line::from(format!("Link kind: {link_kind}")),
            ];
            f.render_widget(Paragraph::new(lines), inner);
        }
        NodeKind::Other { detail } => {
            f.render_widget(Paragraph::new(format!("{} ({detail})", row.path)), inner);
        }
    }
}

fn render_root_inspector(f: &mut Frame, app: &App, area: Rect) {
    let lines = match &app.file_info {
        LoadState::Idle | LoadState::Loading => vec![
            Line::from(Span::styled("File Overview (h5info)", app.theme.label)),
            Line::from(""),
            Line::from(Span::styled("Scanning file metadata...", app.theme.dim)),
        ],
        LoadState::Error(e) => vec![Line::from(Span::styled(
            format!("Failed to scan file info: {e}"),
            app.theme.error,
        ))],
        LoadState::Deferred { reason } => vec![Line::from(reason.clone())],
        LoadState::Ready(info) => build_file_info_lines(app, info),
    };
    let scroll = app.inspector_scroll as u16;
    f.render_widget(
        Paragraph::new(lines)
            .scroll((scroll, 0))
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn build_file_info_lines(app: &App, info: &FileInfo) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    lines.push(Line::from(Span::styled(
        "File Overview (h5info)",
        app.theme.label,
    )));
    lines.push(Line::from(vec![
        Span::styled("  Path:     ", app.theme.dim),
        Span::styled(info.file_path.clone(), app.theme.value),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  Size:     ", app.theme.dim),
        Span::styled(
            format!(
                "{} ({} bytes)",
                format_bytes(info.file_size_bytes),
                info.file_size_bytes
            ),
            app.theme.value,
        ),
    ]));
    if let Some(m) = &info.modified {
        lines.push(Line::from(vec![
            Span::styled("  Modified: ", app.theme.dim),
            Span::styled(m.clone(), app.theme.value),
        ]));
    }
    lines.push(Line::from(vec![
        Span::styled("  Mode:     ", app.theme.dim),
        Span::styled(
            format!("{}    HDF5 lib: {}", info.mode, info.hdf5_version),
            app.theme.value,
        ),
    ]));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("Structure", app.theme.label)));
    lines.push(Line::from(format!(
        "  {} groups, {} datasets, {} soft, {} external, {} dangling",
        info.num_groups,
        info.num_datasets,
        info.num_soft_links,
        info.num_external_links,
        info.num_dangling_links
    )));
    lines.push(Line::from(format!(
        "  Max depth: {}    Attributes: {}",
        info.max_depth, info.total_attrs
    )));
    let ratio = info
        .compression_ratio
        .map(|r| format!("{r:.2}x"))
        .unwrap_or_else(|| "n/a".to_string());
    lines.push(Line::from(format!(
        "  Data: {} raw -> {} on disk ({ratio})",
        format_bytes(info.total_logical_bytes),
        format_bytes(info.total_storage_bytes)
    )));
    if !info.layouts.is_empty() {
        let s: Vec<String> = info
            .layouts
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        lines.push(Line::from(format!("  Layouts: {}", s.join("  "))));
    }
    if !info.filters.is_empty() {
        let s: Vec<String> = info
            .filters
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        lines.push(Line::from(format!("  Filters: {}", s.join("  "))));
    }
    if !info.dtypes.is_empty() {
        let s: Vec<String> = info
            .dtypes
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        lines.push(Line::from(format!("  Dtypes:  {}", s.join("  "))));
    }
    if info.truncated {
        lines.push(Line::from(Span::styled(
            "  Note: metadata scan truncated (file has >250k objects)",
            app.theme.warn,
        )));
    }

    if !info.root_attrs.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled("Root Attributes", app.theme.label)));
        for a in &info.root_attrs {
            lines.push(Line::from(vec![
                Span::styled(format!("  {} ", a.name), app.theme.value),
                Span::styled(
                    format!("({} {}): ", a.dtype, format_shape(&a.shape)),
                    app.theme.dim,
                ),
                Span::styled(a.value.clone(), app.theme.value),
            ]));
        }
    }

    if !info.largest_datasets.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Largest Datasets",
            app.theme.label,
        )));
        for ds in &info.largest_datasets {
            let filters = if ds.filters.is_empty() {
                String::new()
            } else {
                format!(" [{}]", ds.filters.join(","))
            };
            lines.push(Line::from(vec![
                Span::styled(format!("  {} ", ds.path), app.theme.dataset),
                Span::styled(
                    format!(
                        "{} {}  {} (disk {}){filters}",
                        ds.dtype,
                        format_shape(&ds.shape),
                        format_bytes(ds.logical_bytes),
                        format_bytes(ds.storage_bytes)
                    ),
                    app.theme.dim,
                ),
            ]));
        }
    }

    lines
}

fn render_group_inspector(f: &mut Frame, app: &App, area: Rect, group_path: &str) {
    let mut lines = Vec::new();
    lines.push(Line::from(vec![
        Span::styled("Group: ", app.theme.label),
        Span::styled(group_path.to_string(), app.theme.group),
    ]));

    let cached = app
        .tree
        .as_ref()
        .and_then(|t| t.cached_children(group_path));
    if let Some(children) = cached {
        let n_grp = children
            .iter()
            .filter(|c| c.kind == NodeKind::Group)
            .count();
        let n_ds = children
            .iter()
            .filter(|c| c.kind == NodeKind::Dataset)
            .count();
        lines.push(Line::from(format!(
            "Children: {} total ({n_grp} groups, {n_ds} datasets)",
            children.len()
        )));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled("Direct Members", app.theme.label)));
        for c in children {
            let detail = match &c.kind {
                NodeKind::Group => {
                    let cnt = c.child_count.unwrap_or(0);
                    format!("group ({cnt} items)")
                }
                NodeKind::Dataset => {
                    let dt = c.dtype.as_deref().unwrap_or("?");
                    let sh = c.shape.as_deref().map(format_shape).unwrap_or_default();
                    let sz = c.logical_bytes.map(format_bytes).unwrap_or_default();
                    format!("{dt} {sh}  {sz}")
                }
                NodeKind::SoftLink { target } => format!("soft -> {target}"),
                NodeKind::ExternalLink { filename, target } => {
                    format!("ext => {filename}::{target}")
                }
                NodeKind::DanglingLink { link_kind, .. } => format!("dangling {link_kind}"),
                NodeKind::Other { detail } => detail.clone(),
            };
            lines.push(Line::from(vec![
                Span::styled(format!("  {:<24} ", c.name), app.theme.value),
                Span::styled(detail, app.theme.dim),
            ]));
        }
    } else {
        lines.push(Line::from(Span::styled(
            "Expand group in tree (l / Enter) to load children.",
            app.theme.dim,
        )));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("Attributes", app.theme.label)));
    if app.current_attrs.is_empty() {
        lines.push(Line::from(Span::styled("  (none)", app.theme.dim)));
    } else {
        for a in &app.current_attrs {
            lines.push(Line::from(vec![
                Span::styled(format!("  {} ", a.name), app.theme.value),
                Span::styled(
                    format!("({} {}): ", a.dtype, format_shape(&a.shape)),
                    app.theme.dim,
                ),
                Span::styled(a.value.clone(), app.theme.value),
            ]));
        }
    }

    f.render_widget(
        Paragraph::new(lines)
            .scroll((app.inspector_scroll as u16, 0))
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_dataset_inspector(f: &mut Frame, app: &mut App, area: Rect) {
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(area);

    // Tab bar
    let labels = [" 1:Stats ", " 2:PDF ", " 3:Data ", " 4:Attrs "];
    let mut x = sections[0].x;
    let mut spans = Vec::new();
    for (idx, lbl) in labels.iter().enumerate() {
        let w = lbl.len() as u16;
        app.layout_rects.tab_rects[idx] = Rect {
            x,
            y: sections[0].y,
            width: w,
            height: 1,
        };
        let style = if app.inspector_tab.index() == idx {
            app.theme.tab_active
        } else {
            app.theme.tab_inactive
        };
        spans.push(Span::styled(*lbl, style));
        spans.push(Span::raw(" "));
        x = x.saturating_add(w + 1);
    }
    f.render_widget(Paragraph::new(Line::from(spans)), sections[0]);

    let sep: String = std::iter::repeat_n(app.symbols.hline, sections[1].width as usize).collect();
    f.render_widget(
        Paragraph::new(Span::styled(sep, app.theme.dim)),
        sections[1],
    );

    match app.inspector_tab {
        InspectorTab::Stats => render_stats_tab(f, app, sections[2]),
        InspectorTab::Histogram => render_histogram_tab(f, app, sections[2]),
        InspectorTab::Data => render_data_tab(f, app, sections[2]),
        InspectorTab::Attrs => render_attrs_tab(f, app, sections[2]),
    }
}

fn render_stats_tab(f: &mut Frame, app: &App, area: Rect) {
    let Some(meta) = &app.current_meta else {
        if let Some(err) = &app.preview_error {
            f.render_widget(
                Paragraph::new(Span::styled(err.clone(), app.theme.error)),
                area,
            );
        }
        return;
    };

    let ratio = meta
        .compression_ratio
        .map(|r| format!(" ({r:.2}x)"))
        .unwrap_or_default();
    let chunks_str = meta
        .chunks
        .as_deref()
        .map(format_shape)
        .unwrap_or_else(|| "-".to_string());
    let filters_str = if meta.filters.is_empty() {
        "none".to_string()
    } else {
        meta.filters.join(", ")
    };

    let mut lines = vec![
        Line::from(vec![
            Span::styled("Dataset: ", app.theme.label),
            Span::styled(meta.path.clone(), app.theme.value),
        ]),
        Line::from(vec![
            Span::styled("Type:    ", app.theme.dim),
            Span::styled(meta.dtype_label.clone(), app.theme.value),
            Span::styled("    Shape: ", app.theme.dim),
            Span::styled(
                format!(
                    "{}  [{} elements]",
                    format_shape(&meta.shape),
                    meta.num_elements
                ),
                app.theme.value,
            ),
        ]),
        Line::from(vec![
            Span::styled("Storage: ", app.theme.dim),
            Span::styled(
                format!(
                    "{} | {} raw / {} disk{ratio}",
                    meta.layout,
                    format_bytes(meta.logical_bytes),
                    format_bytes(meta.storage_bytes)
                ),
                app.theme.value,
            ),
        ]),
        Line::from(vec![
            Span::styled("Chunks:  ", app.theme.dim),
            Span::styled(chunks_str, app.theme.value),
            Span::styled("    Filters: ", app.theme.dim),
            Span::styled(filters_str, app.theme.value),
        ]),
        Line::from(""),
        Line::from(Span::styled("Statistics", app.theme.label)),
    ];

    if !meta.is_numeric {
        lines.push(Line::from(Span::styled(
            "  Statistics apply to numeric datasets only. Press [3] to view contents.",
            app.theme.dim,
        )));
    } else {
        match &app.current_stats {
            LoadState::Idle | LoadState::Loading => {
                lines.push(Line::from(Span::styled(
                    "  Computing statistics (streaming chunks)...",
                    app.theme.dim,
                )));
            }
            LoadState::Deferred { reason } => {
                lines.push(Line::from(Span::styled(
                    format!("  {reason}"),
                    app.theme.warn,
                )));
            }
            LoadState::Error(e) => {
                lines.push(Line::from(Span::styled(
                    format!("  Error: {e}"),
                    app.theme.error,
                )));
            }
            LoadState::Ready(cached) => {
                let s = &cached.stats;
                let min = s.min.map(format_sci).unwrap_or_else(|| "Undef".to_string());
                let max = s.max.map(format_sci).unwrap_or_else(|| "Undef".to_string());
                let mean = s
                    .mean
                    .map(format_sci)
                    .unwrap_or_else(|| "Undef".to_string());
                let std = s.std.map(format_sci).unwrap_or_else(|| "Undef".to_string());
                let std2 = s
                    .std2
                    .map(format_sci)
                    .unwrap_or_else(|| "Undef".to_string());

                lines.push(Line::from(format!("  min:     {min}    max:   {max}")));
                lines.push(Line::from(format!("  mean:    {mean}    std:   {std}")));
                lines.push(Line::from(format!(
                    "  +/-2s:   {std2}    valid: {} / {}",
                    s.valid_count, s.count
                )));
                lines.push(Line::from(format!(
                    "  NaN:     {}              Inf:   {}",
                    s.nan_count, s.inf_count
                )));

                if let Some(hist) = &cached.histogram {
                    lines.push(Line::from(""));
                    let scale = if app.histogram_log_scale {
                        "log"
                    } else {
                        "lin"
                    };
                    lines.push(Line::from(Span::styled(
                        format!(
                            "Distribution ({} bins, {scale}) [2:PDF | L:scale]",
                            hist.counts.len()
                        ),
                        app.theme.label,
                    )));
                    append_histogram_lines(app, hist, area.width as usize, 10, &mut lines);
                }
            }
        }
    }

    f.render_widget(
        Paragraph::new(lines)
            .scroll((app.inspector_scroll as u16, 0))
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_histogram_tab(f: &mut Frame, app: &App, area: Rect) {
    let mut lines = Vec::new();
    let scale = if app.histogram_log_scale {
        "log"
    } else {
        "linear"
    };
    lines.push(Line::from(Span::styled(
        format!(
            "Histogram ({} bins, {scale})  [+/-: bins | L: log scale]",
            app.histogram_bins
        ),
        app.theme.label,
    )));
    lines.push(Line::from(""));

    match &app.current_stats {
        LoadState::Idle => lines.push(Line::from(Span::styled(
            "No histogram available for this dataset.",
            app.theme.dim,
        ))),
        LoadState::Loading => lines.push(Line::from(Span::styled(
            "Computing histogram...",
            app.theme.dim,
        ))),
        LoadState::Deferred { reason } => {
            lines.push(Line::from(Span::styled(reason.clone(), app.theme.warn)));
        }
        LoadState::Error(e) => {
            lines.push(Line::from(Span::styled(
                format!("Error: {e}"),
                app.theme.error,
            )));
        }
        LoadState::Ready(cached) => {
            if let Some(hist) = &cached.histogram {
                lines.push(Line::from(format!(
                    "Range: [{}, {}]  Total finite: {}",
                    format_sci(hist.min).trim(),
                    format_sci(hist.max).trim(),
                    hist.total
                )));
                lines.push(Line::from(""));
                append_histogram_lines(
                    app,
                    hist,
                    area.width as usize,
                    hist.counts.len(),
                    &mut lines,
                );
            } else {
                lines.push(Line::from(Span::styled(
                    "Dataset has no finite values.",
                    app.theme.dim,
                )));
            }
        }
    }

    f.render_widget(
        Paragraph::new(lines).scroll((app.inspector_scroll as u16, 0)),
        area,
    );
}

fn append_histogram_lines(
    app: &App,
    hist: &crate::hdf5::HistogramResult,
    avail_width: usize,
    max_rows: usize,
    lines: &mut Vec<Line<'static>>,
) {
    let max_count = hist.counts.iter().copied().max().unwrap_or(0);
    let prefix_w = 24usize;
    let suffix_w = 10usize;
    let bar_w = avail_width.saturating_sub(prefix_w + suffix_w).clamp(8, 36);
    for i in 0..hist.counts.len().min(max_rows) {
        let lo = hist.edges[i];
        let hi = hist.edges[i + 1];
        let c = hist.counts[i];
        let bar = render_bar(
            c,
            max_count,
            bar_w,
            app.histogram_log_scale,
            app.caps.use_ascii,
        );
        lines.push(Line::from(vec![
            Span::styled(format!("  {lo:>9.2e}..{hi:>9.2e} "), app.theme.dim),
            Span::styled(format!("{bar:<bar_w$}"), app.theme.bar),
            Span::styled(format!(" {c}"), app.theme.value),
        ]));
    }
}

fn render_data_tab(f: &mut Frame, app: &App, area: Rect) {
    if let Some(err) = &app.preview_error {
        f.render_widget(
            Paragraph::new(Span::styled(
                format!("Preview error: {err}"),
                app.theme.error,
            ))
            .wrap(Wrap { trim: false }),
            area,
        );
        return;
    }
    let Some(data) = &app.preview_data else {
        f.render_widget(
            Paragraph::new(Span::styled("Loading preview...", app.theme.dim)),
            area,
        );
        return;
    };

    let mut lines = Vec::new();
    match data {
        PreviewData::Empty => {
            lines.push(Line::from(Span::styled("(empty dataset)", app.theme.dim)));
        }
        PreviewData::Scalar(v) => {
            lines.push(Line::from(Span::styled("Scalar value:", app.theme.label)));
            lines.push(Line::from(""));
            lines.push(Line::from(v.clone()));
        }
        PreviewData::Strings {
            start,
            total,
            values,
        } => {
            lines.push(Line::from(Span::styled(
                format!("Strings [{start}..{} of {total}]", start + values.len()),
                app.theme.label,
            )));
            for (i, v) in values.iter().enumerate() {
                lines.push(Line::from(vec![
                    Span::styled(format!("{:>6}: ", start + i), app.theme.dim),
                    Span::styled(v.clone(), app.theme.value),
                ]));
            }
        }
        PreviewData::Table1D {
            start,
            total,
            values,
        } => {
            lines.push(Line::from(Span::styled(
                format!(
                    "1D slice [{start}..{} of {total}]  (j/k or wheel to scroll)",
                    start + values.len()
                ),
                app.theme.label,
            )));
            let vbar = if app.caps.use_ascii { "|" } else { "│" };
            for (i, v) in values.iter().enumerate() {
                lines.push(Line::from(vec![
                    Span::styled(format!("{:>8} {vbar} ", start + i), app.theme.dim),
                    Span::styled(v.clone(), app.theme.value),
                ]));
            }
        }
        PreviewData::Matrix2D {
            shape,
            fixed_indices,
            row_axis,
            col_axis,
            row_offset,
            col_offset,
            rows,
        } => {
            let mut slice_desc = Vec::new();
            for (ax, &dim) in shape.iter().enumerate() {
                if ax == *row_axis {
                    slice_desc.push(format!("{row_offset}.."));
                } else if ax == *col_axis {
                    slice_desc.push(format!("{col_offset}.."));
                } else {
                    slice_desc.push(format!("{}/{dim}", fixed_indices[ax]));
                }
            }
            let hint = if shape.len() > 2 {
                "  ([/]: slice | {/}: axis | hjkl: pan)"
            } else {
                "  (hjkl: pan)"
            };
            lines.push(Line::from(Span::styled(
                format!("Slice [{}]{hint}", slice_desc.join(", ")),
                app.theme.label,
            )));
            if let Some(first) = rows.first() {
                let mut header = format!("{:>6} |", "");
                for c in 0..first.len() {
                    header.push_str(&format!(" {:>11}", format!("[{}]", col_offset + c)));
                }
                lines.push(Line::from(Span::styled(header, app.theme.dim)));
            }
            for (r, vals) in rows.iter().enumerate() {
                let mut row_str = format!("{:>6} |", row_offset + r);
                for v in vals {
                    row_str.push_str(&format!(" {:>11}", truncate_str(v, 11)));
                }
                lines.push(Line::from(row_str));
            }
        }
        PreviewData::Compound {
            fields,
            start,
            total,
            rows,
        } => {
            lines.push(Line::from(Span::styled(
                format!("Compound [{start}..{} of {total}]", start + rows.len()),
                app.theme.label,
            )));
            let mut hdr = format!("{:>5} |", "");
            for fld in fields {
                hdr.push_str(&format!(" {:>12}", truncate_str(fld, 12)));
            }
            lines.push(Line::from(Span::styled(hdr, app.theme.label)));
            for (i, vals) in rows.iter().enumerate() {
                let mut s = format!("{:>5} |", start + i);
                for v in vals {
                    s.push_str(&format!(" {:>12}", truncate_str(v, 12)));
                }
                lines.push(Line::from(s));
            }
        }
        PreviewData::Unsupported(msg) => {
            lines.push(Line::from(Span::styled(msg.clone(), app.theme.dim)));
        }
    }

    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), area);
}

fn render_attrs_tab(f: &mut Frame, app: &App, area: Rect) {
    let mut lines = vec![
        Line::from(Span::styled("Attributes", app.theme.label)),
        Line::from(""),
    ];
    if app.current_attrs.is_empty() {
        lines.push(Line::from(Span::styled("  (no attributes)", app.theme.dim)));
    } else {
        for a in &app.current_attrs {
            lines.push(Line::from(vec![
                Span::styled(format!("  {} ", a.name), app.theme.value),
                Span::styled(
                    format!("({} {}): ", a.dtype, format_shape(&a.shape)),
                    app.theme.dim,
                ),
                Span::styled(a.value.clone(), app.theme.value),
            ]));
        }
    }
    f.render_widget(
        Paragraph::new(lines)
            .scroll((app.inspector_scroll as u16, 0))
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_footer(f: &mut Frame, app: &App, area: Rect) {
    if let Some((msg, is_err, _)) = &app.status_message {
        let style = if *is_err {
            app.theme.error
        } else {
            app.theme.success
        };
        f.render_widget(Paragraph::new(Span::styled(format!(" {msg}"), style)), area);
        return;
    }

    let items = [
        ("j/k", "move"),
        ("h/l", "fold"),
        ("Tab", "pane"),
        ("/", "filter"),
        ("i/I", "info"),
        ("1-4", "tab"),
        ("d", "npy"),
        ("t", "txt"),
        ("o", "open"),
        ("?", "help"),
        ("q", "quit"),
    ];
    let mut spans = Vec::new();
    for (k, desc) in items {
        spans.push(Span::styled(format!(" {k} "), app.theme.footer_key));
        spans.push(Span::styled(format!(" {desc} "), app.theme.dim));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn render_modal(f: &mut Frame, app: &App, area: Rect, modal: &Modal) {
    match modal {
        Modal::Help => {
            let popup = centered_rect(72, 76, area);
            f.render_widget(Clear, popup);
            let lines = vec![
                Line::from(Span::styled("Navigation", app.theme.label)),
                Line::from("  j/k, Up/Down, PgUp/PgDn, g/G   Move cursor / scroll"),
                Line::from("  l, Right, Enter, Space         Expand group / inspect dataset"),
                Line::from("  h, Left                        Collapse group / jump to parent"),
                Line::from("  e / E                          Expand subtree / collapse all"),
                Line::from("  Tab                            Switch focus (Tree / Inspector)"),
                Line::from("  /                              Filter tree (Esc clears)"),
                Line::from(""),
                Line::from(Span::styled("Inspector & Info", app.theme.label)),
                Line::from("  1 / 2 / 3 / 4                  Stats / PDF / Data / Attrs tabs"),
                Line::from("  i / I                          Toggle banner / full h5info modal"),
                Line::from("  s                              Compute stats for huge dataset"),
                Line::from("  + / -  and  L                  Histogram bins & log scale"),
                Line::from("  [ / ]  and  { / }              Step N-D slice index & axis"),
                Line::from(""),
                Line::from(Span::styled("Actions", app.theme.label)),
                Line::from("  d / t                          Export dataset to .npy / .txt"),
                Line::from("  y                              Copy HDF5 path (OSC 52)"),
                Line::from("  x / Del                        Delete object (--write mode)"),
                Line::from("  o                              Open file picker"),
                Line::from("  q / Ctrl-C                     Quit"),
            ];
            let block = bordered_block(
                app.caps.use_ascii,
                app.theme.border_focused,
                " Help [Esc / ? to close] ",
            );
            f.render_widget(
                Paragraph::new(lines)
                    .block(block)
                    .wrap(Wrap { trim: false }),
                popup,
            );
        }
        Modal::FullFileInfo { scroll } => {
            let popup = centered_rect(82, 82, area);
            f.render_widget(Clear, popup);
            let lines = match &app.file_info {
                LoadState::Ready(info) => build_file_info_lines(app, info),
                LoadState::Loading | LoadState::Idle => {
                    vec![Line::from("Scanning file metadata...")]
                }
                LoadState::Error(e) => vec![Line::from(Span::styled(e.clone(), app.theme.error))],
                LoadState::Deferred { reason } => vec![Line::from(reason.clone())],
            };
            let block = bordered_block(
                app.caps.use_ascii,
                app.theme.border_focused,
                " Full File Info (h5info) [j/k scroll | Esc / I close] ",
            );
            f.render_widget(
                Paragraph::new(lines)
                    .block(block)
                    .scroll((*scroll as u16, 0))
                    .wrap(Wrap { trim: false }),
                popup,
            );
        }
        Modal::FilePicker(picker) => {
            let popup = centered_rect(72, 74, area);
            f.render_widget(Clear, popup);
            let filter_label = if picker.show_all {
                "all files"
            } else {
                "HDF5 only"
            };
            let block = bordered_block(
                app.caps.use_ascii,
                app.theme.border_focused,
                format!(
                    " Open File: {} [{filter_label} | a:toggle | Enter:open] ",
                    picker.dir.display()
                ),
            );
            let inner = block.inner(popup);
            f.render_widget(block, popup);

            if let Some(err) = &picker.error {
                f.render_widget(
                    Paragraph::new(Span::styled(format!("Error: {err}"), app.theme.error)),
                    inner,
                );
                return;
            }
            let h = inner.height as usize;
            let start = picker.selected.saturating_sub(h.saturating_sub(1));
            let mut lines = Vec::new();
            for (idx, (name, _, is_dir)) in picker.entries.iter().enumerate().skip(start).take(h) {
                let style = if idx == picker.selected {
                    app.theme.selected
                } else if *is_dir {
                    app.theme.group
                } else {
                    app.theme.dataset
                };
                lines.push(Line::from(Span::styled(format!(" {name}"), style)));
            }
            f.render_widget(Paragraph::new(lines), inner);
        }
        Modal::FilterInput { buffer } => {
            let popup = Rect {
                x: area.x + 2,
                y: area.height.saturating_sub(4),
                width: area.width.saturating_sub(4).min(60),
                height: 3,
            };
            f.render_widget(Clear, popup);
            let block = bordered_block(
                app.caps.use_ascii,
                app.theme.border_focused,
                " Filter Tree [Enter: apply | Esc: clear] ",
            );
            let line = Line::from(vec![
                Span::styled("/ ", app.theme.label),
                Span::styled(
                    format!("{buffer}_"),
                    app.theme.value.add_modifier(Modifier::BOLD),
                ),
            ]);
            f.render_widget(Paragraph::new(line).block(block), popup);
        }
        Modal::ExportPrompt {
            path,
            format,
            buffer,
        } => {
            let popup = centered_rect(64, 24, area);
            f.render_widget(Clear, popup);
            let block = bordered_block(
                app.caps.use_ascii,
                app.theme.border_focused,
                format!(" Export {} to .{} ", path, format.extension()),
            );
            let lines = vec![
                Line::from("Output filename (Enter to save, Esc to cancel):"),
                Line::from(""),
                Line::from(Span::styled(
                    format!("> {buffer}_"),
                    app.theme.value.add_modifier(Modifier::BOLD),
                )),
            ];
            f.render_widget(Paragraph::new(lines).block(block), popup);
        }
        Modal::ConfirmDelete { path } => {
            let popup = centered_rect(60, 22, area);
            f.render_widget(Clear, popup);
            let block = bordered_block(app.caps.use_ascii, app.theme.error, " Confirm Delete ");
            let lines = vec![
                Line::from(Span::styled(format!("Delete '{path}'?"), app.theme.error)),
                Line::from(""),
                Line::from("This modifies the HDF5 file immediately."),
                Line::from("Press [y] to confirm, any other key to cancel."),
            ];
            f.render_widget(Paragraph::new(lines).block(block), popup);
        }
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vertical[1])[1]
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else if max_chars > 1 {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('~');
        out
    } else {
        "~".to_string()
    }
}
