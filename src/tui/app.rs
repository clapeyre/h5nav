use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use base64::Engine as _;
use crossterm::event::{
    self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use ratatui::Terminal;
use ratatui::backend::Backend;
use ratatui::layout::Rect;

use crate::export::{ExportFormat, default_export_name};
use crate::hdf5::info::FileInfo;
use crate::hdf5::preview::{PreviewData, PreviewRequest, read_preview};
use crate::hdf5::{
    AUTO_STATS_ELEMENT_LIMIT, AttrInfo, DatasetMeta, H5Handle, HistogramResult, NodeKind, OpenMode,
    StatsResult,
};

use super::TuiOptions;
use super::terminal::TerminalCaps;
use super::theme::{Symbols, Theme};
use super::tree::TreeModel;
use super::ui;
use super::worker::{Worker, WorkerRequest, WorkerResponse};

const HDF5_EXTENSIONS: &[&str] = &["h5", "hdf", "hdf5", "cgns", "he5", "nc"];
const PREVIEW_ROWS: usize = 40;
const PREVIEW_COLS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusPane {
    Tree,
    Inspector,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorTab {
    Stats,
    Histogram,
    Data,
    Attrs,
}

impl InspectorTab {
    pub fn index(self) -> usize {
        match self {
            InspectorTab::Stats => 0,
            InspectorTab::Histogram => 1,
            InspectorTab::Data => 2,
            InspectorTab::Attrs => 3,
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            0 => InspectorTab::Stats,
            1 => InspectorTab::Histogram,
            2 => InspectorTab::Data,
            _ => InspectorTab::Attrs,
        }
    }
}

#[derive(Clone, Debug)]
pub enum LoadState<T> {
    Idle,
    Loading,
    Deferred { reason: String },
    Ready(T),
    Error(String),
}

#[derive(Clone, Debug)]
pub struct CachedStats {
    pub bins: usize,
    pub stats: StatsResult,
    pub histogram: Option<HistogramResult>,
}

#[derive(Clone, Debug)]
pub struct FilePickerState {
    pub dir: PathBuf,
    pub show_all: bool,
    pub entries: Vec<(String, PathBuf, bool)>, // (display_name, path, is_dir)
    pub selected: usize,
    pub error: Option<String>,
}

impl FilePickerState {
    pub fn open_in(dir: PathBuf, show_all: bool) -> Self {
        let mut s = Self {
            dir,
            show_all,
            entries: Vec::new(),
            selected: 0,
            error: None,
        };
        s.refresh();
        s
    }

    pub fn refresh(&mut self) {
        self.entries.clear();
        self.error = None;
        if let Some(parent) = self.dir.parent() {
            self.entries
                .push(("../".to_string(), parent.to_path_buf(), true));
        }
        let read = match fs::read_dir(&self.dir) {
            Ok(r) => r,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let mut dirs = Vec::new();
        let mut files = Vec::new();
        for entry in read.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if path.is_dir() {
                dirs.push((format!("{name}/"), path, true));
            } else {
                let ext_ok = self.show_all
                    || path
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| HDF5_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
                        .unwrap_or(false);
                if ext_ok {
                    files.push((name, path, false));
                }
            }
        }
        dirs.sort_by(|a, b| a.0.cmp(&b.0));
        files.sort_by(|a, b| a.0.cmp(&b.0));
        self.entries.extend(dirs);
        self.entries.extend(files);
        if self.selected >= self.entries.len() {
            self.selected = self.entries.len().saturating_sub(1);
        }
    }
}

#[derive(Clone, Debug)]
pub enum Modal {
    Help,
    FullFileInfo {
        scroll: usize,
    },
    FilePicker(FilePickerState),
    FilterInput {
        buffer: String,
    },
    ExportPrompt {
        path: String,
        format: ExportFormat,
        buffer: String,
    },
    ConfirmDelete {
        path: String,
    },
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LayoutRects {
    pub tree_area: Rect,
    pub tree_inner: Rect,
    pub inspector_area: Rect,
    pub inspector_inner: Rect,
    pub info_banner: Rect,
    pub tab_rects: [Rect; 4],
}

pub struct App {
    pub mode: OpenMode,
    pub caps: TerminalCaps,
    pub theme: Theme,
    pub symbols: Symbols,
    pub handle: Option<H5Handle>,
    pub tree: Option<TreeModel>,
    pub focus: FocusPane,
    pub inspector_tab: InspectorTab,
    pub show_info_banner: bool,
    pub file_info: LoadState<FileInfo>,
    pub info_job_id: u64,
    pub info_cancel: Option<Arc<AtomicBool>>,

    pub current_meta: Option<DatasetMeta>,
    pub current_attrs: Vec<AttrInfo>,
    pub current_stats: LoadState<CachedStats>,
    pub stats_cache: HashMap<String, CachedStats>,
    pub stats_job_id: u64,
    pub stats_cancel: Option<Arc<AtomicBool>>,

    pub preview_req: PreviewRequest,
    pub preview_data: Option<PreviewData>,
    pub preview_error: Option<String>,
    pub slice_axis: usize,

    pub inspector_scroll: usize,
    pub histogram_bins: usize,
    pub histogram_log_scale: bool,

    pub modal: Option<Modal>,
    pub status_message: Option<(String, bool, Instant)>, // (text, is_error, expires_at)
    pub layout_rects: LayoutRects,

    pub should_quit: bool,
    pub dirty: bool,
    worker: Option<Worker>,
    filter_loaded: bool,
}

impl App {
    pub fn new(opts: TuiOptions, caps: TerminalCaps) -> Result<Self> {
        let theme = Theme::new(caps.no_color);
        let symbols = Symbols::for_ascii(caps.use_ascii);
        let worker = Worker::spawn();

        let mut app = Self {
            mode: opts.mode,
            caps,
            theme,
            symbols,
            handle: None,
            tree: None,
            focus: FocusPane::Tree,
            inspector_tab: InspectorTab::Stats,
            show_info_banner: !opts.no_info,
            file_info: LoadState::Idle,
            info_job_id: 0,
            info_cancel: None,
            current_meta: None,
            current_attrs: Vec::new(),
            current_stats: LoadState::Idle,
            stats_cache: HashMap::new(),
            stats_job_id: 0,
            stats_cancel: None,
            preview_req: PreviewRequest::for_shape(&[], PREVIEW_ROWS, PREVIEW_COLS),
            preview_data: None,
            preview_error: None,
            slice_axis: 0,
            inspector_scroll: 0,
            histogram_bins: 10,
            histogram_log_scale: false,
            modal: None,
            status_message: None,
            layout_rects: LayoutRects::default(),
            should_quit: false,
            dirty: true,
            worker: Some(worker),
            filter_loaded: false,
        };

        if let Some(path) = opts.file {
            app.open_file(path)?;
        } else {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            app.modal = Some(Modal::FilePicker(FilePickerState::open_in(cwd, false)));
        }

        Ok(app)
    }

    /// Construct an `App` synchronously (without spawning a background thread) for headless UI tests.
    pub fn new_for_test(
        handle: H5Handle,
        caps: TerminalCaps,
        show_info_banner: bool,
    ) -> Result<Self> {
        let theme = Theme::new(caps.no_color);
        let symbols = Symbols::for_ascii(caps.use_ascii);
        let tree = TreeModel::new(&handle)?;
        let cancel = AtomicBool::new(false);
        let info =
            crate::hdf5::info::scan_file_info(&handle, 8, 10_000, &cancel)?.expect("not cancelled");
        let mode = handle.mode;

        let mut app = Self {
            mode,
            caps,
            theme,
            symbols,
            handle: Some(handle),
            tree: Some(tree),
            focus: FocusPane::Tree,
            inspector_tab: InspectorTab::Stats,
            show_info_banner,
            file_info: LoadState::Ready(info),
            info_job_id: 0,
            info_cancel: None,
            current_meta: None,
            current_attrs: Vec::new(),
            current_stats: LoadState::Idle,
            stats_cache: HashMap::new(),
            stats_job_id: 0,
            stats_cancel: None,
            preview_req: PreviewRequest::for_shape(&[], PREVIEW_ROWS, PREVIEW_COLS),
            preview_data: None,
            preview_error: None,
            slice_axis: 0,
            inspector_scroll: 0,
            histogram_bins: 10,
            histogram_log_scale: false,
            modal: None,
            status_message: None,
            layout_rects: LayoutRects::default(),
            should_quit: false,
            dirty: true,
            worker: None,
            filter_loaded: false,
        };
        app.refresh_selection_sync();
        Ok(app)
    }

    pub fn open_file(&mut self, path: PathBuf) -> Result<()> {
        let handle = H5Handle::open(&path, self.mode)?;
        let tree = TreeModel::new(&handle)?;

        self.cancel_info_job();
        self.cancel_stats_job();
        self.stats_cache.clear();
        self.filter_loaded = false;
        self.handle = Some(handle);
        self.tree = Some(tree);
        self.modal = None;
        self.inspector_scroll = 0;

        self.start_info_scan();
        self.on_selection_changed();
        self.dirty = true;
        Ok(())
    }

    fn cancel_info_job(&mut self) {
        if let Some(c) = self.info_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
    }

    fn cancel_stats_job(&mut self) {
        if let Some(c) = self.stats_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
    }

    fn start_info_scan(&mut self) {
        if self.worker.is_none() {
            return;
        }
        let Some(file) = self.handle.as_ref().map(|h| h.path.clone()) else {
            return;
        };
        self.cancel_info_job();
        self.info_job_id += 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.info_cancel = Some(Arc::clone(&cancel));
        self.file_info = LoadState::Loading;
        if let Some(worker) = &self.worker {
            worker.send(WorkerRequest::ScanInfo {
                job_id: self.info_job_id,
                file,
                cancel,
            });
        }
    }

    fn trigger_stats_job(&mut self, path: String, force: bool) {
        let Some(handle) = &self.handle else {
            return;
        };
        if !force
            && let Some(cached) = self.stats_cache.get(&path)
            && cached.bins == self.histogram_bins
        {
            self.current_stats = LoadState::Ready(cached.clone());
            return;
        }
        let file_path = handle.path.clone();
        if self.worker.is_none() {
            // Test mode: compute synchronously.
            let cancel = AtomicBool::new(false);
            match crate::hdf5::stats::compute_stats_and_histogram(
                handle,
                &path,
                self.histogram_bins,
                &cancel,
            ) {
                Ok(Some((stats, histogram))) => {
                    let cached = CachedStats {
                        bins: self.histogram_bins,
                        stats,
                        histogram,
                    };
                    self.stats_cache.insert(path, cached.clone());
                    self.current_stats = LoadState::Ready(cached);
                }
                Ok(None) => {}
                Err(e) => {
                    self.current_stats = LoadState::Error(e.to_string());
                }
            }
            return;
        }

        self.cancel_stats_job();
        self.stats_job_id += 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.stats_cancel = Some(Arc::clone(&cancel));
        self.current_stats = LoadState::Loading;
        if let Some(worker) = &self.worker {
            worker.send(WorkerRequest::ComputeStats {
                job_id: self.stats_job_id,
                file: file_path,
                path,
                bins: self.histogram_bins,
                cancel,
            });
        }
    }

    fn on_selection_changed(&mut self) {
        self.cancel_stats_job();
        self.inspector_scroll = 0;
        self.current_meta = None;
        self.current_attrs.clear();
        self.current_stats = LoadState::Idle;
        self.preview_data = None;
        self.preview_error = None;

        let Some(row) = self.tree.as_ref().and_then(|t| t.selected_row()).cloned() else {
            return;
        };
        let Some(handle) = &self.handle else {
            return;
        };

        match row.kind {
            NodeKind::Group => {
                self.current_attrs = handle.read_attrs(&row.path).unwrap_or_default();
            }
            NodeKind::Dataset => {
                self.current_attrs = handle.read_attrs(&row.path).unwrap_or_default();
                match handle.dataset_meta(&row.path) {
                    Ok(meta) => {
                        self.preview_req =
                            PreviewRequest::for_shape(&meta.shape, PREVIEW_ROWS, PREVIEW_COLS);
                        self.slice_axis = 0;
                        let is_numeric = meta.is_numeric;
                        let num_elements = meta.num_elements;
                        self.current_meta = Some(meta);

                        if is_numeric {
                            if let Some(cached) = self.stats_cache.get(&row.path)
                                && cached.bins == self.histogram_bins
                            {
                                self.current_stats = LoadState::Ready(cached.clone());
                            } else if num_elements <= AUTO_STATS_ELEMENT_LIMIT {
                                self.trigger_stats_job(row.path.clone(), false);
                            } else {
                                self.current_stats = LoadState::Deferred {
                                    reason: format!(
                                        "{num_elements} elements (> {AUTO_STATS_ELEMENT_LIMIT}). Press [s] to compute stats."
                                    ),
                                };
                            }
                        }
                        if self.inspector_tab == InspectorTab::Data {
                            self.reload_preview();
                        }
                    }
                    Err(e) => {
                        self.preview_error = Some(e.to_string());
                    }
                }
            }
            _ => {}
        }
        self.dirty = true;
    }

    fn refresh_selection_sync(&mut self) {
        self.on_selection_changed();
    }

    fn reload_preview(&mut self) {
        let (Some(handle), Some(meta)) = (&self.handle, &self.current_meta) else {
            return;
        };
        match read_preview(handle, &meta.path, &self.preview_req) {
            Ok(data) => {
                self.preview_data = Some(data);
                self.preview_error = None;
            }
            Err(e) => {
                self.preview_data = None;
                self.preview_error = Some(e.to_string());
            }
        }
        self.dirty = true;
    }

    fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_message = Some((
            msg.into(),
            is_error,
            Instant::now() + Duration::from_secs(4),
        ));
        self.dirty = true;
    }

    fn has_active_jobs(&self) -> bool {
        matches!(self.file_info, LoadState::Loading)
            || matches!(self.current_stats, LoadState::Loading)
    }

    fn drain_worker(&mut self) {
        let mut msgs = Vec::new();
        if let Some(worker) = &self.worker {
            while let Some(resp) = worker.try_recv() {
                msgs.push(resp);
            }
        }
        for resp in msgs {
            match resp {
                WorkerResponse::InfoReady { job_id, result } => {
                    if job_id != self.info_job_id {
                        continue;
                    }
                    self.info_cancel = None;
                    match result {
                        Ok(info) => self.file_info = LoadState::Ready(info),
                        Err(e) => self.file_info = LoadState::Error(e),
                    }
                    self.dirty = true;
                }
                WorkerResponse::StatsReady {
                    job_id,
                    path,
                    bins,
                    result,
                } => {
                    if job_id != self.stats_job_id {
                        continue;
                    }
                    self.stats_cancel = None;
                    match result {
                        Ok((stats, histogram)) => {
                            let cached = CachedStats {
                                bins,
                                stats,
                                histogram,
                            };
                            self.stats_cache.insert(path.clone(), cached.clone());
                            let still_selected = self
                                .tree
                                .as_ref()
                                .and_then(|t| t.selected_row())
                                .map(|r| r.path == path)
                                .unwrap_or(false);
                            if still_selected {
                                self.current_stats = LoadState::Ready(cached);
                            }
                        }
                        Err(e) => {
                            self.current_stats = LoadState::Error(e);
                        }
                    }
                    self.dirty = true;
                }
                WorkerResponse::ExportDone { out_path, result } => match result {
                    Ok(()) => self.set_status(format!("Saved {}", out_path.display()), false),
                    Err(e) => self.set_status(format!("Export failed: {e}"), true),
                },
            }
        }
    }

    pub fn run<B: Backend>(&mut self, terminal: &mut Terminal<B>) -> Result<()>
    where
        B::Error: Send + Sync + 'static,
    {
        while !self.should_quit {
            self.drain_worker();

            if let Some((_, _, exp)) = &self.status_message
                && Instant::now() >= *exp
            {
                self.status_message = None;
                self.dirty = true;
            }

            if self.dirty {
                terminal.draw(|f| ui::render(f, self))?;
                self.dirty = false;
            }

            let timeout = if self.has_active_jobs() {
                Duration::from_millis(40)
            } else {
                Duration::from_millis(200)
            };

            if event::poll(timeout)? {
                match event::read()? {
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        self.handle_key(key);
                        self.dirty = true;
                    }
                    Event::Mouse(mouse) => {
                        self.handle_mouse(mouse);
                    }
                    Event::Resize(_, _) => {
                        self.dirty = true;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    pub fn handle_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return;
        }

        if let Some(modal) = self.modal.take() {
            self.handle_modal_key(modal, key);
            return;
        }

        match key.code {
            KeyCode::Char('q') => self.should_quit = true,
            KeyCode::Tab => {
                self.focus = match self.focus {
                    FocusPane::Tree => FocusPane::Inspector,
                    FocusPane::Inspector => FocusPane::Tree,
                };
            }
            KeyCode::Char('?') => self.modal = Some(Modal::Help),
            KeyCode::Char('i') => {
                self.show_info_banner = !self.show_info_banner;
            }
            KeyCode::Char('I') => {
                self.modal = Some(Modal::FullFileInfo { scroll: 0 });
            }
            KeyCode::Char('o') => {
                let dir = self
                    .handle
                    .as_ref()
                    .and_then(|h| h.path.parent().map(Path::to_path_buf))
                    .filter(|p| !p.as_os_str().is_empty())
                    .or_else(|| std::env::current_dir().ok())
                    .unwrap_or_else(|| PathBuf::from("."));
                self.modal = Some(Modal::FilePicker(FilePickerState::open_in(dir, false)));
            }
            KeyCode::Char('/') => {
                if let (Some(tree), Some(handle)) = (&mut self.tree, &self.handle)
                    && !self.filter_loaded
                {
                    tree.ensure_tree_loaded_for_filter(handle, 20_000);
                    self.filter_loaded = true;
                }
                let existing = self
                    .tree
                    .as_ref()
                    .map(|t| t.filter_query().to_string())
                    .unwrap_or_default();
                self.modal = Some(Modal::FilterInput { buffer: existing });
            }
            KeyCode::Esc => {
                if let Some(tree) = &mut self.tree
                    && !tree.filter_query().is_empty()
                {
                    tree.clear_filter();
                    self.on_selection_changed();
                }
            }
            KeyCode::Char('1') => self.set_tab(InspectorTab::Stats),
            KeyCode::Char('2') => self.set_tab(InspectorTab::Histogram),
            KeyCode::Char('3') => self.set_tab(InspectorTab::Data),
            KeyCode::Char('4') => self.set_tab(InspectorTab::Attrs),
            KeyCode::Char('y') => self.copy_selected_path(),
            KeyCode::Char('d') => self.open_export_prompt(ExportFormat::Npy),
            KeyCode::Char('t') => self.open_export_prompt(ExportFormat::Txt),
            KeyCode::Char('x') | KeyCode::Delete => self.open_delete_prompt(),
            KeyCode::Char('s') => {
                if let Some(meta) = &self.current_meta
                    && meta.is_numeric
                {
                    let p = meta.path.clone();
                    self.trigger_stats_job(p, true);
                }
            }
            KeyCode::Char('L') => {
                self.histogram_log_scale = !self.histogram_log_scale;
            }
            KeyCode::Char('+') | KeyCode::Char('=') => {
                self.histogram_bins = (self.histogram_bins + 5).min(100);
                if let Some(meta) = &self.current_meta
                    && meta.is_numeric
                {
                    let p = meta.path.clone();
                    self.trigger_stats_job(p, true);
                }
            }
            KeyCode::Char('-') => {
                self.histogram_bins = self.histogram_bins.saturating_sub(5).max(5);
                if let Some(meta) = &self.current_meta
                    && meta.is_numeric
                {
                    let p = meta.path.clone();
                    self.trigger_stats_job(p, true);
                }
            }
            KeyCode::Char('[') => self.step_slice(-1),
            KeyCode::Char(']') => self.step_slice(1),
            KeyCode::Char('{') => self.cycle_slice_axis(-1),
            KeyCode::Char('}') => self.cycle_slice_axis(1),
            _ => match self.focus {
                FocusPane::Tree => self.handle_tree_key(key),
                FocusPane::Inspector => self.handle_inspector_key(key),
            },
        }
    }

    fn set_tab(&mut self, tab: InspectorTab) {
        self.inspector_tab = tab;
        self.inspector_scroll = 0;
        if tab == InspectorTab::Data && self.preview_data.is_none() {
            self.reload_preview();
        }
    }

    fn handle_tree_key(&mut self, key: KeyEvent) {
        let Some(tree) = &mut self.tree else {
            return;
        };
        let mut selection_changed = false;
        let page = self.layout_rects.tree_inner.height.saturating_sub(1).max(5) as usize;
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => {
                let prev = tree.selected_index();
                tree.move_down(1);
                selection_changed = tree.selected_index() != prev;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                let prev = tree.selected_index();
                tree.move_up(1);
                selection_changed = tree.selected_index() != prev;
            }
            KeyCode::PageDown => {
                let prev = tree.selected_index();
                tree.move_down(page);
                selection_changed = tree.selected_index() != prev;
            }
            KeyCode::PageUp => {
                let prev = tree.selected_index();
                tree.move_up(page);
                selection_changed = tree.selected_index() != prev;
            }
            KeyCode::Home | KeyCode::Char('g') => {
                let prev = tree.selected_index();
                tree.top();
                selection_changed = tree.selected_index() != prev;
            }
            KeyCode::End | KeyCode::Char('G') => {
                let prev = tree.selected_index();
                tree.bottom();
                selection_changed = tree.selected_index() != prev;
            }
            KeyCode::Right | KeyCode::Char('l') => {
                if let Some(handle) = &self.handle {
                    match tree.expand_selected(handle) {
                        Ok(true) => {}
                        Ok(false) => {
                            if let Some(row) = tree.selected_row()
                                && row.kind == NodeKind::Dataset
                            {
                                self.focus = FocusPane::Inspector;
                            }
                        }
                        Err(e) => self.set_status(format!("Expand failed: {e}"), true),
                    }
                }
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                if let Some(row) = tree.selected_row().cloned() {
                    if row.kind == NodeKind::Group {
                        if let Some(handle) = &self.handle
                            && let Err(e) = tree.toggle_selected(handle)
                        {
                            self.set_status(format!("Toggle failed: {e}"), true);
                        }
                    } else if row.kind == NodeKind::Dataset {
                        self.focus = FocusPane::Inspector;
                        self.inspector_tab = InspectorTab::Data;
                        self.reload_preview();
                    }
                }
            }
            KeyCode::Left | KeyCode::Char('h') => {
                let prev = tree.selected_index();
                tree.collapse_or_parent();
                selection_changed = tree.selected_index() != prev;
            }
            KeyCode::Char('e') => {
                if let Some(handle) = &self.handle {
                    let _ = tree.expand_subtree(handle, 500);
                }
            }
            KeyCode::Char('E') => {
                tree.collapse_all();
                selection_changed = true;
            }
            _ => {}
        }
        if selection_changed {
            self.on_selection_changed();
        }
    }

    fn handle_inspector_key(&mut self, key: KeyEvent) {
        if self.inspector_tab == InspectorTab::Data
            && let Some(meta) = &self.current_meta
            && !meta.shape.is_empty()
        {
            let ndim = meta.shape.len();
            match key.code {
                KeyCode::Down | KeyCode::Char('j') => {
                    let axis = if ndim >= 2 {
                        self.preview_req.row_axis
                    } else {
                        0
                    };
                    let max_off = meta.shape[axis].saturating_sub(1);
                    self.preview_req.row_offset = (self.preview_req.row_offset + 1).min(max_off);
                    self.reload_preview();
                    return;
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.preview_req.row_offset = self.preview_req.row_offset.saturating_sub(1);
                    self.reload_preview();
                    return;
                }
                KeyCode::PageDown => {
                    let axis = if ndim >= 2 {
                        self.preview_req.row_axis
                    } else {
                        0
                    };
                    let max_off = meta.shape[axis].saturating_sub(1);
                    self.preview_req.row_offset = (self.preview_req.row_offset + 15).min(max_off);
                    self.reload_preview();
                    return;
                }
                KeyCode::PageUp => {
                    self.preview_req.row_offset = self.preview_req.row_offset.saturating_sub(15);
                    self.reload_preview();
                    return;
                }
                KeyCode::Right | KeyCode::Char('l') if ndim >= 2 => {
                    let axis = self.preview_req.col_axis;
                    let max_off = meta.shape[axis].saturating_sub(1);
                    self.preview_req.col_offset = (self.preview_req.col_offset + 1).min(max_off);
                    self.reload_preview();
                    return;
                }
                KeyCode::Left | KeyCode::Char('h') if ndim >= 2 => {
                    self.preview_req.col_offset = self.preview_req.col_offset.saturating_sub(1);
                    self.reload_preview();
                    return;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Down | KeyCode::Char('j') => {
                self.inspector_scroll = self.inspector_scroll.saturating_add(1);
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
            }
            KeyCode::PageDown => {
                self.inspector_scroll = self.inspector_scroll.saturating_add(12);
            }
            KeyCode::PageUp => {
                self.inspector_scroll = self.inspector_scroll.saturating_sub(12);
            }
            KeyCode::Home | KeyCode::Char('g') => {
                self.inspector_scroll = 0;
            }
            KeyCode::Left | KeyCode::Char('h') => {
                self.focus = FocusPane::Tree;
            }
            _ => {}
        }
    }

    fn extra_axes(&self) -> Vec<usize> {
        let Some(meta) = &self.current_meta else {
            return Vec::new();
        };
        if meta.shape.len() <= 2 {
            return Vec::new();
        }
        (0..meta.shape.len())
            .filter(|&ax| ax != self.preview_req.row_axis && ax != self.preview_req.col_axis)
            .collect()
    }

    fn step_slice(&mut self, delta: isize) {
        let axes = self.extra_axes();
        if axes.is_empty() {
            return;
        }
        let Some(meta) = &self.current_meta else {
            return;
        };
        let ax = axes[self.slice_axis % axes.len()];
        let dim = meta.shape[ax];
        let cur = self.preview_req.fixed_indices.get(ax).copied().unwrap_or(0) as isize;
        let next = (cur + delta).clamp(0, dim.saturating_sub(1) as isize) as usize;
        if let Some(slot) = self.preview_req.fixed_indices.get_mut(ax) {
            *slot = next;
        }
        self.reload_preview();
    }

    fn cycle_slice_axis(&mut self, delta: isize) {
        let axes = self.extra_axes();
        if axes.is_empty() {
            return;
        }
        let len = axes.len() as isize;
        self.slice_axis = ((self.slice_axis as isize + delta).rem_euclid(len)) as usize;
    }

    fn handle_modal_key(&mut self, modal: Modal, key: KeyEvent) {
        match modal {
            Modal::Help => {
                if !matches!(
                    key.code,
                    KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('?') | KeyCode::Enter
                ) {
                    self.modal = Some(Modal::Help);
                }
            }
            Modal::FullFileInfo { mut scroll } => match key.code {
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('I') => {}
                KeyCode::Down | KeyCode::Char('j') => {
                    scroll = scroll.saturating_add(1);
                    self.modal = Some(Modal::FullFileInfo { scroll });
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    scroll = scroll.saturating_sub(1);
                    self.modal = Some(Modal::FullFileInfo { scroll });
                }
                KeyCode::PageDown => {
                    scroll = scroll.saturating_add(12);
                    self.modal = Some(Modal::FullFileInfo { scroll });
                }
                KeyCode::PageUp => {
                    scroll = scroll.saturating_sub(12);
                    self.modal = Some(Modal::FullFileInfo { scroll });
                }
                _ => self.modal = Some(Modal::FullFileInfo { scroll }),
            },
            Modal::FilePicker(mut picker) => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => {
                    if self.handle.is_none() {
                        self.should_quit = true;
                    }
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if !picker.entries.is_empty() {
                        picker.selected = (picker.selected + 1).min(picker.entries.len() - 1);
                    }
                    self.modal = Some(Modal::FilePicker(picker));
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    picker.selected = picker.selected.saturating_sub(1);
                    self.modal = Some(Modal::FilePicker(picker));
                }
                KeyCode::Char('a') => {
                    picker.show_all = !picker.show_all;
                    picker.refresh();
                    self.modal = Some(Modal::FilePicker(picker));
                }
                KeyCode::Enter => {
                    if let Some((_, path, is_dir)) = picker.entries.get(picker.selected).cloned() {
                        if is_dir {
                            picker.dir = path;
                            picker.selected = 0;
                            picker.refresh();
                            self.modal = Some(Modal::FilePicker(picker));
                        } else if let Err(e) = self.open_file(path) {
                            picker.error = Some(e.to_string());
                            self.modal = Some(Modal::FilePicker(picker));
                        }
                    } else {
                        self.modal = Some(Modal::FilePicker(picker));
                    }
                }
                _ => self.modal = Some(Modal::FilePicker(picker)),
            },
            Modal::FilterInput { mut buffer } => match key.code {
                KeyCode::Esc => {
                    if let Some(tree) = &mut self.tree {
                        tree.clear_filter();
                        self.on_selection_changed();
                    }
                }
                KeyCode::Enter => {
                    if let Some(tree) = &mut self.tree {
                        tree.set_filter(buffer);
                        self.on_selection_changed();
                    }
                }
                KeyCode::Backspace => {
                    buffer.pop();
                    if let Some(tree) = &mut self.tree {
                        tree.set_filter(buffer.clone());
                    }
                    self.modal = Some(Modal::FilterInput { buffer });
                }
                KeyCode::Char(c) => {
                    buffer.push(c);
                    if let Some(tree) = &mut self.tree {
                        tree.set_filter(buffer.clone());
                    }
                    self.modal = Some(Modal::FilterInput { buffer });
                }
                _ => self.modal = Some(Modal::FilterInput { buffer }),
            },
            Modal::ExportPrompt {
                path,
                format,
                mut buffer,
            } => match key.code {
                KeyCode::Esc => {}
                KeyCode::Enter => {
                    let trimmed = buffer.trim();
                    if trimmed.is_empty() {
                        self.set_status("Export cancelled (empty filename)", true);
                        return;
                    }
                    let out_path = PathBuf::from(trimmed);
                    let file_path = self.handle.as_ref().map(|h| h.path.clone());
                    if let Some(file) = file_path {
                        self.set_status(format!("Exporting {}...", out_path.display()), false);
                        if let Some(worker) = &self.worker {
                            worker.send(WorkerRequest::Export {
                                file,
                                path,
                                out_path,
                                format,
                            });
                        }
                    }
                }
                KeyCode::Backspace => {
                    buffer.pop();
                    self.modal = Some(Modal::ExportPrompt {
                        path,
                        format,
                        buffer,
                    });
                }
                KeyCode::Char(c) => {
                    buffer.push(c);
                    self.modal = Some(Modal::ExportPrompt {
                        path,
                        format,
                        buffer,
                    });
                }
                _ => {
                    self.modal = Some(Modal::ExportPrompt {
                        path,
                        format,
                        buffer,
                    });
                }
            },
            Modal::ConfirmDelete { path } => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    if let (Some(handle), Some(tree)) = (&self.handle, &mut self.tree) {
                        match handle.unlink(&path) {
                            Ok(()) => {
                                let _ = tree.remove_node(handle, &path);
                                self.stats_cache.remove(&path);
                                self.set_status(format!("Deleted {path}"), false);
                                self.start_info_scan();
                                self.on_selection_changed();
                            }
                            Err(e) => self.set_status(format!("Delete failed: {e}"), true),
                        }
                    }
                }
                _ => {
                    self.set_status("Delete cancelled", false);
                }
            },
        }
    }

    fn open_export_prompt(&mut self, format: ExportFormat) {
        let Some(row) = self.tree.as_ref().and_then(|t| t.selected_row()) else {
            return;
        };
        if row.kind != NodeKind::Dataset {
            self.set_status("Select a dataset to export", true);
            return;
        }
        let default_name = default_export_name(&row.path, format);
        self.modal = Some(Modal::ExportPrompt {
            path: row.path.clone(),
            format,
            buffer: default_name,
        });
    }

    fn open_delete_prompt(&mut self) {
        if self.mode != OpenMode::ReadWrite {
            self.set_status("Read-only mode: relaunch with --write to delete", true);
            return;
        }
        let Some(row) = self.tree.as_ref().and_then(|t| t.selected_row()) else {
            return;
        };
        if row.path == "/" {
            self.set_status("Cannot delete root group '/'", true);
            return;
        }
        self.modal = Some(Modal::ConfirmDelete {
            path: row.path.clone(),
        });
    }

    fn copy_selected_path(&mut self) {
        let Some(row) = self.tree.as_ref().and_then(|t| t.selected_row()) else {
            return;
        };
        let encoded = base64::engine::general_purpose::STANDARD.encode(row.path.as_bytes());
        let seq = format!("\x1b]52;c;{encoded}\x07");
        let mut stdout = io::stdout();
        let _ = stdout.write_all(seq.as_bytes());
        let _ = stdout.flush();
        self.set_status(format!("Copied {}", row.path), false);
    }

    fn handle_mouse(&mut self, mouse: MouseEvent) {
        if self.modal.is_some() {
            return;
        }
        let col = mouse.column;
        let row = mouse.row;
        let inside = |r: Rect| {
            r.width > 0
                && r.height > 0
                && col >= r.x
                && col < r.x + r.width
                && row >= r.y
                && row < r.y + r.height
        };

        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                if inside(self.layout_rects.info_banner) {
                    self.show_info_banner = !self.show_info_banner;
                    self.dirty = true;
                    return;
                }
                for (idx, rect) in self.layout_rects.tab_rects.iter().enumerate() {
                    if inside(*rect) {
                        self.focus = FocusPane::Inspector;
                        self.set_tab(InspectorTab::from_index(idx));
                        self.dirty = true;
                        return;
                    }
                }
                if inside(self.layout_rects.tree_inner) {
                    self.focus = FocusPane::Tree;
                    let clicked_offset = (row - self.layout_rects.tree_inner.y) as usize;
                    if let Some(tree) = &mut self.tree {
                        let target_idx = tree.scroll_offset() + clicked_offset;
                        if target_idx < tree.rows().len() {
                            if target_idx == tree.selected_index() {
                                if let Some(handle) = &self.handle {
                                    let _ = tree.toggle_selected(handle);
                                }
                            } else {
                                tree.select_index(target_idx);
                                self.on_selection_changed();
                            }
                        }
                    }
                    self.dirty = true;
                } else if inside(self.layout_rects.inspector_area) {
                    self.focus = FocusPane::Inspector;
                    self.dirty = true;
                }
            }
            MouseEventKind::ScrollDown => {
                if inside(self.layout_rects.tree_area) {
                    if let Some(tree) = &mut self.tree {
                        let prev = tree.selected_index();
                        tree.move_down(3);
                        if tree.selected_index() != prev {
                            self.on_selection_changed();
                        }
                    }
                    self.dirty = true;
                } else if inside(self.layout_rects.inspector_area) {
                    if self.inspector_tab == InspectorTab::Data && self.current_meta.is_some() {
                        self.preview_req.row_offset = self.preview_req.row_offset.saturating_add(3);
                        self.reload_preview();
                    } else {
                        self.inspector_scroll = self.inspector_scroll.saturating_add(3);
                    }
                    self.dirty = true;
                }
            }
            MouseEventKind::ScrollUp => {
                if inside(self.layout_rects.tree_area) {
                    if let Some(tree) = &mut self.tree {
                        let prev = tree.selected_index();
                        tree.move_up(3);
                        if tree.selected_index() != prev {
                            self.on_selection_changed();
                        }
                    }
                    self.dirty = true;
                } else if inside(self.layout_rects.inspector_area) {
                    if self.inspector_tab == InspectorTab::Data && self.current_meta.is_some() {
                        self.preview_req.row_offset = self.preview_req.row_offset.saturating_sub(3);
                        self.reload_preview();
                    } else {
                        self.inspector_scroll = self.inspector_scroll.saturating_sub(3);
                    }
                    self.dirty = true;
                }
            }
            _ => {}
        }
    }
}
