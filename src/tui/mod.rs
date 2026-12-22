pub mod app;
pub mod terminal;
pub mod theme;
pub mod tree;
pub mod ui;
pub mod worker;

use std::path::PathBuf;

use anyhow::Result;

use crate::hdf5::OpenMode;

#[derive(Clone, Debug)]
pub struct TuiOptions {
    pub file: Option<PathBuf>,
    pub mode: OpenMode,
    pub force_ascii: bool,
    pub no_mouse: bool,
    pub no_info: bool,
}

pub fn run(opts: TuiOptions) -> Result<()> {
    let caps = terminal::TerminalCaps::detect(opts.force_ascii);
    let mut guard = terminal::TerminalGuard::enter(!opts.no_mouse)?;
    let mut app = app::App::new(opts, caps)?;
    let result = app.run(guard.terminal_mut());
    drop(guard);
    result
}
