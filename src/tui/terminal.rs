use std::env;
use std::io::{self, Stdout};
use std::panic;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use crossterm::event::{DisableMouseCapture, EnableMouseCapture};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

static MOUSE_ENABLED: AtomicBool = AtomicBool::new(false);
static TUI_ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug)]
pub struct TerminalCaps {
    pub use_ascii: bool,
    pub no_color: bool,
}

impl TerminalCaps {
    pub fn detect(force_ascii: bool) -> Self {
        let term = env::var("TERM").unwrap_or_default().to_ascii_lowercase();
        let is_legacy_term = matches!(term.as_str(), "" | "dumb" | "vt100" | "vt102" | "ansi");

        let locale = env::var("LC_ALL")
            .or_else(|_| env::var("LC_CTYPE"))
            .or_else(|_| env::var("LANG"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        let locale_utf8 = locale.contains("utf-8") || locale.contains("utf8");

        let use_ascii = force_ascii || is_legacy_term || (!locale.is_empty() && !locale_utf8);
        let no_color = env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) || term == "dumb";

        Self {
            use_ascii,
            no_color,
        }
    }
}

pub struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    pub fn enter(enable_mouse: bool) -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        if enable_mouse {
            let _ = execute!(stdout, EnableMouseCapture);
        }
        MOUSE_ENABLED.store(enable_mouse, Ordering::SeqCst);
        TUI_ACTIVE.store(true, Ordering::SeqCst);

        install_panic_hook();

        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }

    pub fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<Stdout>> {
        &mut self.terminal
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
        let _ = self.terminal.show_cursor();
    }
}

fn restore_terminal() {
    if !TUI_ACTIVE.swap(false, Ordering::SeqCst) {
        return;
    }
    let _ = disable_raw_mode();
    let mut stdout = io::stdout();
    if MOUSE_ENABLED.swap(false, Ordering::SeqCst) {
        let _ = execute!(stdout, DisableMouseCapture);
    }
    let _ = execute!(stdout, LeaveAlternateScreen);
}

fn install_panic_hook() {
    let prev = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        restore_terminal();
        prev(info);
    }));
}
