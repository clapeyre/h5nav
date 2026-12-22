use std::process::ExitCode;

use clap::Parser;
use h5nav::cli::{Cli, run_subcommand};
use h5nav::hdf5::OpenMode;
use h5nav::tui::{TuiOptions, run as run_tui};

fn main() -> ExitCode {
    // Prevent libhdf5 from printing raw C error traces to stderr (which breaks the TUI).
    hdf5::silence_errors(true);

    let cli = Cli::parse();
    let result = match cli.command {
        Some(cmd) => run_subcommand(cmd),
        None => run_tui(TuiOptions {
            file: cli.file,
            mode: if cli.write {
                OpenMode::ReadWrite
            } else {
                OpenMode::ReadOnly
            },
            force_ascii: cli.ascii,
            no_mouse: cli.no_mouse,
            no_info: cli.no_info,
        }),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
