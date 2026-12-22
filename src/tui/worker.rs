use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use crate::export::{ExportFormat, export_dataset};
use crate::hdf5::info::{DEFAULT_INFO_MAX_NODES, FileInfo, scan_file_info};
use crate::hdf5::stats::compute_stats_and_histogram;
use crate::hdf5::{H5Handle, HistogramResult, OpenMode, StatsResult};

#[derive(Debug)]
pub enum WorkerRequest {
    ScanInfo {
        job_id: u64,
        file: PathBuf,
        cancel: Arc<AtomicBool>,
    },
    ComputeStats {
        job_id: u64,
        file: PathBuf,
        path: String,
        bins: usize,
        cancel: Arc<AtomicBool>,
    },
    Export {
        file: PathBuf,
        path: String,
        out_path: PathBuf,
        format: ExportFormat,
    },
    Shutdown,
}

#[derive(Debug)]
pub enum WorkerResponse {
    InfoReady {
        job_id: u64,
        result: Result<FileInfo, String>,
    },
    StatsReady {
        job_id: u64,
        path: String,
        bins: usize,
        result: Result<(StatsResult, Option<HistogramResult>), String>,
    },
    ExportDone {
        out_path: PathBuf,
        result: Result<(), String>,
    },
}

pub struct Worker {
    tx: Sender<WorkerRequest>,
    rx: Receiver<WorkerResponse>,
    handle: Option<thread::JoinHandle<()>>,
}

fn get_cached_handle<'a>(
    cache: &'a mut Option<(PathBuf, H5Handle)>,
    path: &PathBuf,
) -> Result<&'a H5Handle, String> {
    let needs_open = cache.as_ref().map(|(p, _)| p != path).unwrap_or(true);
    if needs_open {
        let h = H5Handle::open(path, OpenMode::ReadOnly).map_err(|e| e.to_string())?;
        *cache = Some((path.clone(), h));
    }
    Ok(&cache.as_ref().unwrap().1)
}

impl Worker {
    pub fn spawn() -> Self {
        let (req_tx, req_rx) = mpsc::channel::<WorkerRequest>();
        let (res_tx, res_rx) = mpsc::channel::<WorkerResponse>();

        let handle = thread::spawn(move || {
            let mut cached_handle: Option<(PathBuf, H5Handle)> = None;

            while let Ok(req) = req_rx.recv() {
                match req {
                    WorkerRequest::ScanInfo {
                        job_id,
                        file,
                        cancel,
                    } => {
                        if cancel.load(Ordering::Relaxed) {
                            continue;
                        }
                        let res = get_cached_handle(&mut cached_handle, &file).and_then(|h| {
                            scan_file_info(h, 8, DEFAULT_INFO_MAX_NODES, &cancel)
                                .map_err(|e| e.to_string())
                        });
                        match res {
                            Ok(Some(info)) => {
                                let _ = res_tx.send(WorkerResponse::InfoReady {
                                    job_id,
                                    result: Ok(info),
                                });
                            }
                            Ok(None) => {}
                            Err(e) => {
                                let _ = res_tx.send(WorkerResponse::InfoReady {
                                    job_id,
                                    result: Err(e),
                                });
                            }
                        }
                    }
                    WorkerRequest::ComputeStats {
                        job_id,
                        file,
                        path,
                        bins,
                        cancel,
                    } => {
                        if cancel.load(Ordering::Relaxed) {
                            continue;
                        }
                        let res = get_cached_handle(&mut cached_handle, &file).and_then(|h| {
                            compute_stats_and_histogram(h, &path, bins, &cancel)
                                .map_err(|e| e.to_string())
                        });
                        match res {
                            Ok(Some(pair)) => {
                                let _ = res_tx.send(WorkerResponse::StatsReady {
                                    job_id,
                                    path,
                                    bins,
                                    result: Ok(pair),
                                });
                            }
                            Ok(None) => {}
                            Err(e) => {
                                let _ = res_tx.send(WorkerResponse::StatsReady {
                                    job_id,
                                    path,
                                    bins,
                                    result: Err(e),
                                });
                            }
                        }
                    }
                    WorkerRequest::Export {
                        file,
                        path,
                        out_path,
                        format,
                    } => {
                        let res = get_cached_handle(&mut cached_handle, &file).and_then(|h| {
                            export_dataset(h, &path, &out_path, format).map_err(|e| e.to_string())
                        });
                        let _ = res_tx.send(WorkerResponse::ExportDone {
                            out_path,
                            result: res,
                        });
                    }
                    WorkerRequest::Shutdown => break,
                }
            }
        });

        Self {
            tx: req_tx,
            rx: res_rx,
            handle: Some(handle),
        }
    }

    pub fn send(&self, req: WorkerRequest) {
        let _ = self.tx.send(req);
    }

    pub fn try_recv(&self) -> Option<WorkerResponse> {
        self.rx.try_recv().ok()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.tx.send(WorkerRequest::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
