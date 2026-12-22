use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use assert_cmd::Command;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use h5nav::export::{ExportFormat, export_dataset};
use h5nav::hdf5::info::{DEFAULT_INFO_MAX_NODES, scan_file_info};
use h5nav::hdf5::preview::{PreviewData, PreviewRequest, read_preview};
use h5nav::hdf5::stats::{compute_histogram, compute_stats};
use h5nav::hdf5::{H5Handle, NodeKind, OpenMode};
use h5nav::tui::app::{App, InspectorTab, Modal};
use h5nav::tui::terminal::TerminalCaps;
use h5nav::tui::ui;
use hdf5::H5Type;
use hdf5::types::VarLenUnicode;
use predicates::prelude::*;
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use tempfile::TempDir;

#[derive(H5Type, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct SamplePoint {
    id: i32,
    val: f64,
}

fn create_fixture(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("sample.h5");
    let file = hdf5::File::create(&path).expect("create fixture");

    // Root attribute
    let title: VarLenUnicode = "h5nav test fixture".parse().unwrap();
    file.new_attr::<VarLenUnicode>()
        .create("title")
        .unwrap()
        .write_scalar(&title)
        .unwrap();
    file.new_attr::<i64>()
        .create("version")
        .unwrap()
        .write_scalar(&2)
        .unwrap();

    // Legacy-style groups (including leading whitespace!)
    let g1 = file.create_group("Group1").unwrap();
    g1.new_attr::<f64>()
        .create("scale")
        .unwrap()
        .write_scalar(&1.5)
        .unwrap();
    let sub = g1.create_group("Subgroup1").unwrap();
    let g2 = file.create_group(" Group2").unwrap();

    // String dataset
    let info_str: VarLenUnicode = "information".parse().unwrap();
    g1.new_dataset::<VarLenUnicode>()
        .create("field1")
        .unwrap()
        .write_scalar(&info_str)
        .unwrap();

    // Zeros dataset (degenerate range for histogram)
    let zeros = vec![0.0_f64; 10];
    g2.new_dataset::<f64>()
        .shape([10])
        .create("field1")
        .unwrap()
        .write(&zeros)
        .unwrap();

    // 0..100 dataset
    let seq: Vec<i64> = (0..100).collect();
    let ds1 = sub
        .new_dataset::<i64>()
        .shape([100])
        .create("field1")
        .unwrap();
    ds1.write(&seq).unwrap();
    let unit: VarLenUnicode = "m/s".parse().unwrap();
    ds1.new_attr::<VarLenUnicode>()
        .create("units")
        .unwrap()
        .write_scalar(&unit)
        .unwrap();

    // Leading-whitespace dataset
    let seq2: Vec<i64> = (0..100).map(|i| i * 2).collect();
    sub.new_dataset::<i64>()
        .shape([100])
        .create(" field2")
        .unwrap()
        .write(&seq2)
        .unwrap();

    // 3D chunked + gzip compressed dataset
    let data3d: Vec<f32> = (0..60).map(|i| i as f32).collect();
    let arr3d = ndarray::Array3::from_shape_vec((3, 4, 5), data3d).unwrap();
    sub.new_dataset_builder()
        .with_data(&arr3d)
        .chunk([1, 4, 5])
        .deflate(6)
        .create("cube_gzip")
        .unwrap();

    // NaN / Inf dataset
    let specials = vec![
        1.0_f64,
        2.0,
        f64::NAN,
        f64::INFINITY,
        3.0,
        f64::NEG_INFINITY,
    ];
    g1.new_dataset::<f64>()
        .shape([6])
        .create("specials")
        .unwrap()
        .write(&specials)
        .unwrap();

    // Compound dataset
    let pts = vec![
        SamplePoint { id: 1, val: 1.5 },
        SamplePoint { id: 2, val: 2.5 },
        SamplePoint { id: 3, val: 3.5 },
    ];
    g1.new_dataset::<SamplePoint>()
        .shape([3])
        .create("points")
        .unwrap()
        .write(&pts)
        .unwrap();

    // Links: soft, dangling soft, and external
    file.link_soft("/Group1/Subgroup1/field1", "soft_to_field1")
        .unwrap();
    file.link_soft("/does/not/exist", "broken_link").unwrap();
    file.link_external("other.h5", "/data", "ext_link").unwrap();

    file.flush().unwrap();
    drop(ds1);
    drop(sub);
    drop(g2);
    drop(g1);
    file.close().unwrap();
    path
}

fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

#[test]
fn test_netcdf3_friendly_error() {
    let dir = TempDir::new().unwrap();
    let nc3 = dir.path().join("classic.nc");
    std::fs::write(&nc3, b"CDF\x01\x00\x00\x00\x00").unwrap();

    let err = match H5Handle::open(&nc3, OpenMode::ReadOnly) {
        Ok(_) => panic!("expected NetCDF-3 open to fail"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("NetCDF-3"), "unexpected error: {err}");

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["info", nc3.to_str().unwrap()])
        .assert()
        .failure()
        .stderr(predicate::str::contains("NetCDF-3"));
}

#[test]
fn test_handle_ro_rw_and_links() {
    let dir = TempDir::new().unwrap();
    let path = create_fixture(&dir);

    let ro = H5Handle::open(&path, OpenMode::ReadOnly).unwrap();
    assert!(ro.unlink("/Group1/field1").is_err());

    // Whitespace fallback resolution
    assert_eq!(ro.resolve_path("/Group2").unwrap(), "/ Group2");
    assert_eq!(
        ro.resolve_path("/Group1/Subgroup1/field2").unwrap(),
        "/Group1/Subgroup1/ field2"
    );

    // Link classification must not crash on dangling/external links
    let children = ro.list_children("/").unwrap();
    let soft = children
        .iter()
        .find(|c| c.name == "soft_to_field1")
        .unwrap();
    assert_eq!(
        soft.kind,
        NodeKind::SoftLink {
            target: "/Group1/Subgroup1/field1".to_string()
        }
    );
    let broken = children.iter().find(|c| c.name == "broken_link").unwrap();
    assert_eq!(
        broken.kind,
        NodeKind::SoftLink {
            target: "/does/not/exist".to_string()
        }
    );
    let ext = children.iter().find(|c| c.name == "ext_link").unwrap();
    assert_eq!(
        ext.kind,
        NodeKind::ExternalLink {
            filename: "other.h5".to_string(),
            target: "/data".to_string()
        }
    );

    drop(ro);

    let rw = H5Handle::open(&path, OpenMode::ReadWrite).unwrap();
    rw.unlink("/Group1/field1").unwrap();
    assert!(!rw.link_exists_exact("/Group1/field1"));
}

#[test]
fn test_stats_histogram_and_specials() {
    let dir = TempDir::new().unwrap();
    let path = create_fixture(&dir);
    let handle = H5Handle::open(&path, OpenMode::ReadOnly).unwrap();
    let cancel = AtomicBool::new(false);

    let stats = compute_stats(&handle, "/Group1/Subgroup1/field1", &cancel)
        .unwrap()
        .unwrap();
    assert_eq!(stats.min, Some(0.0));
    assert_eq!(stats.max, Some(99.0));
    assert!((stats.mean.unwrap() - 49.5).abs() < 1e-12);
    // NumPy ddof=0 std for arange(100) is sqrt((100^2 - 1)/12) = 28.86607...
    let expected_std = ((100.0_f64 * 100.0 - 1.0) / 12.0).sqrt();
    assert!((stats.std.unwrap() - expected_std).abs() < 1e-9);
    assert!((stats.std2.unwrap() - expected_std * 2.0).abs() < 1e-9);
    assert_eq!(stats.nan_count, 0);
    assert_eq!(stats.inf_count, 0);

    let hist = compute_histogram(&handle, "/Group1/Subgroup1/field1", 10, &cancel)
        .unwrap()
        .unwrap();
    assert_eq!(hist.counts, vec![10; 10]);
    assert_eq!(hist.total, 100);

    // Degenerate all-zeros histogram
    let hist_zero = compute_histogram(&handle, "/ Group2/field1", 10, &cancel)
        .unwrap()
        .unwrap();
    assert_eq!(hist_zero.total, 10);
    assert_eq!(hist_zero.counts.iter().sum::<u64>(), 10);

    // NaN / Inf counts
    let sp = compute_stats(&handle, "/Group1/specials", &cancel)
        .unwrap()
        .unwrap();
    assert_eq!(sp.valid_count, 3);
    assert_eq!(sp.nan_count, 1);
    assert_eq!(sp.inf_count, 2);
    assert!((sp.mean.unwrap() - 2.0).abs() < 1e-12);
}

#[test]
fn test_file_info_and_previews() {
    let dir = TempDir::new().unwrap();
    let path = create_fixture(&dir);
    let handle = H5Handle::open(&path, OpenMode::ReadOnly).unwrap();
    let cancel = AtomicBool::new(false);

    let info = scan_file_info(&handle, 5, DEFAULT_INFO_MAX_NODES, &cancel)
        .unwrap()
        .unwrap();
    assert_eq!(info.num_groups, 3);
    assert_eq!(info.num_datasets, 7);
    assert_eq!(info.num_soft_links, 2);
    assert_eq!(info.num_external_links, 1);
    assert_eq!(info.total_attrs, 4);
    assert_eq!(info.filters.get("gzip"), Some(&1));
    assert_eq!(info.root_attrs.len(), 2);
    assert!(!info.largest_datasets.is_empty());

    // String scalar preview
    let p_str = read_preview(
        &handle,
        "/Group1/field1",
        &PreviewRequest::for_shape(&[], 10, 5),
    )
    .unwrap();
    assert!(matches!(p_str, PreviewData::Scalar(s) if s == "information"));

    // 1D slice preview with offset
    let p_1d = read_preview(
        &handle,
        "/Group1/Subgroup1/field1",
        &PreviewRequest {
            fixed_indices: vec![0],
            row_axis: 0,
            col_axis: 0,
            row_offset: 10,
            col_offset: 0,
            max_rows: 5,
            max_cols: 1,
        },
    )
    .unwrap();
    match p_1d {
        PreviewData::Table1D {
            start,
            total,
            values,
        } => {
            assert_eq!(start, 10);
            assert_eq!(total, 100);
            assert_eq!(values, vec!["10", "11", "12", "13", "14"]);
        }
        other => panic!("expected Table1D, got {other:?}"),
    }

    // 3D hyperslab slice preview (fixed index 2 along axis 0)
    let mut req = PreviewRequest::for_shape(&[3, 4, 5], 4, 5);
    req.fixed_indices = vec![2, 0, 0];
    let p_3d = read_preview(&handle, "/Group1/Subgroup1/cube_gzip", &req).unwrap();
    match p_3d {
        PreviewData::Matrix2D { rows, .. } => {
            assert_eq!(rows.len(), 4);
            assert_eq!(rows[0][0], "40");
            assert_eq!(rows[3][4], "59");
        }
        other => panic!("expected Matrix2D, got {other:?}"),
    }

    // Compound preview
    let p_comp = read_preview(
        &handle,
        "/Group1/points",
        &PreviewRequest::for_shape(&[3], 10, 5),
    )
    .unwrap();
    match p_comp {
        PreviewData::Compound { fields, rows, .. } => {
            assert_eq!(fields, vec!["id", "val"]);
            assert_eq!(rows.len(), 3);
            assert_eq!(rows[1], vec!["2", "2.5"]);
        }
        other => panic!("expected Compound, got {other:?}"),
    }

    // Export .npy and .txt
    let npy_out = dir.path().join("field1.npy");
    export_dataset(
        &handle,
        "/Group1/Subgroup1/field1",
        &npy_out,
        ExportFormat::Npy,
    )
    .unwrap();
    assert!(std::fs::metadata(&npy_out).unwrap().len() > 0);

    let txt_out = dir.path().join("field1.txt");
    export_dataset(
        &handle,
        "/Group1/Subgroup1/field1",
        &txt_out,
        ExportFormat::Txt,
    )
    .unwrap();
    let txt = std::fs::read_to_string(&txt_out).unwrap();
    assert_eq!(txt.lines().count(), 100);
}

#[test]
fn test_cli_subcommands() {
    let dir = TempDir::new().unwrap();
    let path = create_fixture(&dir);
    let path_str = path.to_str().unwrap();

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["info", path_str])
        .assert()
        .success()
        .stdout(predicate::str::contains("3 groups, 7 datasets"));

    let json_out = Command::cargo_bin("h5nav")
        .unwrap()
        .args(["info", path_str, "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let parsed: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
    assert_eq!(parsed["num_groups"], 3);
    assert_eq!(parsed["num_datasets"], 7);

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["tree", path_str, "--ascii"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Subgroup1/"))
        .stdout(predicate::str::contains("soft_to_field1 ->"));

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["ls", path_str, "-l"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Group1/"));

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["attrs", path_str, "/"])
        .assert()
        .success()
        .stdout(predicate::str::contains("h5nav test fixture"));

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["stats", path_str, "/Group1/Subgroup1/field1"])
        .assert()
        .success()
        .stdout(predicate::str::contains("4.9500e1").or(predicate::str::contains("4.9500e+01")));

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["pdf", path_str, "/Group1/Subgroup1/field1", "--ascii"])
        .assert()
        .success()
        .stdout(predicate::str::contains("10 buckets"));

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["cat", path_str, "/Group1/field1"])
        .assert()
        .success()
        .stdout(predicate::str::contains("information"));

    Command::cargo_bin("h5nav")
        .unwrap()
        .args(["rm", path_str, "/Group1/field1", "-y"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Deleted /Group1/field1"));
}

#[test]
fn test_tui_render_unicode_ascii_and_interactions() {
    let dir = TempDir::new().unwrap();
    let path = create_fixture(&dir);

    // 1. Standard 120x40 Unicode mode
    let handle = H5Handle::open(&path, OpenMode::ReadOnly).unwrap();
    let mut app = App::new_for_test(
        handle,
        TerminalCaps {
            use_ascii: false,
            no_color: false,
        },
        true,
    )
    .unwrap();
    let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
    terminal.draw(|f| ui::render(f, &mut app)).unwrap();
    let text = buffer_text(&terminal);
    assert!(text.contains("File Info"));
    assert!(text.contains("File Overview (h5info)"));
    assert!(text.contains("Group1/"));

    // Toggle banner off with 'i'
    app.handle_key(key(KeyCode::Char('i')));
    assert!(!app.show_info_banner);
    terminal.draw(|f| ui::render(f, &mut app)).unwrap();
    let text_no_banner = buffer_text(&terminal);
    assert!(!text_no_banner.contains("File Info [i: hide"));

    // Full h5info modal with 'I'
    app.handle_key(key(KeyCode::Char('I')));
    assert!(matches!(app.modal, Some(Modal::FullFileInfo { .. })));
    terminal.draw(|f| ui::render(f, &mut app)).unwrap();
    assert!(buffer_text(&terminal).contains("Full File Info (h5info)"));
    app.handle_key(key(KeyCode::Esc));
    assert!(app.modal.is_none());

    // Navigate to Group1 -> expand -> Subgroup1 -> expand -> field1
    app.handle_key(key(KeyCode::Char('j'))); //  Group2
    app.handle_key(key(KeyCode::Char('j'))); // Group1
    app.handle_key(key(KeyCode::Char('l'))); // expand Group1
    app.handle_key(key(KeyCode::Char('j'))); // Subgroup1
    app.handle_key(key(KeyCode::Char('l'))); // expand Subgroup1
    app.handle_key(key(KeyCode::Char('j'))); //  field2 (dataset)
    app.handle_key(key(KeyCode::Char('j'))); // cube_gzip
    app.handle_key(key(KeyCode::Char('j'))); // field1

    for (k, expected_tab, snippet) in [
        ('1', InspectorTab::Stats, "Statistics"),
        ('2', InspectorTab::Histogram, "Histogram"),
        ('3', InspectorTab::Data, "1D slice"),
        ('4', InspectorTab::Attrs, "m/s"),
    ] {
        app.handle_key(key(KeyCode::Char(k)));
        assert_eq!(app.inspector_tab, expected_tab);
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(
            buffer_text(&terminal).contains(snippet),
            "tab {k} missing '{snippet}'"
        );
    }

    // Help modal
    app.handle_key(key(KeyCode::Char('?')));
    terminal.draw(|f| ui::render(f, &mut app)).unwrap();
    assert!(buffer_text(&terminal).contains("Navigation"));
    app.handle_key(key(KeyCode::Esc));

    // 2. Narrow 80x24 pure ASCII mode — assert EVERY rendered byte is ASCII!
    let handle2 = H5Handle::open(&path, OpenMode::ReadOnly).unwrap();
    let mut app_ascii = App::new_for_test(
        handle2,
        TerminalCaps {
            use_ascii: true,
            no_color: true,
        },
        true,
    )
    .unwrap();
    let mut term_ascii = Terminal::new(TestBackend::new(80, 24)).unwrap();
    term_ascii.draw(|f| ui::render(f, &mut app_ascii)).unwrap();
    let ascii_text = buffer_text(&term_ascii);
    for ch in ascii_text.chars() {
        assert!(
            ch.is_ascii(),
            "non-ASCII character {:?} (U+{:04X}) leaked in --ascii mode",
            ch,
            ch as u32
        );
    }
    assert!(ascii_text.contains("File Info"));

    // Navigate to a dataset in ASCII mode and check all 4 tabs are pure ASCII too.
    app_ascii.handle_key(key(KeyCode::Char('j'))); //  Group2
    app_ascii.handle_key(key(KeyCode::Char('l'))); // expand  Group2
    app_ascii.handle_key(key(KeyCode::Char('j'))); // field1
    for k in ['1', '2', '3', '4'] {
        app_ascii.handle_key(key(KeyCode::Char(k)));
        term_ascii.draw(|f| ui::render(f, &mut app_ascii)).unwrap();
        let tab_text = buffer_text(&term_ascii);
        for ch in tab_text.chars() {
            assert!(
                ch.is_ascii(),
                "non-ASCII character {:?} leaked on tab {k} in --ascii mode",
                ch
            );
        }
    }
}
