use std::time::{SystemTime, UNIX_EPOCH};

/// Format a byte count into a human-readable string (binary units: B, KiB, MiB, GiB, TiB).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MIB {
        format!("{:.2} KiB", b / KIB)
    } else if b < GIB {
        format!("{:.2} MiB", b / MIB)
    } else if b < TIB {
        format!("{:.2} GiB", b / GIB)
    } else {
        format!("{:.2} TiB", b / TIB)
    }
}

/// Format an HDF5 shape slice like Python/NumPy: `()`, `(100,)`, `(64, 128)`.
pub fn format_shape(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        }
    }
}

/// Format a floating-point number cleanly in scientific notation.
pub fn format_sci(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "Inf".to_string()
        } else {
            "-Inf".to_string()
        }
    } else if v.is_sign_negative() {
        format!("{v:.4e}")
    } else {
        format!(" {v:.4e}")
    }
}

/// Format a floating-point value compactly for table cells / previews.
pub fn format_cell_f64(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "Inf".to_string()
        } else {
            "-Inf".to_string()
        }
    } else if v == 0.0 {
        "0".to_string()
    } else {
        let abs = v.abs();
        if (1e-3..1e5).contains(&abs) {
            let s = format!("{v:.6}");
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            format!("{v:.4e}")
        }
    }
}

/// Format a SystemTime as UTC `YYYY-MM-DD HH:MM:SS UTC` without pulling in heavy date crates.
pub fn format_system_time_utc(t: SystemTime) -> Option<String> {
    let secs = t.duration_since(UNIX_EPOCH).ok()?.as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };

    Some(format!(
        "{y:04}-{m:02}-{d:02} {hour:02}:{min:02}:{sec:02} UTC"
    ))
}

/// Sanitize a dataset name for use as a default local filename (strips leading whitespace and path separators).
pub fn sanitize_filename(name: &str) -> String {
    let trimmed = name.trim();
    let cleaned: String = trimmed
        .chars()
        .map(|c| match c {
            '/' | '\\' | '\0' => '_',
            _ => c,
        })
        .collect();
    if cleaned.is_empty() {
        "dataset".to_string()
    } else {
        cleaned
    }
}

/// Render a single histogram bar of width up to `max_width`.
pub fn render_bar(
    count: u64,
    max_count: u64,
    max_width: usize,
    log_scale: bool,
    ascii: bool,
) -> String {
    if max_width == 0 || max_count == 0 || count == 0 {
        return String::new();
    }
    let frac = if log_scale {
        let num = (count as f64 + 1.0).ln();
        let den = (max_count as f64 + 1.0).ln();
        if den > 0.0 { num / den } else { 0.0 }
    } else {
        count as f64 / max_count as f64
    };
    let fill = if ascii { '#' } else { '█' };
    let full_cells = (frac * max_width as f64).round() as usize;
    let n = full_cells.max(1).min(max_width);
    std::iter::repeat_n(fill, n).collect()
}

/// Join a parent HDF5 path and a child link name without stripping whitespace.
pub fn join_h5_path(parent: &str, name: &str) -> String {
    if parent == "/" || parent.is_empty() {
        format!("/{name}")
    } else {
        format!("{}/{name}", parent.trim_end_matches('/'))
    }
}

/// Split an HDF5 path into `(parent_group, child_name)`.
pub fn split_h5_path(path: &str) -> Option<(String, String)> {
    let normalized = normalize_h5_path(path);
    if normalized == "/" {
        return None;
    }
    match normalized.rfind('/') {
        Some(0) => Some(("/".to_string(), normalized[1..].to_string())),
        Some(idx) => Some((
            normalized[..idx].to_string(),
            normalized[idx + 1..].to_string(),
        )),
        None => None,
    }
}

/// Normalize an HDF5 path (ensures leading `/`, removes trailing `/` unless root, preserves whitespace in names).
pub fn normalize_h5_path(path: &str) -> String {
    if path.is_empty() || path == "/" {
        return "/".to_string();
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", parts.join("/"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.00 KiB");
        assert_eq!(format_bytes(1024 * 1024 * 3), "3.00 MiB");
    }

    #[test]
    fn test_format_shape() {
        assert_eq!(format_shape(&[]), "()");
        assert_eq!(format_shape(&[100]), "(100,)");
        assert_eq!(format_shape(&[4, 8, 16]), "(4, 8, 16)");
    }

    #[test]
    fn test_join_and_split_preserve_leading_whitespace() {
        let p = join_h5_path("/", " Group2");
        assert_eq!(p, "/ Group2");
        let p2 = join_h5_path(&p, " field2");
        assert_eq!(p2, "/ Group2/ field2");
        assert_eq!(
            split_h5_path(&p2),
            Some(("/ Group2".to_string(), " field2".to_string()))
        );
        assert_eq!(split_h5_path("/"), None);
    }

    #[test]
    fn test_normalize_h5_path() {
        assert_eq!(normalize_h5_path(""), "/");
        assert_eq!(normalize_h5_path("/"), "/");
        assert_eq!(normalize_h5_path("Group1/Subgroup1/"), "/Group1/Subgroup1");
        assert_eq!(normalize_h5_path("/ Group2/field1"), "/ Group2/field1");
    }

    #[test]
    fn test_format_epoch() {
        assert_eq!(
            format_system_time_utc(UNIX_EPOCH),
            Some("1970-01-01 00:00:00 UTC".to_string())
        );
    }
}
