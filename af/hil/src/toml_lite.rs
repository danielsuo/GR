//! Minimal, strict TOML config parser for declarative `SafetyLimits` and
//! `CameraHilProfile` files (zero silent defaults, duplicate/unknown keys fail closed).

use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Typed TOML value supporting flat keys, `[section]` tables, and `[[array]]` tables.
#[derive(Debug, Clone, PartialEq)]
pub enum TomlVal {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Table(TomlTable),
    Array(Vec<TomlVal>),
}

/// Ordered key-value TOML table with strict accessor helpers.
pub type TomlTable = BTreeMap<String, TomlVal>;

/// Line-attributed TOML parsing or schema-validation error.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TomlError {
    #[error("TOML syntax error on line {line}: {reason}")]
    Syntax { line: usize, reason: String },
    #[error("duplicate TOML key `{key}` on line {line}")]
    DuplicateKey { line: usize, key: String },
    #[error("missing required key `{key}`")]
    MissingKey { key: String },
    #[error("unknown key `{key}` (fail-closed schema check)")]
    UnknownKey { key: String },
    #[error("type mismatch for key `{key}`: expected {expected}")]
    TypeMismatch { key: String, expected: &'static str },
    #[error("value out of range for key `{key}`: {reason}")]
    OutOfRange { key: String, reason: String },
}

enum SectionPath {
    Root,
    Table(Vec<String>),
    ArrayItem(Vec<String>),
}

/// Parses a UTF-8 TOML document into a [`TomlTable`].
pub fn parse_toml(input: &str) -> Result<TomlTable, TomlError> {
    let mut root = TomlTable::new();
    let mut section = SectionPath::Root;
    let mut explicit_tables: BTreeSet<String> = BTreeSet::new();

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_comment(raw_line, line_no)?.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(inner) = line.strip_prefix("[[") {
            let Some(hdr) = inner.strip_suffix("]]") else {
                return Err(TomlError::Syntax {
                    line: line_no,
                    reason: "unterminated `[[array]]` header".to_string(),
                });
            };
            let path = parse_dotted_ident(hdr.trim(), line_no)?;
            push_array_table(&mut root, &path, line_no)?;
            section = SectionPath::ArrayItem(path);
            continue;
        }
        if let Some(inner) = line.strip_prefix('[') {
            let Some(hdr) = inner.strip_suffix(']') else {
                return Err(TomlError::Syntax {
                    line: line_no,
                    reason: "unterminated `[table]` header".to_string(),
                });
            };
            let path = parse_dotted_ident(hdr.trim(), line_no)?;
            let joined = path.join(".");
            if !explicit_tables.insert(joined.clone()) {
                return Err(TomlError::DuplicateKey {
                    line: line_no,
                    key: joined,
                });
            }
            let _ = ensure_table(&mut root, &path, line_no)?;
            section = SectionPath::Table(path);
            continue;
        }

        let Some(eq_idx) = find_top_level_eq(line) else {
            return Err(TomlError::Syntax {
                line: line_no,
                reason: "expected `key = value`".to_string(),
            });
        };
        let key = parse_single_ident(line[..eq_idx].trim(), line_no)?;
        let val = parse_value(line[eq_idx + 1..].trim(), line_no)?;
        let (target, prefix) = match &section {
            SectionPath::Root => (&mut root, String::new()),
            SectionPath::Table(path) => (ensure_table(&mut root, path, line_no)?, path.join(".")),
            SectionPath::ArrayItem(path) => (
                current_array_table(&mut root, path, line_no)?,
                path.join("."),
            ),
        };
        if target.contains_key(&key) {
            let full = if prefix.is_empty() {
                key
            } else {
                format!("{prefix}.{key}")
            };
            return Err(TomlError::DuplicateKey {
                line: line_no,
                key: full,
            });
        }
        target.insert(key, val);
    }

    Ok(root)
}

/// Rejects any key in `tbl` not present in `allowed`.
pub fn reject_unknown_keys(
    tbl: &TomlTable,
    prefix: &str,
    allowed: &[&str],
) -> Result<(), TomlError> {
    for k in tbl.keys() {
        if !allowed.contains(&k.as_str()) {
            let full = if prefix.is_empty() {
                k.clone()
            } else {
                format!("{prefix}.{k}")
            };
            return Err(TomlError::UnknownKey { key: full });
        }
    }
    Ok(())
}

pub fn req_str(tbl: &TomlTable, prefix: &str, key: &str) -> Result<String, TomlError> {
    match opt_str(tbl, prefix, key)? {
        Some(v) => Ok(v),
        None => Err(TomlError::MissingKey {
            key: qualify(prefix, key),
        }),
    }
}

pub fn opt_str(tbl: &TomlTable, prefix: &str, key: &str) -> Result<Option<String>, TomlError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(TomlVal::Str(s)) => Ok(Some(s.clone())),
        Some(_) => Err(TomlError::TypeMismatch {
            key: qualify(prefix, key),
            expected: "string",
        }),
    }
}

pub fn req_bool(tbl: &TomlTable, prefix: &str, key: &str) -> Result<bool, TomlError> {
    match opt_bool(tbl, prefix, key)? {
        Some(v) => Ok(v),
        None => Err(TomlError::MissingKey {
            key: qualify(prefix, key),
        }),
    }
}

pub fn opt_bool(tbl: &TomlTable, prefix: &str, key: &str) -> Result<Option<bool>, TomlError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(TomlVal::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(TomlError::TypeMismatch {
            key: qualify(prefix, key),
            expected: "boolean",
        }),
    }
}

pub fn req_i64(tbl: &TomlTable, prefix: &str, key: &str) -> Result<i64, TomlError> {
    match opt_i64(tbl, prefix, key)? {
        Some(v) => Ok(v),
        None => Err(TomlError::MissingKey {
            key: qualify(prefix, key),
        }),
    }
}

pub fn opt_i64(tbl: &TomlTable, prefix: &str, key: &str) -> Result<Option<i64>, TomlError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(TomlVal::Int(n)) => Ok(Some(*n)),
        Some(_) => Err(TomlError::TypeMismatch {
            key: qualify(prefix, key),
            expected: "integer",
        }),
    }
}

pub fn req_i32(tbl: &TomlTable, prefix: &str, key: &str) -> Result<i32, TomlError> {
    let v = req_i64(tbl, prefix, key)?;
    i32::try_from(v).map_err(|_| TomlError::OutOfRange {
        key: qualify(prefix, key),
        reason: format!("{v} does not fit in i32"),
    })
}

pub fn req_i16(tbl: &TomlTable, prefix: &str, key: &str) -> Result<i16, TomlError> {
    let v = req_i64(tbl, prefix, key)?;
    i16::try_from(v).map_err(|_| TomlError::OutOfRange {
        key: qualify(prefix, key),
        reason: format!("{v} does not fit in i16"),
    })
}

pub fn req_u32(tbl: &TomlTable, prefix: &str, key: &str) -> Result<u32, TomlError> {
    let v = req_i64(tbl, prefix, key)?;
    u32::try_from(v).map_err(|_| TomlError::OutOfRange {
        key: qualify(prefix, key),
        reason: format!("{v} must be in 0..={}", u32::MAX),
    })
}

pub fn req_u8(tbl: &TomlTable, prefix: &str, key: &str) -> Result<u8, TomlError> {
    let v = req_i64(tbl, prefix, key)?;
    u8::try_from(v).map_err(|_| TomlError::OutOfRange {
        key: qualify(prefix, key),
        reason: format!("{v} must be in 0..=255"),
    })
}

pub fn req_usize(tbl: &TomlTable, prefix: &str, key: &str) -> Result<usize, TomlError> {
    let v = req_i64(tbl, prefix, key)?;
    usize::try_from(v).map_err(|_| TomlError::OutOfRange {
        key: qualify(prefix, key),
        reason: format!("{v} must be non-negative"),
    })
}

pub fn opt_f64(tbl: &TomlTable, prefix: &str, key: &str) -> Result<Option<f64>, TomlError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(TomlVal::Float(x)) if x.is_finite() => Ok(Some(*x)),
        Some(TomlVal::Int(n)) => Ok(Some(*n as f64)),
        Some(TomlVal::Float(_)) => Err(TomlError::OutOfRange {
            key: qualify(prefix, key),
            reason: "non-finite float forbidden".to_string(),
        }),
        Some(_) => Err(TomlError::TypeMismatch {
            key: qualify(prefix, key),
            expected: "float",
        }),
    }
}

pub fn req_f64(tbl: &TomlTable, prefix: &str, key: &str) -> Result<f64, TomlError> {
    match opt_f64(tbl, prefix, key)? {
        Some(v) => Ok(v),
        None => Err(TomlError::MissingKey {
            key: qualify(prefix, key),
        }),
    }
}

pub fn opt_table_array<'a>(
    tbl: &'a TomlTable,
    prefix: &str,
    key: &str,
) -> Result<Vec<&'a TomlTable>, TomlError> {
    match tbl.get(key) {
        None => Ok(Vec::new()),
        Some(TomlVal::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    TomlVal::Table(t) => out.push(t),
                    _ => {
                        return Err(TomlError::TypeMismatch {
                            key: qualify(prefix, key),
                            expected: "array of tables",
                        });
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err(TomlError::TypeMismatch {
            key: qualify(prefix, key),
            expected: "array of tables",
        }),
    }
}

fn qualify(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.to_string()
    } else {
        format!("{prefix}.{key}")
    }
}

fn strip_comment(line: &str, line_no: usize) -> Result<&str, TomlError> {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'#' {
            return Ok(&line[..i]);
        }
    }
    if in_str {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: "unterminated string literal".to_string(),
        });
    }
    Ok(line)
}

fn find_top_level_eq(line: &str) -> Option<usize> {
    let mut in_str = false;
    let mut escaped = false;
    for (i, b) in line.bytes().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'=' {
            return Some(i);
        }
    }
    None
}

fn parse_single_ident(raw: &str, line_no: usize) -> Result<String, TomlError> {
    if raw.is_empty()
        || !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: format!("invalid bare key `{raw}`"),
        });
    }
    Ok(raw.to_string())
}

fn parse_dotted_ident(raw: &str, line_no: usize) -> Result<Vec<String>, TomlError> {
    if raw.is_empty() {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: "empty table header".to_string(),
        });
    }
    raw.split('.')
        .map(|s| parse_single_ident(s.trim(), line_no))
        .collect()
}

fn ensure_table<'a>(
    root: &'a mut TomlTable,
    path: &[String],
    line_no: usize,
) -> Result<&'a mut TomlTable, TomlError> {
    let mut cur = root;
    for seg in path {
        let entry = cur
            .entry(seg.clone())
            .or_insert_with(|| TomlVal::Table(TomlTable::new()));
        cur = match entry {
            TomlVal::Table(t) => t,
            TomlVal::Array(items) => match items.last_mut() {
                Some(TomlVal::Table(t)) => t,
                _ => {
                    return Err(TomlError::Syntax {
                        line: line_no,
                        reason: format!("`{seg}` is not a table"),
                    });
                }
            },
            _ => {
                return Err(TomlError::Syntax {
                    line: line_no,
                    reason: format!("`{seg}` conflicts with non-table key"),
                });
            }
        };
    }
    Ok(cur)
}

fn push_array_table(
    root: &mut TomlTable,
    path: &[String],
    line_no: usize,
) -> Result<(), TomlError> {
    let Some((last, parents)) = path.split_last() else {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: "empty array-of-tables path".to_string(),
        });
    };
    let parent = ensure_table(root, parents, line_no)?;
    let entry = parent
        .entry(last.clone())
        .or_insert_with(|| TomlVal::Array(Vec::new()));
    match entry {
        TomlVal::Array(items) => {
            items.push(TomlVal::Table(TomlTable::new()));
            Ok(())
        }
        _ => Err(TomlError::DuplicateKey {
            line: line_no,
            key: path.join("."),
        }),
    }
}

fn current_array_table<'a>(
    root: &'a mut TomlTable,
    path: &[String],
    line_no: usize,
) -> Result<&'a mut TomlTable, TomlError> {
    let Some((last, parents)) = path.split_last() else {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: "empty array path".to_string(),
        });
    };
    let parent = ensure_table(root, parents, line_no)?;
    match parent.get_mut(last) {
        Some(TomlVal::Array(items)) => match items.last_mut() {
            Some(TomlVal::Table(t)) => Ok(t),
            _ => Err(TomlError::Syntax {
                line: line_no,
                reason: "empty array-of-tables".to_string(),
            }),
        },
        _ => Err(TomlError::Syntax {
            line: line_no,
            reason: "missing array-of-tables".to_string(),
        }),
    }
}

fn parse_value(raw: &str, line_no: usize) -> Result<TomlVal, TomlError> {
    if raw.is_empty() {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: "empty value".to_string(),
        });
    }
    if raw == "true" {
        return Ok(TomlVal::Bool(true));
    }
    if raw == "false" {
        return Ok(TomlVal::Bool(false));
    }
    if raw.starts_with('"') {
        return parse_quoted_str(raw, line_no).map(TomlVal::Str);
    }
    if let Some(inner) = raw.strip_prefix('[') {
        let Some(body) = inner.strip_suffix(']') else {
            return Err(TomlError::Syntax {
                line: line_no,
                reason: "unterminated inline array".to_string(),
            });
        };
        let parts = split_inline_array(body, line_no)?;
        let mut vals = Vec::with_capacity(parts.len());
        for p in parts {
            vals.push(parse_value(p, line_no)?);
        }
        return Ok(TomlVal::Array(vals));
    }

    let cleaned = raw.replace('_', "");
    if let Some(hex_digits) = cleaned.strip_prefix("0x") {
        let n = i64::from_str_radix(hex_digits, 16).map_err(|_| TomlError::Syntax {
            line: line_no,
            reason: format!("invalid hex integer `{raw}`"),
        })?;
        return Ok(TomlVal::Int(n));
    }
    if !cleaned.contains('.') && !cleaned.contains('e') && !cleaned.contains('E') {
        if let Ok(n) = cleaned.parse::<i64>() {
            return Ok(TomlVal::Int(n));
        }
    }
    let f = cleaned.parse::<f64>().map_err(|_| TomlError::Syntax {
        line: line_no,
        reason: format!("invalid scalar `{raw}`"),
    })?;
    if !f.is_finite() {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: format!("non-finite float `{raw}` forbidden"),
        });
    }
    Ok(TomlVal::Float(f))
}

fn parse_quoted_str(raw: &str, line_no: usize) -> Result<String, TomlError> {
    if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
        return Err(TomlError::Syntax {
            line: line_no,
            reason: format!("malformed quoted string `{raw}`"),
        });
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                other => {
                    return Err(TomlError::Syntax {
                        line: line_no,
                        reason: format!("unsupported escape `\\{other:?}`"),
                    });
                }
            }
        } else if c == '"' {
            return Err(TomlError::Syntax {
                line: line_no,
                reason: "unescaped quote in string literal".to_string(),
            });
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn split_inline_array(body: &str, line_no: usize) -> Result<Vec<&str>, TomlError> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut depth = 0i32;
    for (i, b) in trimmed.bytes().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth < 0 {
                    return Err(TomlError::Syntax {
                        line: line_no,
                        reason: "unbalanced `]` in array".to_string(),
                    });
                }
            }
            b',' if depth == 0 => {
                let item = trimmed[start..i].trim();
                if item.is_empty() {
                    return Err(TomlError::Syntax {
                        line: line_no,
                        reason: "empty element in array".to_string(),
                    });
                }
                parts.push(item);
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = trimmed[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    Ok(parts)
}
