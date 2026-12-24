//! HTTP `Range` / `206 Partial Content` / `416 Range Not Satisfiable` byte-slice framing for
//! Core 3 Linux wireless DNG/JPEG transfer smoke testing.
//!
//! Built strictly on `http` and `http-range-header` (no raw sockets or hand-rolled HTTP/1.1).

use http::header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE};
use http::{HeaderValue, Response, StatusCode};
use http_range_header::parse_range_header;

/// Byte slice payload paired with its HTTP response status and headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteSlice<'a> {
    pub offset: usize,
    pub bytes: &'a [u8],
}

/// Frames a single-range HTTP response (`200`, `206`, or `416`) over an in-memory file buffer
/// (matching the zero-copy offset+length metadata passed to a `sendfile`-style Core 3 handler).
///
/// - `None` -> `200 OK` with full body and `Accept-Ranges: bytes`.
/// - Valid single range -> `206 Partial Content` with `Content-Range: bytes start-end/total`.
/// - Valid multi-range -> `200 OK` full representation (RFC 9110 §14.2; avoids multipart
///   buffering in Core 3's constrained 191 MiB Linux RAM on GR III/IIIx).
/// - Malformed or unsatisfiable range (including empty resource) -> `416 Range Not Satisfiable`
///   with `Content-Range: bytes */total` and empty body.
pub fn frame_range_response<'a>(
    data: &'a [u8],
    range_header: Option<&str>,
    content_type: &'static str,
) -> Response<ByteSlice<'a>> {
    let total = data.len() as u64;
    let Some(raw) = range_header else {
        return full_response(data, content_type);
    };
    if total == 0 {
        return unsatisfiable_response(0);
    }
    let Ok(parsed) = parse_range_header(raw) else {
        return unsatisfiable_response(total);
    };
    let Ok(ranges) = parsed.validate(total) else {
        return unsatisfiable_response(total);
    };
    match ranges.as_slice() {
        [single] => {
            let start = *single.start();
            let end = *single.end();
            let s = start as usize;
            let e = (end as usize) + 1;
            let slice = &data[s..e];
            let mut resp = Response::new(ByteSlice {
                offset: s,
                bytes: slice,
            });
            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
            let h = resp.headers_mut();
            h.insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            h.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
            h.insert(CONTENT_LENGTH, HeaderValue::from(slice.len() as u64));
            let cr = format!("bytes {start}-{end}/{total}");
            h.insert(
                CONTENT_RANGE,
                HeaderValue::from_str(&cr).expect("ASCII decimal Content-Range"),
            );
            resp
        }
        [] => unsatisfiable_response(total),
        _ => full_response(data, content_type),
    }
}

fn full_response<'a>(data: &'a [u8], content_type: &'static str) -> Response<ByteSlice<'a>> {
    let mut resp = Response::new(ByteSlice {
        offset: 0,
        bytes: data,
    });
    *resp.status_mut() = StatusCode::OK;
    let h = resp.headers_mut();
    h.insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    h.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    h.insert(CONTENT_LENGTH, HeaderValue::from(data.len() as u64));
    resp
}

fn unsatisfiable_response(total: u64) -> Response<ByteSlice<'static>> {
    let mut resp = Response::new(ByteSlice {
        offset: 0,
        bytes: &[],
    });
    *resp.status_mut() = StatusCode::RANGE_NOT_SATISFIABLE;
    let h = resp.headers_mut();
    h.insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    h.insert(CONTENT_LENGTH, HeaderValue::from_static("0"));
    let cr = format!("bytes */{total}");
    h.insert(
        CONTENT_RANGE,
        HeaderValue::from_str(&cr).expect("ASCII decimal Content-Range"),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_framing_covers_200_206_416_and_chunk_reassembly() {
        let payload: Vec<u8> = (0..4099_usize)
            .map(|i| ((i * 37 + 11) & 0xff) as u8)
            .collect();
        let ct = "image/x-adobe-dng";

        let r_full = frame_range_response(&payload, None, ct);
        assert_eq!(r_full.status(), StatusCode::OK);
        assert_eq!(r_full.body().bytes.len(), 4099);

        // Reassemble via 1024-byte resumable Range/206 chunks.
        let mut rebuilt = Vec::new();
        for start in (0..payload.len()).step_by(1024) {
            let hdr = format!("bytes={start}-{}", start + 1023);
            let r = frame_range_response(&payload, Some(&hdr), ct);
            assert_eq!(r.status(), StatusCode::PARTIAL_CONTENT);
            assert_eq!(r.body().offset, start);
            rebuilt.extend_from_slice(r.body().bytes);
        }
        assert_eq!(rebuilt, payload);

        // Suffix and open-ended ranges.
        let r_suf = frame_range_response(&payload, Some("bytes=-3"), ct);
        assert_eq!(r_suf.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(r_suf.headers()[CONTENT_RANGE], "bytes 4096-4098/4099");
        assert_eq!(r_suf.body().bytes, &payload[4096..]);

        let r_open = frame_range_response(&payload, Some("bytes=4098-"), ct);
        assert_eq!(r_open.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(r_open.headers()[CONTENT_RANGE], "bytes 4098-4098/4099");

        // Multi-range falls back cleanly to 200 OK.
        let r_multi = frame_range_response(&payload, Some("bytes=0-10, 20-30"), ct);
        assert_eq!(r_multi.status(), StatusCode::OK);

        // Unsatisfiable / malformed / empty.
        for bad in [
            "bytes=4099-",
            "bytes=500-100",
            "bytes=-0",
            "items=0-5",
            "bogus",
        ] {
            let r = frame_range_response(&payload, Some(bad), ct);
            assert_eq!(r.status(), StatusCode::RANGE_NOT_SATISFIABLE, "hdr={bad}");
            assert_eq!(r.headers()[CONTENT_RANGE], "bytes */4099");
            assert!(r.body().bytes.is_empty());
        }
        let r_empty = frame_range_response(&[], Some("bytes=0-0"), ct);
        assert_eq!(r_empty.status(), StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(r_empty.headers()[CONTENT_RANGE], "bytes */0");
    }
}
