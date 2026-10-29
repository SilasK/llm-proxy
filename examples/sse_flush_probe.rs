//! Probe: does a small write to a `tiny_http::Response` body reach the client
//! while the body reader is otherwise silent?
//!
//! Run one variant per process: `cargo run --release --example sse_flush_probe -- small|padded`
//! The body reader emits nothing for 5s, then writes the probe payload, then
//! emits nothing for another 5s, then a final event and EOF. A client that
//! timestamps arrivals shows whether the mid-silence payload was flushed.

use std::io::{self, Read};
use std::thread;
use std::time::Duration;
use tiny_http::{Header, Response, Server, StatusCode};

struct Scripted {
    steps: Vec<(u64, Vec<u8>)>,
    idx: usize,
    cursor: usize,
}

impl Read for Scripted {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        loop {
            let Some((delay_ms, payload)) = self.steps.get(self.idx) else {
                return Ok(0);
            };
            if self.cursor == 0 && *delay_ms > 0 {
                thread::sleep(Duration::from_millis(*delay_ms));
            }
            if self.cursor >= payload.len() {
                self.idx += 1;
                self.cursor = 0;
                continue;
            }
            let n = out.len().min(payload.len() - self.cursor);
            out[..n].copy_from_slice(&payload[self.cursor..self.cursor + n]);
            self.cursor += n;
            return Ok(n);
        }
    }
}

fn main() {
    let variant = std::env::args().nth(1).unwrap_or_else(|| "padded".into());
    let payload: Vec<u8> = match variant.as_str() {
        "small" => b": keepalive\n\n".to_vec(),
        "padded" => {
            let mut v = Vec::with_capacity(2048);
            while v.len() < 2048 {
                v.extend_from_slice(b": keepalive\n");
            }
            v
        }
        _ => {
            let mut v = Vec::with_capacity(12288);
            while v.len() < 12288 {
                v.extend_from_slice(b": keepalive\n");
            }
            v
        }
    };
    let port: u16 = std::env::args()
        .nth(2)
        .and_then(|p| p.parse().ok())
        .unwrap_or(18123);
    let server = Server::http(("127.0.0.1", port)).unwrap();
    eprintln!("probe listening on 127.0.0.1:{} variant={}", port, variant);
    let req = server.recv().unwrap();
    let body = Scripted {
        steps: vec![
            (5000, payload),                    // "keepalive" during silence
            (5000, b"data: {\"x\":1}\n\n".to_vec()), // first real event
        ],
        idx: 0,
        cursor: 0,
    };
    let resp = Response::new(
        StatusCode(200),
        vec![Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap()],
        body,
        None,
        None,
    );
    req.respond(resp).unwrap();
}
