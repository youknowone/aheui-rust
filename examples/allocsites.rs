//! Allocation-site census for an aheui JIT run.
//!
//! ```text
//! cargo run --release --example allocsites -- program.aheui < program-stdin
//! ```
//!
//! The global allocator is scoped to this example and uses `System`; the aheui
//! binary's `mimalloc` allocator is not linked here.
//!
//! Total allocation counts are exact. Stack attribution is optional, windowed,
//! and budgeted because capturing a backtrace for every allocation is too
//! expensive. Allocations are grouped by captured stack rather than size.
//!
//! A `std::process::exit` path skips the final report; the census is printed
//! to stderr before exiting with the program's status.
//!
//! # Environment
//!
//! | var | default | meaning |
//! |---|---|---|
//! | `AHEUI_ALLOCSITES` | unset | set to `1` to capture stacks at all |
//! | `AHEUI_ALLOCSITES_AFTER` | 0 | skip this many allocations first (startup) |
//! | `AHEUI_ALLOCSITES_BUDGET` | 20000 | stop capturing after this many stacks |
//! | `AHEUI_ALLOCSITES_EVERY` | 1 | capture 1 in N of the eligible allocations |
//! | `AHEUI_ALLOCSITES_ROWS` | 40 | how many site rows to print |
//! | `AHEUI_ALLOCSITES_LINES` | unset | append `@file:line` to each frame (needs line tables) |
//! | `AHEUI_ALLOCSITES_SIZES` | unset | split each site by request size |

use parking_lot::Mutex;
use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Every allocation the program makes, whatever the configuration. Exact.
static TOTAL_ALLOCS: AtomicU64 = AtomicU64::new(0);
/// Sum of sizes requested via `alloc` / `realloc`. Exact. Realloc counts the
/// new size, matching the "realloc is an allocation" rule below.
static TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);
/// Allocations made by the capture machinery itself, kept out of `TOTAL_ALLOCS`
/// so that turning capture on does not change the number capture is measuring.
static INSTRUMENT_ALLOCS: AtomicU64 = AtomicU64::new(0);
/// Allocations that fell inside the capture window and were eligible to be
/// attributed (before `_EVERY` sampling).
static ELIGIBLE: AtomicU64 = AtomicU64::new(0);
/// Stacks actually recorded. `<= ELIGIBLE`.
static CAPTURED: AtomicU64 = AtomicU64::new(0);
/// Samples lost because another thread held the site map. Reported: a silent
/// drop would understate a site by an unknown amount.
static LOST_CONTENDED: AtomicU64 = AtomicU64::new(0);

static CAPTURE_ON: AtomicBool = AtomicBool::new(false);
static AFTER: AtomicU64 = AtomicU64::new(0);
static BUDGET: AtomicU64 = AtomicU64::new(20_000);
static EVERY: AtomicU64 = AtomicU64::new(1);
static ROWS: AtomicUsize = AtomicUsize::new(40);

/// Site signature -> count. `try_lock` keeps the allocator non-blocking.
static SITES: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

std::thread_local! {
    /// `Backtrace::force_capture`, `format!` and `HashMap::insert` all
    /// allocate, and those allocations re-enter `alloc` immediately. Without
    /// this the first capture recurses until the stack ends. Re-entrancy is
    /// per-thread even though the counters are not. `const`-initialised so
    /// first access does not itself allocate.
    static IN_CAPTURE: Cell<bool> = const { Cell::new(false) };
}

struct Counting;

/// True while this thread is inside the capture machinery.
fn in_capture() -> bool {
    IN_CAPTURE.try_with(Cell::get).unwrap_or(true)
}

fn count_program_alloc(size: usize) {
    let n = TOTAL_ALLOCS.fetch_add(1, Relaxed) + 1;
    TOTAL_BYTES.fetch_add(size as u64, Relaxed);
    if CAPTURE_ON.load(Relaxed) {
        maybe_capture(n, size);
    }
}

#[cold]
#[inline(never)]
fn record_site(size: usize) {
    if IN_CAPTURE.try_with(|c| c.replace(true)).unwrap_or(true) {
        return;
    }
    let bt = Backtrace::force_capture();
    let mut sig = interesting_frames(&format!("{bt}"));
    // `AHEUI_ALLOCSITES_SIZES=1` splits a site by request size, which names
    // the allocated type when one inlined frame hides several of them.
    if !sig.is_empty() && std::env::var_os("AHEUI_ALLOCSITES_SIZES").is_some() {
        sig = format!("[{size}B] {sig}");
    }
    if !sig.is_empty() {
        match SITES.try_lock() {
            Some(mut guard) => {
                if let Some(map) = guard.as_mut() {
                    *map.entry(sig).or_insert(0) += 1;
                    CAPTURED.fetch_add(1, Relaxed);
                }
            }
            None => {
                LOST_CONTENDED.fetch_add(1, Relaxed);
            }
        }
    }
    let _ = IN_CAPTURE.try_with(|c| c.set(false));
}

/// Decide whether this allocation is inside the capture window. Runs on every
/// allocation once capture is on, so it is loads and one modulo.
#[inline]
fn maybe_capture(n: u64, size: usize) {
    if n <= AFTER.load(Relaxed) {
        return;
    }
    if CAPTURED.load(Relaxed) >= BUDGET.load(Relaxed) {
        return;
    }
    let eligible = ELIGIBLE.fetch_add(1, Relaxed) + 1;
    let every = EVERY.load(Relaxed);
    if every > 1 && eligible % every != 0 {
        return;
    }
    record_site(size);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if in_capture() {
            INSTRUMENT_ALLOCS.fetch_add(1, Relaxed);
        } else {
            count_program_alloc(layout.size());
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // A realloc counts as an allocation: it is exactly what an unsized
        // `Vec` pays per growth step, so count each growth allocation.
        if in_capture() {
            INSTRUMENT_ALLOCS.fetch_add(1, Relaxed);
        } else {
            count_program_alloc(new_size);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn is_machinery_frame(symbol: &str) -> bool {
    symbol.contains("record_site")
        || symbol.contains("maybe_capture")
        || symbol.contains("interesting_frames")
        || symbol.contains("compact_frame")
        || symbol.contains("count_program_alloc")
        || symbol.contains("Backtrace")
        || symbol.contains("backtrace")
        || symbol.contains("Counting")
        || symbol.contains("GlobalAlloc")
}

fn is_std_family_frame(symbol: &str) -> bool {
    symbol.contains("alloc::") || symbol.contains("core::") || symbol.contains("std::")
}

/// Strip `::h` + 16 lowercase hex digits (Rust symbol hashes).
fn strip_hashes(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if is_hash_at(b, i) {
            i += 19;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

fn is_hash_at(b: &[u8], i: usize) -> bool {
    if i + 19 > b.len() {
        return false;
    }
    if b[i] != b':' || b[i + 1] != b':' || b[i + 2] != b'h' {
        return false;
    }
    if !b[i + 3..i + 19]
        .iter()
        .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    {
        return false;
    }
    if i + 19 < b.len() && matches!(b[i + 19], b'0'..=b'9' | b'a'..=b'f') {
        return false;
    }
    true
}

/// Remove `<...>` groups, including nested ones.
fn strip_angle_groups(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for c in s.chars() {
        match c {
            '<' => depth += 1,
            '>' => {
                if depth > 0 {
                    depth -= 1;
                } else {
                    out.push(c);
                }
            }
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

fn tidy_path(s: &str) -> String {
    s.split("::")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("::")
}

fn strip_generics_and_hash(s: &str) -> String {
    tidy_path(&strip_angle_groups(&strip_hashes(s)))
}

fn symbol_from_line(line: &str) -> Option<&str> {
    let line = line.trim();
    if line.is_empty() || line.starts_with("at ") {
        return None;
    }
    let symbol = if let Some(colon) = line.find(": ") {
        let idx = line[..colon].trim();
        if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) {
            &line[colon + 2..]
        } else {
            line
        }
    } else {
        line
    };
    let symbol = match symbol.split_once(" at ") {
        Some((sym, _)) => sym.trim(),
        None => symbol.trim(),
    };
    if symbol.is_empty() || !symbol.contains("::") {
        return None;
    }
    Some(symbol)
}

fn compact_frame(line: &str) -> Option<String> {
    let symbol = symbol_from_line(line)?;
    if !(symbol.contains("majit") || symbol.contains("aheui")) {
        return None;
    }
    if is_machinery_frame(symbol) || is_std_family_frame(symbol) {
        return None;
    }
    let compact = strip_generics_and_hash(symbol);
    if compact.is_empty() {
        return None;
    }
    Some(compact)
}

/// Keep the frames naming this system; drop libstd, the allocator shim and the
/// capture machinery. A raw backtrace here is tens of frames.
///
/// With `AHEUI_ALLOCSITES_LINES=1` each kept frame carries the `file:line` of
/// the `at` line that follows it, which is what separates the allocation
/// points of one large inlined function. Needs a build with line tables.
fn interesting_frames(bt: &str) -> String {
    let with_lines = std::env::var_os("AHEUI_ALLOCSITES_LINES").is_some();
    let lines: Vec<&str> = bt.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(frame) = compact_frame(line) else {
            continue;
        };
        let located = lines
            .get(i + 1)
            .map(|next| next.trim())
            .filter(|next| with_lines && next.starts_with("at "))
            .map(|next| {
                let path = next[3..].rsplitn(2, ':').nth(1).unwrap_or(&next[3..]);
                let file = path.rsplit('/').next().unwrap_or(path);
                format!("{frame}@{file}")
            });
        out.push(located.unwrap_or(frame));
        if out.len() == 8 {
            break;
        }
    }
    out.join(" <- ")
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn parse_path() -> PathBuf {
    let mut args = std::env::args_os().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: allocsites <file.aheui>");
        std::process::exit(2);
    };
    if args.next().is_some() {
        eprintln!("usage: allocsites <file.aheui>");
        std::process::exit(2);
    }
    PathBuf::from(path)
}

fn print_rows(title: &str, rows: &[(String, u64)], captured: u64, limit: usize) {
    eprintln!("\n{title}");
    if rows.is_empty() {
        eprintln!("  (none)");
        return;
    }
    for (sig, count) in rows.iter().take(limit) {
        let share = if captured == 0 {
            0.0
        } else {
            (*count as f64) * 100.0 / (captured as f64)
        };
        eprintln!("  {count:>9}  {share:>6.2}%  {sig}");
    }
}

fn report(capture: bool) {
    CAPTURE_ON.store(false, Relaxed);

    let total = TOTAL_ALLOCS.load(Relaxed);
    let bytes = TOTAL_BYTES.load(Relaxed);
    let instrument = INSTRUMENT_ALLOCS.load(Relaxed);
    let eligible = ELIGIBLE.load(Relaxed);
    let captured = CAPTURED.load(Relaxed);
    let lost = LOST_CONTENDED.load(Relaxed);
    let limit = ROWS.load(Relaxed);

    eprintln!("=== allocsites ===");
    let window = if capture {
        format!(
            "after={} budget={} every={}",
            AFTER.load(Relaxed),
            BUDGET.load(Relaxed),
            EVERY.load(Relaxed)
        )
    } else {
        "off (set AHEUI_ALLOCSITES=1)".to_string()
    };
    eprintln!("capture window:      {window}");
    eprintln!("total allocations:   {total}");
    eprintln!("total bytes:         {bytes}");
    eprintln!("instrument's own:    {instrument}   (excluded from the total above)");
    eprintln!("captured:            {captured}");
    eprintln!("eligible:            {eligible}");
    eprintln!("lost:                {lost}");
    if capture && captured >= BUDGET.load(Relaxed) {
        eprintln!(
            "WARNING: BUDGET EXHAUSTED — the rows below describe the first {captured} \
             eligible allocations only, not the run."
        );
    }

    let map = SITES.lock().take().unwrap_or_default();
    let mut rows: Vec<(String, u64)> = map.into_iter().collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    print_rows(
        &format!("top {limit} allocation sites (majit/aheui frames, innermost first):"),
        &rows,
        captured,
        limit,
    );

    let mut inner: HashMap<String, u64> = HashMap::new();
    for (sig, count) in &rows {
        let frame = sig.split(" <- ").next().unwrap_or(sig.as_str());
        *inner.entry(frame.to_string()).or_insert(0) += *count;
    }
    let mut inner_rows: Vec<(String, u64)> = inner.into_iter().collect();
    inner_rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    print_rows(
        &format!("top {limit} innermost frames:"),
        &inner_rows,
        captured,
        limit,
    );

    if !rows.is_empty() {
        eprintln!("\ndistinct sites: {}", rows.len());
    }
}

fn main() {
    // Read configuration and build the map BEFORE arming: `std::env::var` and
    // `HashMap::new` allocate, and doing this under a live counter would
    // attribute the instrument's own setup to the program.
    let path = parse_path();
    let capture = std::env::var("AHEUI_ALLOCSITES").is_ok_and(|v| v == "1");
    AFTER.store(env_u64("AHEUI_ALLOCSITES_AFTER", 0), Relaxed);
    BUDGET.store(env_u64("AHEUI_ALLOCSITES_BUDGET", 20_000), Relaxed);
    EVERY.store(env_u64("AHEUI_ALLOCSITES_EVERY", 1).max(1), Relaxed);
    ROWS.store(env_u64("AHEUI_ALLOCSITES_ROWS", 40) as usize, Relaxed);
    SITES.lock().replace(HashMap::with_capacity(1024));
    CAPTURE_ON.store(capture, Relaxed);

    aheui_jit::init_gc_subsystem();
    let contents = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read {}: {e}", path.display());
            let _ = std::io::stderr().flush();
            std::process::exit(1);
        }
    };
    let program = ahsembler::compile(&contents, ahsembler::OptimizationLevel::O2);
    let exitcode = aheui_jit::mainloop(&program, aheui_jit::jit_threshold());

    report(capture);

    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    let code = aheui_jit::value::val_to_i32_saturating(&exitcode);
    std::process::exit((code as u32 & 0xff) as i32);
}
