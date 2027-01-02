use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::{self, File};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use agent_compaction::hooks::HookDiscoveryConfig;
use agent_compaction::pre_compact::{
    MAX_TRANSCRIPT_LINE_BYTES, MAX_TRANSCRIPT_TAIL_BYTES, PreCompactJsonOutput, PreCompactOptions,
    PreCompactOutputFormat, read_transcript_messages_bounded, run_pre_compact,
};
use agent_compaction::reload::StateStore;
use agent_compaction::state_blocks::{LiveStateEntry, StateKeySource};
use serde_json::json;

/// Strict upper bound on peak live heap delta during any `pre-compact` execution (24 MiB),
/// leaving generous headroom below the 32 MiB RSS target.
const MAX_PEAK_HEAP_BYTES: usize = 24 * 1024 * 1024;

/// Strict upper bound on process peak resident set size (`VmHWM` on Linux) across `pre-compact`
/// workloads (32 MiB).
#[cfg(target_os = "linux")]
const MAX_PEAK_RSS_BYTES: usize = 32 * 1024 * 1024;

#[cfg(target_os = "linux")]
fn read_proc_vm_hwm_bytes() -> Option<usize> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

fn run_isolated_rss_probe(test_name: &str) {
    let exe = std::env::current_exe().expect("current test binary path");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            test_name,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .output()
        .expect("failed to spawn isolated RSS probe subprocess");
    let stderr = String::from_utf8_lossy(&output.stderr);
    for line in stderr.lines() {
        if line.contains("[memory]") {
            eprintln!("{line}");
        }
    }
    assert!(
        output.status.success(),
        "isolated RSS probe `{test_name}` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        stderr
    );
}

struct CountingAllocator;

static CURRENT_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_alloc(size: usize) {
    let prev = CURRENT_BYTES.fetch_add(size, Ordering::Relaxed);
    let now = prev.saturating_add(size);
    PEAK_BYTES.fetch_max(now, Ordering::Relaxed);
}

#[inline]
fn record_dealloc(size: usize) {
    CURRENT_BYTES.fetch_sub(size, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let old_size = layout.size();
        // Account for the transient peak when realloc allocates the new block before freeing old.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= old_size {
                record_alloc(new_size - old_size);
            } else {
                record_dealloc(old_size - new_size);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static MEASURE_LOCK: Mutex<()> = Mutex::new(());

/// Runs `f` while the caller already holds `MEASURE_LOCK`, resetting the peak watermark to the
/// pre-call baseline and returning `(result, peak_delta)`.
fn measure_peak_heap_bytes<R, F: FnOnce() -> R>(
    _guard: &std::sync::MutexGuard<'_, ()>,
    label: &str,
    f: F,
) -> (R, usize) {
    let baseline = CURRENT_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(baseline, Ordering::SeqCst);
    let result = f();
    let peak = PEAK_BYTES.load(Ordering::SeqCst);
    let delta = peak.saturating_sub(baseline);
    eprintln!(
        "[memory] {label}: peak_delta = {:.2} MiB ({delta} bytes)",
        delta as f64 / (1024.0 * 1024.0)
    );
    (result, delta)
}

fn lock_memory_harness() -> std::sync::MutexGuard<'static, ()> {
    MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn write_realistic_12mib_jsonl(path: &std::path::Path) {
    let mut file = File::create(path).unwrap();
    let body = "error: failed check while deploying service alpha; ".repeat(2_200); // ~110 KiB
    let mut written = 0u64;
    let mut seq = 0usize;
    while written < 12 * 1024 * 1024 {
        let line = format!(
            "{{\"type\":\"user\",\"message\":{{\"role\":\"user\",\"content\":\"TURN_{seq:04} {body}\"}}}}\n"
        );
        file.write_all(line.as_bytes()).unwrap();
        written += line.len() as u64;
        seq += 1;
    }
    file.flush().unwrap();
}

#[test]
fn memory_realistic_12mib_jsonl_without_hooks_stays_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("realistic-12mib.jsonl");
    write_realistic_12mib_jsonl(&path);

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("mem-realistic-no-hooks".to_owned()),
        threshold: 0.40,
        ..Default::default()
    };
    let discovery = HookDiscoveryConfig::default();

    let (output, peak_bytes) =
        measure_peak_heap_bytes(&guard, "12 MiB realistic JSONL (no hooks)", || {
            run_pre_compact(opts, &discovery, None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&output).unwrap();
    assert!(parsed.meta.total_turns > 0);
    assert!(!parsed.kept.is_empty());
    assert!(
        peak_bytes < MAX_PEAK_HEAP_BYTES,
        "peak heap {peak_bytes} bytes exceeded {MAX_PEAK_HEAP_BYTES} bytes"
    );
}

#[cfg(unix)]
#[test]
fn memory_realistic_12mib_jsonl_with_noop_hook_stays_under_budget() {
    use std::os::unix::fs::PermissionsExt;

    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("realistic-12mib-hook.jsonl");
    write_realistic_12mib_jsonl(&path);

    let hooks_dir = dir.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&hooks_dir).unwrap();
    let hook_path = hooks_dir.join("10-noop.sh");
    fs::write(&hook_path, "#!/bin/sh\ncat >/dev/null\necho '{}'\n").unwrap();
    let mut perms = fs::metadata(&hook_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&hook_path, perms).unwrap();

    let discovery = HookDiscoveryConfig::default().with_config_dir(dir.path().to_path_buf());
    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("mem-realistic-with-hook".to_owned()),
        threshold: 0.40,
        ..Default::default()
    };

    let (output, peak_bytes) =
        measure_peak_heap_bytes(&guard, "12 MiB realistic JSONL (1 no-op hook)", || {
            run_pre_compact(opts, &discovery, None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&output).unwrap();
    assert!(parsed.meta.total_turns > 0);
    assert!(!parsed.kept.is_empty());
    assert!(
        peak_bytes < MAX_PEAK_HEAP_BYTES,
        "peak heap {peak_bytes} bytes exceeded {MAX_PEAK_HEAP_BYTES} bytes"
    );
}

#[test]
fn memory_12mib_jsonl_dense_objects_7kb_and_518kb_lines_stay_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();

    // Case A: ~7 KiB dense `{"":0}` array lines totaling > 12 MiB.
    let path_7kb = dir.path().join("dense-7kb-lines.jsonl");
    {
        let mut file = File::create(&path_7kb).unwrap();
        let line = format!("[{}]\n", vec!["{\"\":0}"; 1_000].join(","));
        assert!(line.len() > 6 * 1024 && line.len() < 8 * 1024);
        let mut written = 0u64;
        while written < 12 * 1024 * 1024 {
            file.write_all(line.as_bytes()).unwrap();
            written += line.len() as u64;
        }
        file.flush().unwrap();
    }

    let opts_7kb = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path_7kb),
        session_id: Some("mem-dense-7kb".to_owned()),
        ..Default::default()
    };
    let discovery = HookDiscoveryConfig::default();
    let (_, peak_7kb) = measure_peak_heap_bytes(&guard, "12 MiB JSONL dense 7 KiB lines", || {
        run_pre_compact(opts_7kb, &discovery, None).unwrap()
    });
    assert!(
        peak_7kb < MAX_PEAK_HEAP_BYTES,
        "7 KiB dense lines peak heap {peak_7kb} exceeded {MAX_PEAK_HEAP_BYTES}"
    );

    // Case B: ~518 KiB dense `{"":0}` array lines totaling > 12 MiB.
    let path_518kb = dir.path().join("dense-518kb-lines.jsonl");
    {
        let mut file = File::create(&path_518kb).unwrap();
        let line = format!("[{}]\n", vec!["{\"\":0}"; 75_800].join(","));
        assert!(line.len() > 510 * 1024 && line.len() < 530 * 1024);
        let mut written = 0u64;
        while written < 12 * 1024 * 1024 {
            file.write_all(line.as_bytes()).unwrap();
            written += line.len() as u64;
        }
        file.flush().unwrap();
    }

    let opts_518kb = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path_518kb),
        session_id: Some("mem-dense-518kb".to_owned()),
        ..Default::default()
    };
    let (_, peak_518kb) =
        measure_peak_heap_bytes(&guard, "12 MiB JSONL dense 518 KiB lines", || {
            run_pre_compact(opts_518kb, &discovery, None).unwrap()
        });
    assert!(
        peak_518kb < MAX_PEAK_HEAP_BYTES,
        "518 KiB dense lines peak heap {peak_518kb} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
}

#[test]
fn memory_small_file_dense_json_array_and_messages_object_stay_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let discovery = HookDiscoveryConfig::default();

    // Case A: <= 8 MiB `[0,0,...]` JSON array (~7.5 MiB).
    let arr_path = dir.path().join("dense-zeros.json");
    {
        let mut file = File::create(&arr_path).unwrap();
        file.write_all(b"[0").unwrap();
        let chunk = ",0".repeat(32_768); // 64 KiB
        for _ in 0..118 {
            file.write_all(chunk.as_bytes()).unwrap();
        }
        file.write_all(b"]").unwrap();
        file.flush().unwrap();
        let len = fs::metadata(&arr_path).unwrap().len();
        assert!(len > 7 * 1024 * 1024 && len <= MAX_TRANSCRIPT_TAIL_BYTES);
    }

    let opts_arr = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(arr_path),
        session_id: Some("mem-dense-arr".to_owned()),
        ..Default::default()
    };
    let (_, peak_arr) =
        measure_peak_heap_bytes(&guard, "7.5 MiB [0,0,...] JSON array file", || {
            run_pre_compact(opts_arr, &discovery, None).unwrap()
        });
    assert!(
        peak_arr < MAX_PEAK_HEAP_BYTES,
        "[0,0,...] peak heap {peak_arr} exceeded {MAX_PEAK_HEAP_BYTES}"
    );

    // Case B: <= 8 MiB `{"messages":[{"":0},...]}` JSON object (~7.5 MiB).
    let obj_path = dir.path().join("dense-messages-obj.json");
    {
        let mut file = File::create(&obj_path).unwrap();
        file.write_all(b"{\"messages\":[{\"\":0}").unwrap();
        let chunk = ",{\"\":0}".repeat(9_300); // ~65 KiB
        for _ in 0..116 {
            file.write_all(chunk.as_bytes()).unwrap();
        }
        file.write_all(b"]}").unwrap();
        file.flush().unwrap();
        let len = fs::metadata(&obj_path).unwrap().len();
        assert!(len > 7 * 1024 * 1024 && len <= MAX_TRANSCRIPT_TAIL_BYTES);
    }

    let opts_obj = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(obj_path),
        session_id: Some("mem-dense-obj".to_owned()),
        ..Default::default()
    };
    let (_, peak_obj) = measure_peak_heap_bytes(
        &guard,
        "7.5 MiB {\"messages\":[{\"\":0},...]} JSON object file",
        || run_pre_compact(opts_obj, &discovery, None).unwrap(),
    );
    assert!(
        peak_obj < MAX_PEAK_HEAP_BYTES,
        "messages dense object peak heap {peak_obj} exceeded {MAX_PEAK_HEAP_BYTES}"
    );

    // Case C: <= 8 MiB `{"junk":[{"":0},...]}` non-messages object (~7.5 MiB) — exercises
    // `fallback_obj` budgeted abort without materializing an unbounded full AST.
    let junk_path = dir.path().join("dense-junk-obj.json");
    {
        let mut file = File::create(&junk_path).unwrap();
        file.write_all(b"{\"junk\":[{\"\":0}").unwrap();
        let chunk = ",{\"\":0}".repeat(9_300);
        for _ in 0..116 {
            file.write_all(chunk.as_bytes()).unwrap();
        }
        file.write_all(b"]}").unwrap();
        file.flush().unwrap();
        let len = fs::metadata(&junk_path).unwrap().len();
        assert!(len > 7 * 1024 * 1024 && len <= MAX_TRANSCRIPT_TAIL_BYTES);
    }

    let opts_junk = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(junk_path),
        session_id: Some("mem-dense-junk".to_owned()),
        ..Default::default()
    };
    let (_, peak_junk) = measure_peak_heap_bytes(
        &guard,
        "7.5 MiB {\"junk\":[{\"\":0},...]} JSON object file",
        || run_pre_compact(opts_junk, &discovery, None).unwrap(),
    );
    assert!(
        peak_junk < MAX_PEAK_HEAP_BYTES,
        "junk dense object peak heap {peak_junk} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
}

#[test]
fn memory_dense_hook_stdin_json_stays_under_budget() {
    let guard = lock_memory_harness();
    let discovery = HookDiscoveryConfig::default();

    // Case A: ~7.5 MiB `{"messages":[{"":0},...]}` on hook stdin.
    let mut dense_stdin = String::with_capacity(7_600_000);
    dense_stdin.push_str("{\"session_id\":\"stdin-dense\",\"messages\":[{\"\":0}");
    let chunk = ",{\"\":0}".repeat(9_300);
    for _ in 0..116 {
        dense_stdin.push_str(&chunk);
    }
    dense_stdin.push_str("]}");
    assert!(dense_stdin.len() > 7 * 1024 * 1024 && dense_stdin.len() <= 8 * 1024 * 1024);

    let opts_a = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        ..Default::default()
    };
    let (_, peak_a) = measure_peak_heap_bytes(
        &guard,
        "7.5 MiB {\"messages\":[{\"\":0},...]} on hook stdin",
        || run_pre_compact(opts_a, &discovery, Some(&dense_stdin)).unwrap(),
    );
    drop(dense_stdin);
    assert!(
        peak_a < MAX_PEAK_HEAP_BYTES,
        "dense hook stdin peak heap {peak_a} exceeded {MAX_PEAK_HEAP_BYTES}"
    );

    // Case B: ~7.5 MiB adversarial single huge element inside `messages` on hook stdin.
    let mut nested_stdin = String::with_capacity(7_600_000);
    nested_stdin.push_str("{\"messages\":[{\"a\":[{\"\":0}");
    for _ in 0..116 {
        nested_stdin.push_str(&chunk);
    }
    nested_stdin.push_str("]}]}");

    let opts_b = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        ..Default::default()
    };
    let (_, peak_b) = measure_peak_heap_bytes(
        &guard,
        "7.5 MiB single huge nested element on hook stdin",
        || run_pre_compact(opts_b, &discovery, Some(&nested_stdin)).unwrap(),
    );
    drop(nested_stdin);
    assert!(
        peak_b < MAX_PEAK_HEAP_BYTES,
        "nested dense hook stdin peak heap {peak_b} exceeded {MAX_PEAK_HEAP_BYTES}"
    );

    // Case C: ~7.5 MiB adversarial unknown top-level key on hook stdin.
    let mut junk_stdin = String::with_capacity(7_600_000);
    junk_stdin.push_str("{\"session_id\":\"stdin-junk\",\"junk\":[{\"\":0}");
    for _ in 0..116 {
        junk_stdin.push_str(&chunk);
    }
    junk_stdin.push_str("]}");

    let opts_c = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        ..Default::default()
    };
    let (_, peak_c) = measure_peak_heap_bytes(
        &guard,
        "7.5 MiB {\"junk\":[{\"\":0},...]} on hook stdin",
        || run_pre_compact(opts_c, &discovery, Some(&junk_stdin)).unwrap(),
    );
    drop(junk_stdin);
    assert!(
        peak_c < MAX_PEAK_HEAP_BYTES,
        "unknown-key dense hook stdin peak heap {peak_c} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
}

#[test]
fn regression_skipped_line_invalidates_prior_stale_live_state() {
    let _guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let store = StateStore::new(&state_dir);

    // Seed existing live state to confirm a skipped newer record never rolls it back to an older
    // revision from earlier in the transcript.
    store
        .upsert_live_state(
            "stale-state-session",
            &[LiveStateEntry {
                state_key: "board".to_owned(),
                source: StateKeySource::ExplicitMetadata,
                role: "assistant".to_owned(),
                content: "EXISTING_REVISION".to_owned(),
                updated_at: "2027-01-01T00:00:00Z".to_owned(),
            }],
        )
        .unwrap();

    // Case 1: Older revision followed by a skipped oversized line (which could contain REVISION_NEW).
    let transcript_stale = dir.path().join("stale-before-skip.jsonl");
    {
        let mut file = File::create(&transcript_stale).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::to_string(&json!({
                "role": "assistant",
                "metadata": { "state_key": "board" },
                "content": "REVISION_OLD"
            }))
            .unwrap()
        )
        .unwrap();
        // Oversized line (> MAX_TRANSCRIPT_LINE_BYTES) carrying the newer revision that gets skipped.
        let oversized_newer = format!(
            "{{\"role\":\"assistant\",\"metadata\":{{\"state_key\":\"board\"}},\"content\":\"REVISION_NEW {}\"}}\n",
            "B".repeat(MAX_TRANSCRIPT_LINE_BYTES + 64 * 1024)
        );
        file.write_all(oversized_newer.as_bytes()).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::to_string(&json!({
                "role": "user",
                "content": "Continue deployment verification"
            }))
            .unwrap()
        )
        .unwrap();
        file.flush().unwrap();
    }

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_stale),
        session_id: Some("stale-state-session".to_owned()),
        state_dir: Some(state_dir.clone()),
        ..Default::default()
    };
    run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap();

    let session = store.load_session("stale-state-session").unwrap();
    assert_eq!(
        session.live_state["board"].content, "EXISTING_REVISION",
        "stale REVISION_OLD before a skipped record must NOT overwrite current live state"
    );

    // Case 2: Fresh revision appearing AFTER the skipped line MUST be persisted.
    let transcript_fresh = dir.path().join("fresh-after-skip.jsonl");
    {
        let mut file = File::create(&transcript_fresh).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::to_string(&json!({
                "role": "assistant",
                "metadata": { "state_key": "board" },
                "content": "REVISION_OLD"
            }))
            .unwrap()
        )
        .unwrap();
        // Over-budget dense line skipped mid-parse.
        let dense_skip = format!("[{}]\n", vec!["{\"\":0}"; 10_000].join(","));
        file.write_all(dense_skip.as_bytes()).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::to_string(&json!({
                "role": "assistant",
                "metadata": { "state_key": "board" },
                "content": "REVISION_AFTER_SKIP"
            }))
            .unwrap()
        )
        .unwrap();
        file.flush().unwrap();
    }

    let opts_fresh = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_fresh),
        session_id: Some("stale-state-session".to_owned()),
        state_dir: Some(state_dir),
        ..Default::default()
    };
    run_pre_compact(opts_fresh, &HookDiscoveryConfig::default(), None).unwrap();

    let session_after = store.load_session("stale-state-session").unwrap();
    assert_eq!(
        session_after.live_state["board"].content, "REVISION_AFTER_SKIP",
        "live-state revision after the last skipped line must be persisted"
    );
}

#[test]
fn regression_small_transcript_preserves_600kb_user_message() {
    let _guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large-paste-2-lines.jsonl");
    {
        let mut file = File::create(&path).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::to_string(&json!({
                "role": "assistant",
                "content": "Please paste the full diagnostics log or screenshot."
            }))
            .unwrap()
        )
        .unwrap();
        let big_paste = format!(
            "Please fix this production error: failed panic in worker\n{}",
            "A".repeat(600 * 1024)
        );
        writeln!(
            file,
            "{}",
            serde_json::to_string(&json!({
                "role": "user",
                "content": big_paste
            }))
            .unwrap()
        )
        .unwrap();
        file.flush().unwrap();
    }

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("large-paste-test".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap();
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(
        parsed.meta.total_turns, 2,
        "2-line ~600 KiB transcript must not silently drop the large user message"
    );
    assert!(
        parsed
            .kept
            .iter()
            .any(|t| t.preview.contains("Please fix this production error")),
        "large user message must be retained and scored"
    );
}

#[test]
fn regression_exact_line_start_seek_boundary_preserves_boundary_record() {
    let _guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("exact-line-start.jsonl");

    // Build a > 8 MiB file where `file_len - MAX_TRANSCRIPT_TAIL_BYTES` lands on the exact first
    // byte of `boundary_line` (immediately preceded by `b'\n'`).
    let boundary_line =
        "{\"role\":\"user\",\"content\":\"EXACT_BOUNDARY_LINE_KEEP error: failed check\"}\n";
    // Fill the remainder of the 8 MiB tail window with one oversized skipped line (~6 MiB, which
    // occupies 0 bytes in the AST ring) plus a small trailing record so `boundary_line` stays in
    // the ring and is never evicted by the AST budget.
    let trailing_line = "{\"role\":\"assistant\",\"content\":\"TRAILING_AFTER_BOUNDARY\"}\n";
    let skipped_prefix = "{\"role\":\"tool\",\"content\":\"";
    let skipped_suffix = "\"}\n";
    let tail_target = MAX_TRANSCRIPT_TAIL_BYTES as usize;
    let skipped_fill_len = tail_target
        - boundary_line.len()
        - trailing_line.len()
        - skipped_prefix.len()
        - skipped_suffix.len();
    assert!(
        skipped_fill_len > MAX_TRANSCRIPT_LINE_BYTES,
        "skipped filler must exceed MAX_TRANSCRIPT_LINE_BYTES so it does not evict boundary_line"
    );

    let prefix_line = format!(
        "{{\"role\":\"user\",\"content\":\"OLD_PREFIX {}\"}}\n",
        "p".repeat(1024)
    );
    let mut file = File::create(&path).unwrap();
    file.write_all(prefix_line.as_bytes()).unwrap();
    file.write_all(boundary_line.as_bytes()).unwrap();
    file.write_all(skipped_prefix.as_bytes()).unwrap();
    let chunk = vec![b'X'; 64 * 1024];
    let mut remaining = skipped_fill_len;
    while remaining > 0 {
        let n = remaining.min(chunk.len());
        file.write_all(&chunk[..n]).unwrap();
        remaining -= n;
    }
    file.write_all(skipped_suffix.as_bytes()).unwrap();
    file.write_all(trailing_line.as_bytes()).unwrap();
    file.flush().unwrap();

    let file_len = fs::metadata(&path).unwrap().len();
    assert_eq!(
        file_len - MAX_TRANSCRIPT_TAIL_BYTES,
        prefix_line.len() as u64,
        "tail seek must land on the exact first byte of boundary_line"
    );

    let messages = read_transcript_messages_bounded(&path).unwrap();
    assert!(
        messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("EXACT_BOUNDARY_LINE_KEEP"))
        }),
        "seek landing on an exact line start must preserve that complete record"
    );
    assert!(
        messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("TRAILING_AFTER_BOUNDARY"))
        }),
        "trailing record must also be preserved"
    );
}

fn write_single_large_plain_jsonl(path: &std::path::Path, head_marker: &str, body_bytes: usize) {
    let mut file = File::create(path).unwrap();
    write!(file, "{{\"role\":\"user\",\"content\":\"{head_marker}\\n").unwrap();
    let chunk = vec![b'a'; 64 * 1024];
    let mut remaining = body_bytes;
    while remaining > 0 {
        let n = remaining.min(chunk.len());
        file.write_all(&chunk[..n]).unwrap();
        remaining -= n;
    }
    file.write_all(b"\"}\n").unwrap();
    file.flush().unwrap();
}

fn write_single_large_escaped_jsonl(
    path: &std::path::Path,
    head_marker: &str,
    target_raw_bytes: usize,
) {
    let mut file = File::create(path).unwrap();
    let prefix = format!("{{\"role\":\"user\",\"content\":\"{head_marker}\\n");
    file.write_all(prefix.as_bytes()).unwrap();
    // Each JSON-escaped unit contains `\\`, `\"`, and `\n` escape sequences.
    let unit = b"line\\\\path \\\"quote\\\" next\\n";
    let mut chunk = Vec::with_capacity(64 * 1024);
    while chunk.len() + unit.len() <= 64 * 1024 {
        chunk.extend_from_slice(unit);
    }
    let suffix = b"\"}\n";
    let mut written = prefix.len();
    while written + chunk.len() + suffix.len() <= target_raw_bytes {
        file.write_all(&chunk).unwrap();
        written += chunk.len();
    }
    file.write_all(suffix).unwrap();
    file.flush().unwrap();
}

#[test]
fn memory_b1_single_3_9mib_plain_and_escaped_messages_without_hooks_stay_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let discovery = HookDiscoveryConfig::default();

    // Case A: 3.9 MiB plain-text user message in JSONL (under 4 MiB line cap).
    let plain_path = dir.path().join("single-3_9mib-plain.jsonl");
    write_single_large_plain_jsonl(
        &plain_path,
        "PLAIN_3_9MIB_HEAD error: failed check in worker",
        3_900 * 1024,
    );
    let plain_len = fs::metadata(&plain_path).unwrap().len() as usize;
    assert!(plain_len > 3_800 * 1024 && plain_len < MAX_TRANSCRIPT_LINE_BYTES);

    let opts_plain = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(plain_path),
        session_id: Some("b1-plain-no-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (plain_out, plain_peak) =
        measure_peak_heap_bytes(&guard, "3.9 MiB plain-text message (no hooks)", || {
            run_pre_compact(opts_plain, &discovery, None).unwrap()
        });
    let plain_parsed: PreCompactJsonOutput = serde_json::from_str(&plain_out).unwrap();
    assert_eq!(plain_parsed.meta.total_turns, 1);
    assert!(!plain_parsed.kept.is_empty());
    assert!(plain_parsed.kept[0].preview.contains("PLAIN_3_9MIB_HEAD"));
    assert!(
        plain_peak < MAX_PEAK_HEAP_BYTES,
        "3.9 MiB plain-text (no hooks) peak heap {plain_peak} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_b1_3_9mib_plain_no_hook");

    // Case B: 3.9 MiB escaped-text user message in JSONL (many `\n`, `\"`, `\\` escapes so raw
    // JSON line is ~3.9 MiB, under the 4 MiB line cap).
    let escaped_path = dir.path().join("single-3_9mib-escaped.jsonl");
    write_single_large_escaped_jsonl(
        &escaped_path,
        "ESCAPED_3_9MIB_HEAD error: failed escape parse",
        3_900 * 1024,
    );
    let escaped_len = fs::metadata(&escaped_path).unwrap().len() as usize;
    assert!(
        escaped_len > 3_700 * 1024 && escaped_len < MAX_TRANSCRIPT_LINE_BYTES,
        "escaped JSON line length {escaped_len} must be ~3.9 MiB and < 4 MiB"
    );

    let opts_escaped = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(escaped_path),
        session_id: Some("b1-escaped-no-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (escaped_out, escaped_peak) =
        measure_peak_heap_bytes(&guard, "3.9 MiB escaped-text message (no hooks)", || {
            run_pre_compact(opts_escaped, &discovery, None).unwrap()
        });
    let escaped_parsed: PreCompactJsonOutput = serde_json::from_str(&escaped_out).unwrap();
    assert_eq!(escaped_parsed.meta.total_turns, 1);
    assert!(!escaped_parsed.kept.is_empty());
    assert!(
        escaped_parsed.kept[0]
            .preview
            .contains("ESCAPED_3_9MIB_HEAD")
    );
    assert!(
        escaped_peak < MAX_PEAK_HEAP_BYTES,
        "3.9 MiB escaped-text (no hooks) peak heap {escaped_peak} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_b1_3_9mib_escaped_no_hook");
}

#[cfg(unix)]
#[test]
fn memory_b1_single_3_9mib_plain_and_escaped_messages_with_hook_stay_under_budget() {
    use std::os::unix::fs::PermissionsExt;

    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();

    let hooks_dir = dir.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&hooks_dir).unwrap();
    let hook_path = hooks_dir.join("10-noop.sh");
    fs::write(&hook_path, "#!/bin/sh\ncat >/dev/null\necho '{}'\n").unwrap();
    let mut perms = fs::metadata(&hook_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&hook_path, perms).unwrap();
    let discovery = HookDiscoveryConfig::default().with_config_dir(dir.path().to_path_buf());

    // Case A: 3.9 MiB plain-text message with hook.
    let plain_path = dir.path().join("single-3_9mib-plain-hook.jsonl");
    write_single_large_plain_jsonl(
        &plain_path,
        "PLAIN_HOOK_3_9MIB error: failed check",
        3_900 * 1024,
    );
    let plain_len = fs::metadata(&plain_path).unwrap().len() as usize;
    assert!(plain_len > 3_800 * 1024 && plain_len < MAX_TRANSCRIPT_LINE_BYTES);

    let opts_plain = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(plain_path),
        session_id: Some("b1-plain-with-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (plain_out, plain_peak) =
        measure_peak_heap_bytes(&guard, "3.9 MiB plain-text message (1 no-op hook)", || {
            run_pre_compact(opts_plain, &discovery, None).unwrap()
        });
    let plain_parsed: PreCompactJsonOutput = serde_json::from_str(&plain_out).unwrap();
    assert_eq!(plain_parsed.meta.total_turns, 1);
    assert!(plain_parsed.kept[0].preview.contains("PLAIN_HOOK_3_9MIB"));
    assert!(
        plain_peak < MAX_PEAK_HEAP_BYTES,
        "3.9 MiB plain-text (with hook) peak heap {plain_peak} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_b1_3_9mib_plain_with_hook");

    // Case B: 3.9 MiB escaped-text message with hook.
    let escaped_path = dir.path().join("single-3_9mib-escaped-hook.jsonl");
    write_single_large_escaped_jsonl(
        &escaped_path,
        "ESCAPED_HOOK_3_9MIB error: failed check",
        3_900 * 1024,
    );
    let escaped_len = fs::metadata(&escaped_path).unwrap().len() as usize;
    assert!(escaped_len > 3_700 * 1024 && escaped_len < MAX_TRANSCRIPT_LINE_BYTES);

    let opts_escaped = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(escaped_path),
        session_id: Some("b1-escaped-with-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (escaped_out, escaped_peak) = measure_peak_heap_bytes(
        &guard,
        "3.9 MiB escaped-text message (1 no-op hook)",
        || run_pre_compact(opts_escaped, &discovery, None).unwrap(),
    );
    let escaped_parsed: PreCompactJsonOutput = serde_json::from_str(&escaped_out).unwrap();
    assert_eq!(escaped_parsed.meta.total_turns, 1);
    assert!(
        escaped_parsed.kept[0]
            .preview
            .contains("ESCAPED_HOOK_3_9MIB")
    );
    assert!(
        escaped_peak < MAX_PEAK_HEAP_BYTES,
        "3.9 MiB escaped-text (with hook) peak heap {escaped_peak} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_b1_3_9mib_escaped_with_hook");
}

fn assert_isolated_rss_under_budget(label: &str) {
    #[cfg(target_os = "linux")]
    if let Some(vm_hwm) = read_proc_vm_hwm_bytes() {
        eprintln!(
            "[memory] {label}: isolated VmHWM = {:.2} MiB ({vm_hwm} bytes)",
            vm_hwm as f64 / (1024.0 * 1024.0)
        );
        assert!(
            vm_hwm < MAX_PEAK_RSS_BYTES,
            "{label}: isolated VmHWM {vm_hwm} bytes exceeded {MAX_PEAK_RSS_BYTES} bytes"
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = label;
}

#[test]
#[ignore = "spawned in an isolated child process by memory_b1_* to measure exact per-workload VmHWM"]
fn rss_probe_b1_3_9mib_plain_no_hook() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("probe-plain.jsonl");
    write_single_large_plain_jsonl(
        &path,
        "PLAIN_3_9MIB_HEAD error: failed check in worker",
        3_900 * 1024,
    );
    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-probe-plain-no-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) = measure_peak_heap_bytes(&guard, "isolated 3.9 MiB plain (no hooks)", || {
        run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap()
    });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("3.9 MiB plain-text message (no hooks)");
}

#[test]
#[ignore = "spawned in an isolated child process by memory_b1_* to measure exact per-workload VmHWM"]
fn rss_probe_b1_3_9mib_escaped_no_hook() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("probe-escaped.jsonl");
    write_single_large_escaped_jsonl(
        &path,
        "ESCAPED_3_9MIB_HEAD error: failed escape parse",
        3_900 * 1024,
    );
    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-probe-escaped-no-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated 3.9 MiB escaped (no hooks)", || {
            run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("3.9 MiB escaped-text message (no hooks)");
}

#[cfg(unix)]
#[test]
#[ignore = "spawned in an isolated child process by memory_b1_* to measure exact per-workload VmHWM"]
fn rss_probe_b1_3_9mib_plain_with_hook() {
    use std::os::unix::fs::PermissionsExt;

    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let hooks_dir = dir.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&hooks_dir).unwrap();
    let hook_path = hooks_dir.join("10-noop.sh");
    fs::write(&hook_path, "#!/bin/sh\ncat >/dev/null\necho '{}'\n").unwrap();
    let mut perms = fs::metadata(&hook_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&hook_path, perms).unwrap();
    let discovery = HookDiscoveryConfig::default().with_config_dir(dir.path().to_path_buf());

    let path = dir.path().join("probe-plain-hook.jsonl");
    write_single_large_plain_jsonl(&path, "PLAIN_HOOK_3_9MIB error: failed check", 3_900 * 1024);
    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-probe-plain-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated 3.9 MiB plain (1 no-op hook)", || {
            run_pre_compact(opts, &discovery, None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("3.9 MiB plain-text message (1 no-op hook)");
}

#[cfg(unix)]
#[test]
#[ignore = "spawned in an isolated child process by memory_b1_* to measure exact per-workload VmHWM"]
fn rss_probe_b1_3_9mib_escaped_with_hook() {
    use std::os::unix::fs::PermissionsExt;

    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let hooks_dir = dir.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&hooks_dir).unwrap();
    let hook_path = hooks_dir.join("10-noop.sh");
    fs::write(&hook_path, "#!/bin/sh\ncat >/dev/null\necho '{}'\n").unwrap();
    let mut perms = fs::metadata(&hook_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&hook_path, perms).unwrap();
    let discovery = HookDiscoveryConfig::default().with_config_dir(dir.path().to_path_buf());

    let path = dir.path().join("probe-escaped-hook.jsonl");
    write_single_large_escaped_jsonl(
        &path,
        "ESCAPED_HOOK_3_9MIB error: failed check",
        3_900 * 1024,
    );
    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-probe-escaped-hook".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated 3.9 MiB escaped (1 no-op hook)", || {
            run_pre_compact(opts, &discovery, None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("3.9 MiB escaped-text message (1 no-op hook)");
}

#[cfg(unix)]
#[test]
fn regression_b2_over_budget_element_skips_only_that_element_across_files_and_hook_stdin() {
    use agent_compaction::hooks::SkillRef;
    use std::os::unix::fs::PermissionsExt;

    let _guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let store = StateStore::new(&state_dir);

    let mut normal_msgs: Vec<serde_json::Value> = Vec::new();
    for i in 0..10 {
        normal_msgs.push(json!({
            "role": "user",
            "content": format!("NORMAL_TURN_{i:02} error: failed check {i}")
        }));
    }
    let normal_msgs_json = serde_json::to_string(&normal_msgs).unwrap();
    // Strip leading '[' and trailing ']' so we can stream-embed into arrays cleanly.
    let normal_elems_csv = &normal_msgs_json[1..normal_msgs_json.len() - 1];

    let write_big_msg_json = |out: &mut File| {
        out.write_all(b"{\"role\":\"user\",\"content\":\"").unwrap();
        let chunk = vec![b'B'; 64 * 1024];
        let mut remaining = 4_300 * 1024;
        while remaining > 0 {
            let n = remaining.min(chunk.len());
            out.write_all(&chunk[..n]).unwrap();
            remaining -= n;
        }
        out.write_all(b"\"}").unwrap();
    };

    // Case 1a: JSON array file `[stale_state, big_4_3mib, 10 normal messages]` ->
    // keeps the 10 normal turns (and stale state before big_4_3mib is invalidated by record_skipped).
    {
        store
            .upsert_live_state(
                "b2-array-file",
                &[LiveStateEntry {
                    state_key: "board".to_owned(),
                    source: StateKeySource::ExplicitMetadata,
                    role: "assistant".to_owned(),
                    content: "EXISTING_ARRAY_STATE".to_owned(),
                    updated_at: "2027-01-01T00:00:00Z".to_owned(),
                }],
            )
            .unwrap();

        let arr_path = dir.path().join("b2-array.json");
        let mut f = File::create(&arr_path).unwrap();
        f.write_all(
            br#"[{"role":"assistant","metadata":{"state_key":"board"},"content":"STALE_BEFORE_OVER_BUDGET_ELEM"},"#,
        )
        .unwrap();
        write_big_msg_json(&mut f);
        f.write_all(b",").unwrap();
        f.write_all(normal_elems_csv.as_bytes()).unwrap();
        f.write_all(b"]").unwrap();
        f.flush().unwrap();

        let opts_arr = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(arr_path),
            session_id: Some("b2-array-file".to_owned()),
            state_dir: Some(state_dir.clone()),
            threshold: 0.30,
            ..Default::default()
        };
        let arr_out = run_pre_compact(opts_arr, &HookDiscoveryConfig::default(), None).unwrap();
        let arr_parsed: PreCompactJsonOutput = serde_json::from_str(&arr_out).unwrap();
        assert_eq!(
            arr_parsed.meta.total_turns, 11,
            "array file must keep stale_state + 10 normal turns while skipping the 4.3 MiB element"
        );
        assert!(
            arr_parsed
                .kept
                .iter()
                .any(|t| t.preview.contains("NORMAL_TURN_09"))
        );
        let arr_session = store.load_session("b2-array-file").unwrap();
        assert_eq!(
            arr_session.live_state["board"].content, "EXISTING_ARRAY_STATE",
            "skipping an over-budget array element must record_skipped() and block stale prior live state"
        );
    }

    // Case 1b: JSON object file `{"messages": [big_4_3mib, 10 normal messages]}` -> keeps 10 turns.
    {
        let obj_path = dir.path().join("b2-messages-obj.json");
        let mut f = File::create(&obj_path).unwrap();
        f.write_all(br#"{"messages":["#).unwrap();
        write_big_msg_json(&mut f);
        f.write_all(b",").unwrap();
        f.write_all(normal_elems_csv.as_bytes()).unwrap();
        f.write_all(b"]}").unwrap();
        f.flush().unwrap();

        let opts_obj = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(obj_path),
            session_id: Some("b2-obj-file".to_owned()),
            threshold: 0.30,
            ..Default::default()
        };
        let obj_out = run_pre_compact(opts_obj, &HookDiscoveryConfig::default(), None).unwrap();
        let obj_parsed: PreCompactJsonOutput = serde_json::from_str(&obj_out).unwrap();
        assert_eq!(
            obj_parsed.meta.total_turns, 10,
            "messages object file must keep all 10 normal turns after skipping 4.3 MiB element"
        );
    }

    // Case 2: Hook stdin with `messages` containing 4.3 MiB element + 10 normal messages,
    // followed by `session_id: "s1"` -> keeps 10 turns, `sid=s1`, pinned skills, and runs hooks.d!
    store
        .pin_skill(
            "s1",
            SkillRef {
                name: "release-checklist".to_owned(),
                path: "/skills/release-checklist/SKILL.md".to_owned(),
            },
        )
        .unwrap();

    let hooks_dir = dir.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&hooks_dir).unwrap();
    let hook_path = hooks_dir.join("10-b2.sh");
    fs::write(
        &hook_path,
        "#!/bin/sh\ncat >/dev/null\necho '{\"extra_instructions\":[\"hook-ran-for-s1\"]}'\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&hook_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&hook_path, perms).unwrap();
    let discovery = HookDiscoveryConfig::default().with_config_dir(dir.path().to_path_buf());

    {
        // Construct JSON manually so `messages` appears BEFORE `session_id`.
        let mut stdin_case2 = String::with_capacity(4_300 * 1024 + normal_elems_csv.len() + 128);
        stdin_case2.push_str("{\"messages\":[{\"role\":\"user\",\"content\":\"");
        for _ in 0..4_300 {
            stdin_case2.push_str(&"B".repeat(1024));
        }
        stdin_case2.push_str("\"},");
        stdin_case2.push_str(normal_elems_csv);
        stdin_case2.push_str("],\"session_id\":\"s1\"}");

        let opts_case2 = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            state_dir: Some(state_dir.clone()),
            threshold: 0.30,
            ..Default::default()
        };
        let case2_out = run_pre_compact(opts_case2, &discovery, Some(&stdin_case2)).unwrap();
        drop(stdin_case2);
        let case2_parsed: PreCompactJsonOutput = serde_json::from_str(&case2_out).unwrap();
        assert_eq!(case2_parsed.meta.session_id, "s1");
        assert_eq!(case2_parsed.meta.total_turns, 10);
        assert!(
            case2_parsed
                .pinned_skills
                .iter()
                .any(|s| s.name == "release-checklist"),
            "pinned skills for s1 must load even after an over-budget inline message"
        );
        assert!(
            case2_parsed
                .extra_instructions
                .iter()
                .any(|s| s == "hook-ran-for-s1"),
            "hooks.d/pre-compact must still run for s1"
        );
    }

    // Case 3: Hook stdin `{"messages":[big],"session_id":"s1","transcript_path":"..."}`
    // (with `messages` BEFORE `transcript_path`) -> opens `transcript_path` and keeps its turns + `sid=s1`.
    {
        let external_transcript = dir.path().join("external-from-b2.jsonl");
        fs::write(
            &external_transcript,
            "{\"role\":\"user\",\"content\":\"FROM_TRANSCRIPT_PATH_1 error: failed check\"}\n{\"role\":\"assistant\",\"content\":\"FROM_TRANSCRIPT_PATH_2 fixed check\"}\n",
        )
        .unwrap();

        let tp_json = serde_json::to_string(&external_transcript.display().to_string()).unwrap();
        let mut stdin_case3 = String::with_capacity(4_300 * 1024 + tp_json.len() + 128);
        stdin_case3.push_str("{\"messages\":[{\"role\":\"user\",\"content\":\"");
        for _ in 0..4_300 {
            stdin_case3.push_str(&"B".repeat(1024));
        }
        stdin_case3.push_str("\"}],\"session_id\":\"s1\",\"transcript_path\":");
        stdin_case3.push_str(&tp_json);
        stdin_case3.push('}');

        let opts_case3 = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            state_dir: Some(state_dir),
            threshold: 0.30,
            ..Default::default()
        };
        let case3_out = run_pre_compact(opts_case3, &discovery, Some(&stdin_case3)).unwrap();
        drop(stdin_case3);
        let case3_parsed: PreCompactJsonOutput = serde_json::from_str(&case3_out).unwrap();
        assert_eq!(case3_parsed.meta.session_id, "s1");
        assert_eq!(case3_parsed.meta.total_turns, 2);
        assert!(
            case3_parsed
                .kept
                .iter()
                .any(|t| t.preview.contains("FROM_TRANSCRIPT_PATH_1")),
            "transcript_path after over-budget inline messages must still be opened and scored"
        );
    }
}

#[cfg(unix)]
#[test]
fn regression_b3_hook_writing_over_1mib_stderr_preserves_stdout_and_bounds_memory() {
    use std::os::unix::fs::PermissionsExt;

    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();

    let transcript_path = dir.path().join("b3-transcript.jsonl");
    fs::write(
        &transcript_path,
        "{\"role\":\"user\",\"content\":\"error: failed build on target alpha\"}\n",
    )
    .unwrap();

    let hooks_dir = dir.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&hooks_dir).unwrap();
    let hook_path = hooks_dir.join("10-noisy-stderr.sh");
    // Write ~1.2 MiB (> 1.05 MiB, exceeding the 1 MiB stderr retention cap) to stderr, then emit
    // valid JSON with `extra_instructions` on stdout and exit 0. Without draining stderr to
    // io::sink(), closing the read end triggers SIGPIPE/EPIPE and fails the hook.
    fs::write(
        &hook_path,
        "#!/bin/sh\nset -e\ncat >/dev/null\ndd if=/dev/zero bs=65536 count=20 2>/dev/null | tr '\\0' 'E' >&2\nprintf '{\"extra_instructions\":[\"preserved-after-1_2mib-stderr\"]}\\n'\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&hook_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&hook_path, perms).unwrap();

    let discovery = HookDiscoveryConfig::default().with_config_dir(dir.path().to_path_buf());
    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_path),
        session_id: Some("b3-noisy-stderr".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };

    let (output, peak_bytes) = measure_peak_heap_bytes(
        &guard,
        "B3 hook writing 1.2 MiB stderr + JSON stdout",
        || run_pre_compact(opts, &discovery, None).unwrap(),
    );
    let parsed: PreCompactJsonOutput = serde_json::from_str(&output).unwrap();
    assert!(
        parsed
            .extra_instructions
            .iter()
            .any(|s| s == "preserved-after-1_2mib-stderr"),
        "hook writing >1.05 MiB stderr must not die with SIGPIPE and must preserve extra_instructions; got {:?}",
        parsed.extra_instructions
    );
    assert!(
        peak_bytes < MAX_PEAK_HEAP_BYTES,
        "noisy stderr hook peak heap {peak_bytes} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
}

/// Builds a ~3.2 MiB JSON object string (`{"a":[{"":0},...],"schema":"openui","id":"<id>"}`)
/// where a massive sibling dense array precedes the real top-level widget metadata fields,
/// proving streaming extraction runs in `O(1)` memory without falling back to `"default"`.
fn build_dense_widget_json_body(widget_id: Option<&str>, target_bytes: usize) -> String {
    let prefix = "{\"a\":[{\"\":0}";
    let suffix = match widget_id {
        Some(id) => format!("],\"schema\":\"openui\",\"id\":\"{id}\"}}"),
        None => "]}".to_owned(),
    };
    let unit = ",{\"\":0}"; // 7 bytes
    let mut chunk = String::with_capacity(64 * 1024);
    while chunk.len() + unit.len() <= 64 * 1024 {
        chunk.push_str(unit);
    }

    let mut body = String::with_capacity(target_bytes + 1024);
    body.push_str(prefix);
    while body.len() + chunk.len() + suffix.len() <= target_bytes {
        body.push_str(&chunk);
    }
    while body.len() + unit.len() + suffix.len() <= target_bytes {
        body.push_str(unit);
    }
    body.push_str(&suffix);
    body
}

fn write_single_message_jsonl(path: &std::path::Path, role: &str, content: &str) {
    let line = serde_json::to_string(&json!({
        "role": role,
        "content": content,
    }))
    .unwrap();
    assert!(
        line.len() < MAX_TRANSCRIPT_LINE_BYTES,
        "JSONL line ({}) must stay under MAX_TRANSCRIPT_LINE_BYTES ({MAX_TRANSCRIPT_LINE_BYTES}) so it is actually parsed and passed to extract_live_state_entries",
        line.len()
    );
    fs::write(path, format!("{line}\n")).unwrap();
}

#[test]
fn memory_r3_b1_3_2mib_raw_json_object_in_message_text_stays_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let store = StateStore::new(&state_dir);

    // 3.11 MiB raw JSON object with a dense `{"":0}` sibling array preceding the top-level widget
    // metadata fields (~3.99 MiB JSON-escaped line, strictly under the 4 MiB JSONL line cap).
    let raw_body = build_dense_widget_json_body(Some("raw-board-3m"), 3_180 * 1024);
    assert!(raw_body.len() >= 3_175 * 1024);
    let path = dir.path().join("r3-b1-raw-json.jsonl");
    write_single_message_jsonl(&path, "assistant", &raw_body);
    drop(raw_body);

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("r3-b1-raw-json".to_owned()),
        state_dir: Some(state_dir),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) = measure_peak_heap_bytes(
        &guard,
        "R3-B1 3.1 MiB raw JSON object in message text",
        || run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap(),
    );
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    let session = store.load_session("r3-b1-raw-json").unwrap();
    assert!(
        session
            .live_state
            .contains_key("widget:openui:raw-board-3m"),
        "streaming extractor must extract real top-level widget key after 3+ MiB sibling array; got keys: {:?}",
        session.live_state.keys().collect::<Vec<_>>()
    );
    assert!(
        peak < MAX_PEAK_HEAP_BYTES,
        "R3-B1 raw JSON peak heap {peak} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_r3_b1_raw_json_object");
}

#[test]
fn memory_r3_b1_3_2mib_json_fence_in_message_text_stays_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let store = StateStore::new(&state_dir);

    let inner = build_dense_widget_json_body(Some("json-fence-3m"), 3_180 * 1024);
    let fenced = format!("```json\n{inner}\n```");
    drop(inner);
    let path = dir.path().join("r3-b1-json-fence.jsonl");
    write_single_message_jsonl(&path, "assistant", &fenced);
    drop(fenced);

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("r3-b1-json-fence".to_owned()),
        state_dir: Some(state_dir),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) = measure_peak_heap_bytes(
        &guard,
        "R3-B1 3.1 MiB ```json fence in message text",
        || run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap(),
    );
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    let session = store.load_session("r3-b1-json-fence").unwrap();
    assert!(
        session
            .live_state
            .contains_key("widget:openui:json-fence-3m"),
        "streaming extractor must extract real top-level widget key from ```json fence; got keys: {:?}",
        session.live_state.keys().collect::<Vec<_>>()
    );
    assert!(
        peak < MAX_PEAK_HEAP_BYTES,
        "R3-B1 json fence peak heap {peak} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_r3_b1_json_fence");
}

#[test]
fn memory_r3_b1_3_2mib_openui_fence_in_message_text_stays_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let store = StateStore::new(&state_dir);

    let inner = build_dense_widget_json_body(Some("openui-fence-3m"), 3_180 * 1024);
    let fenced = format!("```openui\n{inner}\n```");
    drop(inner);
    let path = dir.path().join("r3-b1-openui-fence.jsonl");
    write_single_message_jsonl(&path, "assistant", &fenced);
    drop(fenced);

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("r3-b1-openui-fence".to_owned()),
        state_dir: Some(state_dir),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) = measure_peak_heap_bytes(
        &guard,
        "R3-B1 3.1 MiB ```openui fence in message text",
        || run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap(),
    );
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    let session = store.load_session("r3-b1-openui-fence").unwrap();
    assert!(
        session
            .live_state
            .contains_key("widget:openui:openui-fence-3m"),
        "streaming extractor must extract real top-level widget key from ```openui fence (not fallback default); got keys: {:?}",
        session.live_state.keys().collect::<Vec<_>>()
    );
    assert!(
        peak < MAX_PEAK_HEAP_BYTES,
        "R3-B1 openui fence peak heap {peak} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_r3_b1_openui_fence");
}

#[test]
#[ignore = "spawned in an isolated child process by memory_r3_b1_* to measure exact per-workload VmHWM"]
fn rss_probe_r3_b1_raw_json_object() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let raw_body = build_dense_widget_json_body(Some("raw-board-3m"), 3_180 * 1024);
    let path = dir.path().join("probe-r3-b1-raw.jsonl");
    write_single_message_jsonl(&path, "assistant", &raw_body);
    drop(raw_body);

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-r3-b1-raw".to_owned()),
        state_dir: Some(state_dir),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated R3-B1 3.1 MiB raw JSON object", || {
            run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("R3-B1 3.1 MiB raw JSON object");
}

#[test]
#[ignore = "spawned in an isolated child process by memory_r3_b1_* to measure exact per-workload VmHWM"]
fn rss_probe_r3_b1_json_fence() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let inner = build_dense_widget_json_body(Some("json-fence-3m"), 3_180 * 1024);
    let fenced = format!("```json\n{inner}\n```");
    drop(inner);
    let path = dir.path().join("probe-r3-b1-json-fence.jsonl");
    write_single_message_jsonl(&path, "assistant", &fenced);
    drop(fenced);

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-r3-b1-json-fence".to_owned()),
        state_dir: Some(state_dir),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated R3-B1 3.1 MiB ```json fence", || {
            run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("R3-B1 3.1 MiB ```json fence");
}

#[test]
#[ignore = "spawned in an isolated child process by memory_r3_b1_* to measure exact per-workload VmHWM"]
fn rss_probe_r3_b1_openui_fence() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let inner = build_dense_widget_json_body(Some("openui-fence-3m"), 3_180 * 1024);
    let fenced = format!("```openui\n{inner}\n```");
    drop(inner);
    let path = dir.path().join("probe-r3-b1-openui-fence.jsonl");
    write_single_message_jsonl(&path, "assistant", &fenced);
    drop(fenced);

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-r3-b1-openui-fence".to_owned()),
        state_dir: Some(state_dir),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated R3-B1 3.1 MiB ```openui fence", || {
            run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("R3-B1 3.1 MiB ```openui fence");
}

/// Writes a single JSONL message whose raw JSON line is ~3.7 MiB (`< MAX_TRANSCRIPT_LINE_BYTES`)
/// filled with short lines (`a\n` -> `a\n` JSON-escaped as `a\\n`, 3 bytes per line) or blank
/// lines (`\n` -> `\\n`, 2 bytes per line) between a head marker and tail marker so the message
/// has >1.2M–1.8M lines.
fn write_short_lines_3_7mib_jsonl(
    path: &std::path::Path,
    head_marker: &str,
    escaped_unit: &[u8],
    target_raw_bytes: usize,
) {
    let mut file = File::create(path).unwrap();
    let prefix = format!("{{\"role\":\"user\",\"content\":\"{head_marker}\\n");
    let suffix = b"\\nSHORT_LINES_TAIL_END\"}\n";
    file.write_all(prefix.as_bytes()).unwrap();

    let mut chunk = Vec::with_capacity(64 * 1024);
    while chunk.len() + escaped_unit.len() <= 64 * 1024 {
        chunk.extend_from_slice(escaped_unit);
    }

    let mut written = prefix.len();
    while written + chunk.len() + suffix.len() <= target_raw_bytes {
        file.write_all(&chunk).unwrap();
        written += chunk.len();
    }
    while written + escaped_unit.len() + suffix.len() <= target_raw_bytes {
        file.write_all(escaped_unit).unwrap();
        written += escaped_unit.len();
    }
    file.write_all(suffix).unwrap();
    file.flush().unwrap();

    let actual_len = fs::metadata(path).unwrap().len() as usize;
    assert!(
        actual_len > 3_600 * 1024 && actual_len < MAX_TRANSCRIPT_LINE_BYTES,
        "short-lines JSONL length {actual_len} must be ~3.7 MiB and < MAX_TRANSCRIPT_LINE_BYTES"
    );
}

#[test]
fn memory_r4_b2_3_7mib_short_lines_and_blank_lines_stay_under_budget() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let discovery = HookDiscoveryConfig::default();

    // Case A: ~3.7 MiB JSONL line of `a\n` (~1.29M short lines).
    let path_a = dir.path().join("r4-b2-3_7mib-a-nl.jsonl");
    write_short_lines_3_7mib_jsonl(
        &path_a,
        "SHORT_LINES_A_HEAD error: failed short line check",
        b"a\\n",
        3_790 * 1024,
    );

    let opts_a = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path_a),
        session_id: Some("r4-b2-a-nl".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out_a, peak_a) =
        measure_peak_heap_bytes(&guard, "R4-B2 3.7 MiB `a\\n` short lines", || {
            run_pre_compact(opts_a, &discovery, None).unwrap()
        });
    let parsed_a: PreCompactJsonOutput = serde_json::from_str(&out_a).unwrap();
    assert_eq!(parsed_a.meta.total_turns, 1);
    assert!(!parsed_a.kept.is_empty());
    assert!(parsed_a.kept[0].preview.contains("SHORT_LINES_A_HEAD"));
    assert!(
        peak_a < MAX_PEAK_HEAP_BYTES,
        "R4-B2 3.7 MiB `a\\n` peak heap {peak_a} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_r4_b2_3_7mib_a_nl");

    // Case B: ~3.7 MiB JSONL line of blank lines `\n` (~1.94M blank lines).
    let path_nl = dir.path().join("r4-b2-3_7mib-blank-nl.jsonl");
    write_short_lines_3_7mib_jsonl(
        &path_nl,
        "BLANK_LINES_HEAD error: failed blank line check",
        b"\\n",
        3_790 * 1024,
    );

    let opts_nl = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path_nl),
        session_id: Some("r4-b2-blank-nl".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out_nl, peak_nl) =
        measure_peak_heap_bytes(&guard, "R4-B2 3.7 MiB blank `\\n` lines", || {
            run_pre_compact(opts_nl, &discovery, None).unwrap()
        });
    let parsed_nl: PreCompactJsonOutput = serde_json::from_str(&out_nl).unwrap();
    assert_eq!(parsed_nl.meta.total_turns, 1);
    assert!(!parsed_nl.kept.is_empty());
    assert!(parsed_nl.kept[0].preview.contains("BLANK_LINES_HEAD"));
    assert!(
        peak_nl < MAX_PEAK_HEAP_BYTES,
        "R4-B2 3.7 MiB blank `\\n` peak heap {peak_nl} exceeded {MAX_PEAK_HEAP_BYTES}"
    );
    run_isolated_rss_probe("rss_probe_r4_b2_3_7mib_blank_nl");
}

#[test]
#[ignore = "spawned in an isolated child process by memory_r4_b2_* to measure exact per-workload VmHWM"]
fn rss_probe_r4_b2_3_7mib_a_nl() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("probe-r4-b2-a-nl.jsonl");
    write_short_lines_3_7mib_jsonl(
        &path,
        "SHORT_LINES_A_HEAD error: failed short line check",
        b"a\\n",
        3_790 * 1024,
    );

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-r4-b2-a-nl".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated R4-B2 3.7 MiB `a\\n` short lines", || {
            run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("R4-B2 3.7 MiB `a\\n` short lines");
}

#[test]
#[ignore = "spawned in an isolated child process by memory_r4_b2_* to measure exact per-workload VmHWM"]
fn rss_probe_r4_b2_3_7mib_blank_nl() {
    let guard = lock_memory_harness();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("probe-r4-b2-blank-nl.jsonl");
    write_short_lines_3_7mib_jsonl(
        &path,
        "BLANK_LINES_HEAD error: failed blank line check",
        b"\\n",
        3_790 * 1024,
    );

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(path),
        session_id: Some("rss-r4-b2-blank-nl".to_owned()),
        threshold: 0.30,
        ..Default::default()
    };
    let (out, peak) =
        measure_peak_heap_bytes(&guard, "isolated R4-B2 3.7 MiB blank `\\n` lines", || {
            run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap()
        });
    let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed.meta.total_turns, 1);
    assert!(peak < MAX_PEAK_HEAP_BYTES);
    assert_isolated_rss_under_budget("R4-B2 3.7 MiB blank `\\n` lines");
}
