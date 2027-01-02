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
