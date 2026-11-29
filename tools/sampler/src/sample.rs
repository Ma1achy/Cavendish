//! The sampling itself: the child started below normal priority, its threads found by a
//! ToolHelp snapshot every 20 ms, each busy one suspended, its stack walked and named, resumed.

use std::collections::HashMap;
use std::mem::zeroed;
use std::os::windows::io::AsRawHandle;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::System::Diagnostics::Debug::*;
use windows_sys::Win32::System::Diagnostics::ToolHelp::*;
use windows_sys::Win32::System::Threading::*;
use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

/// A thread counts as busy since its last sample past this many cycles (about 50 µs at 4 GHz):
/// the sampler's own suspend and resume cost it some.
const BUSY_CYCLES: u64 = 200_000;

/// `CONTEXT` must be 16-byte aligned for `GetThreadContext`.
#[repr(C, align(16))]
struct Ctx(CONTEXT);

/// What a run of the child gave.
pub struct Profile {
    /// Each distinct stack, root first, by its frames' names, with its count of samples.
    pub stacks: HashMap<Vec<String>, u64>,
    pub samples: u64,
    pub idle_skipped: u64,
    /// Threads of the child seen.
    pub threads: usize,
    pub seconds: f64,
    pub exit_code: i32,
}

/// Runs `program` with `args` and samples it every `interval_ms` until it exits.
pub fn sample(program: &str, args: &[String], interval_ms: u64) -> Result<Profile, String> {
    // The symbol search path is the program's folder, so the path is made absolute first.
    let program = std::fs::canonicalize(program).map_err(|e| format!("{program}: {e}"))?;
    let mut child = std::process::Command::new(&program)
        .args(args)
        .spawn()
        .map_err(|e| format!("{}: {e}", program.display()))?;
    let pid = child.id();
    let hproc = child.as_raw_handle() as HANDLE;
    let dir = program.parent().map(|p| p.display().to_string()).unwrap_or_default();
    // SAFETY: `hproc` is the child's handle, alive while `child` is; the strings outlive the calls.
    unsafe {
        SetPriorityClass(hproc, BELOW_NORMAL_PRIORITY_CLASS);
        SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_UNDNAME);
        let wide: Vec<u16> = dir.encode_utf16().chain(std::iter::once(0)).collect();
        if SymInitializeW(hproc, wide.as_ptr(), 1) == 0 {
            eprintln!("sampler: SymInitialize failed ({})", GetLastError());
        }
    }
    let mut threads: HashMap<u32, (HANDLE, u64)> = HashMap::new();
    let mut seen = 0usize;
    let mut raw: HashMap<Vec<u64>, u64> = HashMap::new();
    let mut names: HashMap<u64, String> = HashMap::new();
    let started = Instant::now();
    let mut last_refresh = Instant::now() - Duration::from_secs(10);
    let mut last_symrefresh = Instant::now();
    let (mut samples, mut idle_skipped) = (0u64, 0u64);
    let exit_code = loop {
        if let Ok(Some(status)) = child.try_wait() {
            break status.code().unwrap_or(1);
        }
        if last_refresh.elapsed() >= Duration::from_millis(20) {
            last_refresh = Instant::now();
            // SAFETY: a snapshot handle closed below; the entry is sized as ToolHelp asks.
            unsafe {
                let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
                let mut te: THREADENTRY32 = zeroed();
                te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
                if Thread32First(snap, &mut te) != 0 {
                    loop {
                        if te.th32OwnerProcessID == pid && !threads.contains_key(&te.th32ThreadID) {
                            let h = OpenThread(
                                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                                0,
                                te.th32ThreadID,
                            );
                            if !h.is_null() {
                                threads.insert(te.th32ThreadID, (h, 0));
                                seen += 1;
                            }
                        }
                        if Thread32Next(snap, &mut te) == 0 {
                            break;
                        }
                    }
                }
                CloseHandle(snap);
            }
        }
        if last_symrefresh.elapsed() > Duration::from_secs(2) {
            last_symrefresh = Instant::now();
            // SAFETY: as SymInitializeW's.
            unsafe { SymRefreshModuleList(hproc) };
        }
        let mut dead = vec![];
        for (&tid, (h, cycles)) in threads.iter_mut() {
            // SAFETY: `h` is a thread handle opened above with the rights each call needs; the
            // thread is resumed on every path after it is suspended.
            unsafe {
                let mut now = 0u64;
                if QueryThreadCycleTime(*h, &mut now) == 0 {
                    dead.push(tid);
                    continue;
                }
                if now.saturating_sub(*cycles) < BUSY_CYCLES {
                    idle_skipped += 1;
                    continue;
                }
                if SuspendThread(*h) == u32::MAX {
                    dead.push(tid);
                    continue;
                }
                let mut ctx: Ctx = zeroed();
                // CONTEXT_AMD64 | CONTROL | INTEGER | SEGMENTS.
                ctx.0.ContextFlags = 0x0010_000B;
                let mut frames = Vec::with_capacity(48);
                if GetThreadContext(*h, &mut ctx.0) != 0 {
                    let mut sf: STACKFRAME64 = zeroed();
                    sf.AddrPC.Offset = ctx.0.Rip;
                    sf.AddrPC.Mode = AddrModeFlat;
                    sf.AddrFrame.Offset = ctx.0.Rbp;
                    sf.AddrFrame.Mode = AddrModeFlat;
                    sf.AddrStack.Offset = ctx.0.Rsp;
                    sf.AddrStack.Mode = AddrModeFlat;
                    for _ in 0..64 {
                        let ok = StackWalk64(
                            0x8664, // IMAGE_FILE_MACHINE_AMD64
                            hproc,
                            *h,
                            &mut sf,
                            &mut ctx.0 as *mut _ as *mut core::ffi::c_void,
                            None,
                            Some(SymFunctionTableAccess64),
                            Some(SymGetModuleBase64),
                            None,
                        );
                        if ok == 0 || sf.AddrPC.Offset == 0 {
                            break;
                        }
                        frames.push(sf.AddrPC.Offset);
                    }
                }
                ResumeThread(*h);
                let mut after = 0u64;
                QueryThreadCycleTime(*h, &mut after);
                *cycles = after;
                if !frames.is_empty() {
                    // A new stack's addresses are named now, while the process is alive.
                    if !raw.contains_key(&frames) {
                        for &a in &frames {
                            names.entry(a).or_insert_with(|| resolve(hproc, a));
                        }
                    }
                    *raw.entry(frames).or_default() += 1;
                    samples += 1;
                }
            }
        }
        for tid in dead {
            if let Some((h, _)) = threads.remove(&tid) {
                // SAFETY: opened above, closed once.
                unsafe { CloseHandle(h) };
            }
        }
        std::thread::sleep(Duration::from_millis(interval_ms));
    };
    for (h, _) in threads.into_values() {
        // SAFETY: opened above, closed once.
        unsafe { CloseHandle(h) };
    }
    let mut stacks: HashMap<Vec<String>, u64> = HashMap::new();
    for (frames, n) in raw {
        let named: Vec<String> =
            frames.iter().rev().map(|a| names.get(a).cloned().unwrap_or_else(|| "?".into())).collect();
        *stacks.entry(named).or_default() += n;
    }
    Ok(Profile {
        stacks,
        samples,
        idle_skipped,
        threads: seen,
        seconds: started.elapsed().as_secs_f64(),
        exit_code,
    })
}

/// The name of the function at `addr`, or `module+offset` when it has no symbol.
fn resolve(hproc: HANDLE, addr: u64) -> String {
    const MAX: usize = 512;
    // SAFETY: the buffer holds a SYMBOL_INFOW and MAX more UTF-16 units, as MaxNameLen says;
    // the name read back is NameLen units long, within it.
    unsafe {
        let mut buf = vec![0u64; (std::mem::size_of::<SYMBOL_INFOW>() + MAX * 2).div_ceil(8)];
        let info = buf.as_mut_ptr() as *mut SYMBOL_INFOW;
        (*info).SizeOfStruct = std::mem::size_of::<SYMBOL_INFOW>() as u32;
        (*info).MaxNameLen = MAX as u32;
        let mut disp = 0u64;
        if SymFromAddrW(hproc, addr, &mut disp, info) != 0 {
            let len = ((*info).NameLen as usize).min(MAX);
            let name = std::slice::from_raw_parts((*info).Name.as_ptr(), len);
            // A folded stack separates frames by `;` and the count by a space.
            String::from_utf16_lossy(name).replace(';', ":").replace(' ', "")
        } else {
            let base = SymGetModuleBase64(hproc, addr);
            format!("0x{base:x}+{:x}", addr - base)
        }
    }
}
