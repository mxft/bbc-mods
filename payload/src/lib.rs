//! Standalone universal BBC Mods DLL (`bbc_mods.dll`) containing the released public mods:
//! Mod Settings (`bbc-mods`), Classic Mode (`classic-mode`), and First Person (`first-person`).
//!
//! Loaded automatically by `xinput1_4.dll` right before the title's entry point executes — works
//! unmodified across LARP v1.2.2, v1.2.3, v1.2.4, v1.2.5+, NVIDIA and AMD, without ever
//! recompiling or replacing `larp.exe`.

pub(crate) mod larp_loader;
mod self_bootstrap;

use std::ffi::{CStr, c_char};
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};

static INIT_ONCE: Once = Once::new();

fn detour_bridge(
    target: usize,
    entry: &[u8],
    rip_rel: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), String> {
    // SAFETY: called before the title starts executing.
    unsafe { larp_loader::detour(target, entry, rip_rel, hook, original) }
}

fn call_site_bridge(target: usize, old: &[u8; 5], hook: usize) -> Result<(), String> {
    // SAFETY: called before the title starts executing.
    unsafe { larp_loader::call_site(target, old, hook) }
}

// ---------------------------------------------------------------------------------------------
// Stable C-ABI Plugin SDK exported by `bbc_mods.dll` for drop-in `mods/*.dll` plugins

fn leak_cstr(p: *const c_char) -> Option<&'static str> {
    if p.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(p) }.to_str().ok()?;
    Some(Box::leak(s.to_owned().into_boxed_str()))
}

/// Returns the BBC Mods C-ABI SDK version (`1`).
#[unsafe(no_mangle)]
pub extern "C" fn bbc_sdk_version() -> u32 {
    1
}

/// Places a 5-byte trampoline detour via `bbc_mods.dll`'s shared executable trampoline pool.
/// Returns `0` on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bbc_sdk_detour(
    target: usize,
    entry_ptr: *const u8,
    entry_len: usize,
    rip_rel_ptr: *const usize,
    rip_rel_len: usize,
    hook: usize,
    original_out: *mut usize,
) -> i32 {
    if target == 0 || entry_ptr.is_null() || entry_len < 5 || hook == 0 || original_out.is_null() {
        return -1;
    }
    let entry = unsafe { std::slice::from_raw_parts(entry_ptr, entry_len) };
    let rip_rel = if rip_rel_ptr.is_null() || rip_rel_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(rip_rel_ptr, rip_rel_len) }
    };
    let tmp = AtomicUsize::new(0);
    match unsafe { larp_loader::detour(target, entry, rip_rel, hook, &tmp) } {
        Ok(()) => {
            unsafe { original_out.write(tmp.load(Ordering::Acquire)) };
            0
        }
        Err(e) => {
            tracing::warn!("bbc_sdk_detour({target:#x}) failed: {e}");
            -2
        }
    }
}

/// Registers or updates a dynamic UTF-8 UI text label served by the game's text lookup hook.
/// Pass `utf8_ptr = NULL` to clear the label.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bbc_sdk_set_dynamic_label(hash: u32, utf8_ptr: *const u8, utf8_len: usize) {
    if utf8_ptr.is_null() {
        bbc_mods::pause_entries::set_dynamic_label(hash, None);
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(utf8_ptr, utf8_len) };
    if let Ok(s) = std::str::from_utf8(bytes) {
        bbc_mods::pause_entries::set_dynamic_label(hash, Some(s));
    }
}

/// Registers a boolean on/off switch in Pause Menu > Mod Settings (persisted in `mods.ini`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bbc_sdk_register_switch(
    group: *const c_char,
    key: *const c_char,
    label: *const c_char,
    help: *const c_char,
    get: extern "C" fn() -> bool,
    set: extern "C" fn(bool),
) {
    let (Some(group), Some(key), Some(label), Some(help)) =
        (leak_cstr(group), leak_cstr(key), leak_cstr(label), leak_cstr(help))
    else {
        return;
    };
    bbc_mods::switches::register_c_switch(group, key, label, help, get, set);
}

/// Registers a multi-value selector row in Pause Menu > Mod Settings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bbc_sdk_register_choice(
    group: *const c_char,
    key: *const c_char,
    label: *const c_char,
    help: *const c_char,
    values: bbc_mods::switches::CValuesFn,
    get: extern "C" fn() -> usize,
    set: extern "C" fn(usize),
) {
    let (Some(group), Some(key), Some(label), Some(help)) =
        (leak_cstr(group), leak_cstr(key), leak_cstr(label), leak_cstr(help))
    else {
        return;
    };
    bbc_mods::switches::register_c_choice(group, key, label, help, values, get, set);
}

/// Registers a numeric slider in Pause Menu > Mod Settings (persisted in `mods.ini`).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bbc_sdk_register_slider(
    group: *const c_char,
    key: *const c_char,
    label: *const c_char,
    help: *const c_char,
    min: i32,
    max: i32,
    step: i32,
    suffix: *const c_char,
    has_legacy_on: bool,
    legacy_on: i32,
    get: extern "C" fn() -> i32,
    set: extern "C" fn(i32),
) {
    let (Some(group), Some(key), Some(label), Some(help), Some(suffix)) = (
        leak_cstr(group),
        leak_cstr(key),
        leak_cstr(label),
        leak_cstr(help),
        leak_cstr(suffix),
    ) else {
        return;
    };
    let legacy_on = has_legacy_on.then_some(legacy_on);
    bbc_mods::switches::register_c_slider(
        group, key, label, help, min, max, step, suffix, legacy_on, get, set,
    );
}

/// Logs an info line from a plugin DLL into `logs/bbc-mods.log`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bbc_sdk_log(utf8_ptr: *const u8, utf8_len: usize) {
    if utf8_ptr.is_null() || utf8_len == 0 {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(utf8_ptr, utf8_len) };
    if let Ok(s) = std::str::from_utf8(bytes) {
        tracing::info!("{s}");
    }
}

fn init_logging() {
    let log_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .map(|d| {
            if d.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin")) {
                d.parent().map(PathBuf::from).unwrap_or(d)
            } else {
                d
            }
        })
        .unwrap_or_else(|| PathBuf::from("."))
        .join("logs");
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("bbc-mods.log");
    if let Ok(file) = OpenOptions::new().create(true).write(true).truncate(true).open(&log_path) {
        let _ = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_target(false)
            .with_writer(std::sync::Mutex::new(file))
            .try_init();
    }
}

/// Entry point called by `xinput1_4.dll` (or a future native LARP plugin loader) on the title
/// main thread right before the title executes its first instruction.
#[unsafe(no_mangle)]
pub extern "C" fn bbc_mod_init(base: usize, tls_index: u32) {
    INIT_ONCE.call_once(|| {
        init_logging();
        tracing::info!(
            "bbc_mods.dll v{} initializing (base={base:#x}, tls_index={tls_index})",
            env!("CARGO_PKG_VERSION")
        );
        bbc_mods::host::set_detour(detour_bridge);
        bbc_mods::host::set_call_site(call_site_bridge);
        bbc_mods::host::set_title_tls_index(tls_index);
        undress_wardrobe::install(base);
        classic_mode::install(base);
        first_person::install(base);
        intimacy::install(base);
        bbc_mods::pause_entries::install(base);
        tracing::info!("bbc_mods.dll: all released mods installed cleanly");
    });
}
