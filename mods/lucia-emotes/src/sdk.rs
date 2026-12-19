//! Dynamic C-ABI bridge to `bbc_mods.dll` (Pause Menu > Mod Settings & host log),
//! standalone VODKA/LARP root folder resolution, and dedicated `logs/lucia-emotes.log` writer.

#![allow(dead_code)]

use std::ffi::{CString, OsString, c_char, c_void};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleA, GetModuleHandleExW, GetProcAddress,
};

pub type CValuesPush = extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize);
pub type CValuesFn = extern "C" fn(ctx: *mut c_void, push: CValuesPush);

type FnSetDynamicLabel = unsafe extern "C" fn(u32, *const u8, usize);
type FnRegisterSwitch = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    extern "C" fn() -> bool,
    extern "C" fn(bool),
);
type FnRegisterChoice = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    CValuesFn,
    extern "C" fn() -> usize,
    extern "C" fn(usize),
);
type FnRegisterSlider = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    i32,
    i32,
    i32,
    *const c_char,
    bool,
    i32,
    extern "C" fn() -> i32,
    extern "C" fn(i32),
);
type FnLog = unsafe extern "C" fn(*const u8, usize);

struct SdkFns {
    set_label: Option<FnSetDynamicLabel>,
    register_switch: Option<FnRegisterSwitch>,
    register_choice: Option<FnRegisterChoice>,
    register_slider: Option<FnRegisterSlider>,
    log: Option<FnLog>,
}

static SDK: OnceLock<SdkFns> = OnceLock::new();
static ROOT_DIR: OnceLock<PathBuf> = OnceLock::new();
static LOG_FILE: OnceLock<Mutex<Option<std::fs::File>>> = OnceLock::new();
static TITLE_TLS_INDEX: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn init(tls_index: u32) -> bool {
    TITLE_TLS_INDEX.store(tls_index, Ordering::Release);
    let fns = SDK.get_or_init(|| unsafe {
        let h = GetModuleHandleA(b"bbc_mods.dll\0".as_ptr());
        if h.is_null() {
            return SdkFns {
                set_label: None,
                register_switch: None,
                register_choice: None,
                register_slider: None,
                log: None,
            };
        }
        let get = |name: &[u8]| GetProcAddress(h, name.as_ptr());
        SdkFns {
            set_label: get(b"bbc_sdk_set_dynamic_label\0").map(|f| std::mem::transmute(f)),
            register_switch: get(b"bbc_sdk_register_switch\0").map(|f| std::mem::transmute(f)),
            register_choice: get(b"bbc_sdk_register_choice\0").map(|f| std::mem::transmute(f)),
            register_slider: get(b"bbc_sdk_register_slider\0").map(|f| std::mem::transmute(f)),
            log: get(b"bbc_sdk_log\0").map(|f| std::mem::transmute(f)),
        }
    });

    let _ = LOG_FILE.get_or_init(|| {
        let log_dir = root_dir().join("logs");
        let _ = fs::create_dir_all(&log_dir);
        let path = log_dir.join("lucia-emotes.log");
        let file = OpenOptions::new().create(true).write(true).truncate(true).open(path).ok();
        Mutex::new(file)
    });

    fns.register_switch.is_some() && fns.register_choice.is_some()
}

pub fn title_tls_index() -> Option<u32> {
    let idx = TITLE_TLS_INDEX.load(Ordering::Acquire);
    (idx != u32::MAX).then_some(idx)
}

pub fn has_mod_settings_sdk() -> bool {
    SDK.get()
        .is_some_and(|s| s.register_switch.is_some() && s.register_choice.is_some())
}

/// Resolves the VODKA/LARP root folder containing `mods\lucia_emotes.dll` (or `bin\mods\lucia_emotes.dll`).
pub fn root_dir() -> &'static PathBuf {
    ROOT_DIR.get_or_init(|| {
        let mut hmod = std::ptr::null_mut();
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                root_dir as *const () as *const u16,
                &mut hmod,
            )
        };
        if ok != 0 && !hmod.is_null() {
            let mut buf = [0u16; 1024];
            let len = unsafe { GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) } as usize;
            if len > 0 && len < buf.len() {
                let dll_path = PathBuf::from(OsString::from_wide(&buf[..len]));
                if let Some(mods_dir) = dll_path.parent() {
                    if mods_dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case("mods")) {
                        if let Some(parent) = mods_dir.parent() {
                            if parent.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin")) {
                                if let Some(root) = parent.parent() {
                                    return root.to_path_buf();
                                }
                            }
                            return parent.to_path_buf();
                        }
                    }
                    return mods_dir.to_path_buf();
                }
            }
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    })
}

/// Returns `<root>\mods\lucia_emotes` (or `<root>\bin\mods\lucia_emotes` if present).
pub fn data_dir() -> PathBuf {
    let root = root_dir();
    let direct = root.join("mods").join("lucia_emotes");
    if direct.exists() {
        return direct;
    }
    let bin_mods = root.join("bin").join("mods").join("lucia_emotes");
    if bin_mods.exists() {
        return bin_mods;
    }
    direct
}

pub fn log(msg: &str) {
    let ts = crate::now_ms();
    if let Some(m) = LOG_FILE.get() {
        if let Ok(mut guard) = m.lock() {
            if let Some(f) = guard.as_mut() {
                let _ = writeln!(f, "[{ts:08}ms] {msg}");
                let _ = f.flush();
            }
        }
    }
    if let Some(f) = SDK.get().and_then(|s| s.log) {
        unsafe { f(msg.as_ptr(), msg.len()) };
    }
}

pub fn register_switch(
    group: &str,
    key: &str,
    label: &str,
    help: &str,
    get: extern "C" fn() -> bool,
    set: extern "C" fn(bool),
) {
    let Some(f) = SDK.get().and_then(|s| s.register_switch) else {
        return;
    };
    let (Ok(g), Ok(k), Ok(l), Ok(h)) = (
        CString::new(group),
        CString::new(key),
        CString::new(label),
        CString::new(help),
    ) else {
        return;
    };
    unsafe { f(g.as_ptr(), k.as_ptr(), l.as_ptr(), h.as_ptr(), get, set) };
}

pub fn register_choice(
    group: &str,
    key: &str,
    label: &str,
    help: &str,
    values: CValuesFn,
    get: extern "C" fn() -> usize,
    set: extern "C" fn(usize),
) {
    let Some(f) = SDK.get().and_then(|s| s.register_choice) else {
        return;
    };
    let (Ok(g), Ok(k), Ok(l), Ok(h)) = (
        CString::new(group),
        CString::new(key),
        CString::new(label),
        CString::new(help),
    ) else {
        return;
    };
    unsafe { f(g.as_ptr(), k.as_ptr(), l.as_ptr(), h.as_ptr(), values, get, set) };
}

#[allow(clippy::too_many_arguments)]
pub fn register_slider(
    group: &str,
    key: &str,
    label: &str,
    help: &str,
    min: i32,
    max: i32,
    step: i32,
    suffix: &str,
    legacy_on: Option<i32>,
    get: extern "C" fn() -> i32,
    set: extern "C" fn(i32),
) {
    let Some(f) = SDK.get().and_then(|s| s.register_slider) else {
        return;
    };
    let (Ok(g), Ok(k), Ok(l), Ok(h), Ok(sfx)) = (
        CString::new(group),
        CString::new(key),
        CString::new(label),
        CString::new(help),
        CString::new(suffix),
    ) else {
        return;
    };
    let (has_legacy_on, legacy_on) = match legacy_on {
        Some(v) => (true, v),
        None => (false, 0),
    };
    unsafe {
        f(
            g.as_ptr(),
            k.as_ptr(),
            l.as_ptr(),
            h.as_ptr(),
            min,
            max,
            step,
            sfx.as_ptr(),
            has_legacy_on,
            legacy_on,
            get,
            set,
        )
    };
}
