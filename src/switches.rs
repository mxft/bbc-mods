//! The "Mod Settings" screen's contents: every mod's live switches, sliders and choices, registered
//! by the mods themselves at start. A switch or slider acts at once (the mod's own `set`) and its
//! value is kept in `mods.ini`, read back at the next start. The file is `BBC_MODS_INI` if set,
//! else `mods.ini` in the folder above the launcher's executable.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};

/// One switch of a mod.
#[derive(Clone, Copy)]
pub struct Switch {
    /// The mod's name: its tab on the screen.
    pub group: &'static str,
    /// Unique key, also its `mods.ini` key (e.g. `free_combat.on`).
    pub key: &'static str,
    pub label: &'static str,
    /// One line of help.
    pub help: &'static str,
    /// The switch's value now.
    pub get: fn() -> bool,
    /// Turns it on or off; the mod reacts at once.
    pub set: fn(bool),
}

/// C-ABI callback variant for external plugin DLLs (`mods/*.dll`).
#[derive(Clone, Copy)]
pub enum SwitchKind {
    Rust { get: fn() -> bool, set: fn(bool) },
    C { get: extern "C" fn() -> bool, set: extern "C" fn(bool) },
}

#[derive(Clone, Copy)]
pub struct SwitchEntry {
    pub group: &'static str,
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: SwitchKind,
}

impl SwitchEntry {
    pub fn get(self) -> bool {
        match self.kind {
            SwitchKind::Rust { get, .. } => get(),
            SwitchKind::C { get, .. } => get(),
        }
    }

    pub fn set(self, v: bool) {
        match self.kind {
            SwitchKind::Rust { set, .. } => set(v),
            SwitchKind::C { set, .. } => set(v),
        }
    }
}

static SWITCHES: Mutex<Vec<SwitchEntry>> = Mutex::new(Vec::new());

/// One numeric slider of a mod (a native slider bar, persisted as an integer in `mods.ini`).
#[derive(Clone, Copy)]
pub struct Slider {
    /// The mod's name: its tab on the screen (shared with its switches and choices, if any).
    pub group: &'static str,
    /// Unique key, also its `mods.ini` key.
    pub key: &'static str,
    pub label: &'static str,
    /// One line of help.
    pub help: &'static str,
    pub min: i32,
    pub max: i32,
    pub step: i32,
    /// Unit appended to every value shown in the label and on the bar (for example `"%"`).
    pub suffix: &'static str,
    /// Maps an older on/off `mods.ini` value (`1` / `on` / `true`) to a slider strength.
    pub legacy_on: Option<i32>,
    /// The slider's value now.
    pub get: fn() -> i32,
    /// Sets the value; the mod reacts at once.
    pub set: fn(i32),
}

#[derive(Clone, Copy)]
pub enum SliderKind {
    Rust { get: fn() -> i32, set: fn(i32) },
    C { get: extern "C" fn() -> i32, set: extern "C" fn(i32) },
}

#[derive(Clone, Copy)]
pub struct SliderEntry {
    pub group: &'static str,
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub min: i32,
    pub max: i32,
    pub step: i32,
    pub suffix: &'static str,
    pub legacy_on: Option<i32>,
    pub kind: SliderKind,
}

impl SliderEntry {
    fn step(self) -> i32 {
        self.step.max(1)
    }

    fn max_steps(self) -> usize {
        (self.max.max(self.min).saturating_sub(self.min) / self.step()) as usize
    }

    pub fn value_at(self, index: usize) -> i32 {
        let i = index.min(self.max_steps()).min(i32::MAX as usize) as i32;
        self.min.saturating_add(i.saturating_mul(self.step()))
    }

    pub fn index_of(self, value: i32) -> usize {
        let step = self.step();
        let top = self.value_at(self.max_steps());
        let offset = value.clamp(self.min, top).saturating_sub(self.min);
        ((offset + step / 2) / step).clamp(0, self.max_steps().min(i32::MAX as usize) as i32) as usize
    }

    pub fn values(self) -> Vec<String> {
        (0..=self.max_steps())
            .map(|i| format!("{}{}", self.value_at(i), self.suffix))
            .collect()
    }

    pub fn get(self) -> i32 {
        match self.kind {
            SliderKind::Rust { get, .. } => get(),
            SliderKind::C { get, .. } => get(),
        }
    }

    pub fn set(self, value: i32) {
        match self.kind {
            SliderKind::Rust { set, .. } => set(value),
            SliderKind::C { set, .. } => set(value),
        }
    }

    fn normalize(self, value: i32) -> i32 {
        self.value_at(self.index_of(value))
    }
}

static SLIDERS: Mutex<Vec<SliderEntry>> = Mutex::new(Vec::new());

/// One multi-value row of a mod (a selector: Left / Right step through `values`). The mod keeps its own value (it is
/// not written to `mods.ini`); the screen reads `values` and `get` each time it is built, so the list may change.
#[derive(Clone, Copy)]
pub struct Choice {
    /// The mod's name: its tab on the screen (shared with its switches, if any).
    pub group: &'static str,
    /// Unique key.
    pub key: &'static str,
    pub label: &'static str,
    /// One line of help.
    pub help: &'static str,
    /// The values shown, in order.
    pub values: fn() -> Vec<String>,
    /// The index of the value now.
    pub get: fn() -> usize,
    /// Sets the value by index; the mod reacts at once.
    pub set: fn(usize),
}

pub type CValuesPush = extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize);
pub type CValuesFn = extern "C" fn(ctx: *mut c_void, push: CValuesPush);

#[derive(Clone, Copy)]
pub enum ChoiceKind {
    Rust {
        values: fn() -> Vec<String>,
        get: fn() -> usize,
        set: fn(usize),
    },
    C {
        values: CValuesFn,
        get: extern "C" fn() -> usize,
        set: extern "C" fn(usize),
    },
}

#[derive(Clone, Copy)]
pub struct ChoiceEntry {
    pub group: &'static str,
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: ChoiceKind,
}

impl ChoiceEntry {
    pub fn values(self) -> Vec<String> {
        match self.kind {
            ChoiceKind::Rust { values, .. } => values(),
            ChoiceKind::C { values, .. } => {
                extern "C" fn push_str(ctx: *mut c_void, ptr: *const u8, len: usize) {
                    if ctx.is_null() || ptr.is_null() {
                        return;
                    }
                    // SAFETY: `ctx` is `&mut Vec<String>` created below; `ptr..ptr+len` is UTF-8 from the plugin.
                    let out = unsafe { &mut *(ctx as *mut Vec<String>) };
                    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
                    if let Ok(s) = std::str::from_utf8(bytes) {
                        out.push(s.to_owned());
                    }
                }
                let mut out: Vec<String> = Vec::new();
                values((&mut out as *mut Vec<String>).cast(), push_str);
                out
            }
        }
    }

    pub fn get(self) -> usize {
        match self.kind {
            ChoiceKind::Rust { get, .. } => get(),
            ChoiceKind::C { get, .. } => get(),
        }
    }

    pub fn set(self, idx: usize) {
        match self.kind {
            ChoiceKind::Rust { set, .. } => set(idx),
            ChoiceKind::C { set, .. } => set(idx),
        }
    }
}

static CHOICES: Mutex<Vec<ChoiceEntry>> = Mutex::new(Vec::new());
/// The groups (tabs) in the order their first switch or choice was registered.
static ORDER: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

fn note_group(group: &'static str) {
    let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    if !order.contains(&group) {
        order.push(group);
    }
}

/// Registers a mod's multi-value row (call from the mod's install).
pub fn register_choice(choice: Choice) {
    register_choice_entry(ChoiceEntry {
        group: choice.group,
        key: choice.key,
        label: choice.label,
        help: choice.help,
        kind: ChoiceKind::Rust { values: choice.values, get: choice.get, set: choice.set },
    });
}

/// Registers a C-ABI multi-value row from an external plugin DLL.
pub fn register_c_choice(
    group: &'static str,
    key: &'static str,
    label: &'static str,
    help: &'static str,
    values: CValuesFn,
    get: extern "C" fn() -> usize,
    set: extern "C" fn(usize),
) {
    register_choice_entry(ChoiceEntry {
        group,
        key,
        label,
        help,
        kind: ChoiceKind::C { values, get, set },
    });
}

fn register_choice_entry(entry: ChoiceEntry) {
    note_group(entry.group);
    let mut list = CHOICES.lock().unwrap_or_else(|e| e.into_inner());
    if !list.iter().any(|c| c.key == entry.key) {
        list.push(entry);
    }
}

/// Every tab: (group, its switches, its choices, its sliders), groups in registration order.
pub fn tabs() -> Vec<(&'static str, Vec<SwitchEntry>, Vec<ChoiceEntry>, Vec<SliderEntry>)> {
    let order = ORDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let switches = switches().clone();
    let choices = CHOICES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let sliders = SLIDERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    order
        .into_iter()
        .map(|g| {
            (
                g,
                switches.iter().filter(|s| s.group == g).copied().collect(),
                choices.iter().filter(|c| c.group == g).copied().collect(),
                sliders.iter().filter(|s| s.group == g).copied().collect(),
            )
        })
        .collect()
}

/// Sets a slider by its value index; false for an unknown key or index.
pub fn set_slider_index(key: &str, index: usize) -> bool {
    let found = SLIDERS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|s| s.key == key).copied();
    let Some(s) = found else {
        return false;
    };
    if index > s.max_steps() {
        return false;
    }
    let value = s.value_at(index);
    if s.get() != value {
        s.set(value);
        tracing::info!("mod settings: {key} = {value}{}", s.suffix);
        wake_saver();
    }
    true
}

/// Registers a mod's numeric slider (call from the mod's install), applying its `mods.ini` value if any.
pub fn register_slider(slider: Slider) {
    register_slider_entry(SliderEntry {
        group: slider.group,
        key: slider.key,
        label: slider.label,
        help: slider.help,
        min: slider.min,
        max: slider.max,
        step: slider.step,
        suffix: slider.suffix,
        legacy_on: slider.legacy_on,
        kind: SliderKind::Rust { get: slider.get, set: slider.set },
    });
}

/// Registers a C-ABI numeric slider from an external plugin DLL, applying its `mods.ini` value if any.
#[allow(clippy::too_many_arguments)]
pub fn register_c_slider(
    group: &'static str,
    key: &'static str,
    label: &'static str,
    help: &'static str,
    min: i32,
    max: i32,
    step: i32,
    suffix: &'static str,
    legacy_on: Option<i32>,
    get: extern "C" fn() -> i32,
    set: extern "C" fn(i32),
) {
    register_slider_entry(SliderEntry {
        group,
        key,
        label,
        help,
        min,
        max,
        step,
        suffix,
        legacy_on,
        kind: SliderKind::C { get, set },
    });
}

fn register_slider_entry(entry: SliderEntry) {
    note_group(entry.group);
    if let Some(raw) = saved_raw_value(entry.key) {
        entry.set(parse_slider_value(&raw, entry));
    }
    let mut list = SLIDERS.lock().unwrap_or_else(|e| e.into_inner());
    if !list.iter().any(|s| s.key == entry.key) {
        list.push(entry);
    }
    drop(list);
    start_saver();
}

/// Sets a choice by key; false for an unknown key or index.
pub fn set_choice(key: &str, index: usize) -> bool {
    let found = CHOICES.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|c| c.key == key).copied();
    let Some(c) = found else {
        return false;
    };
    if index >= c.values().len() {
        return false;
    }
    if c.get() != index {
        c.set(index);
        tracing::info!("mod settings: {key} = {index}");
    }
    true
}

fn switches() -> std::sync::MutexGuard<'static, Vec<SwitchEntry>> {
    SWITCHES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Registers a mod's switch (call from the mod's install), applying its `mods.ini` value if any.
pub fn register(switch: Switch) {
    register_entry(SwitchEntry {
        group: switch.group,
        key: switch.key,
        label: switch.label,
        help: switch.help,
        kind: SwitchKind::Rust { get: switch.get, set: switch.set },
    });
}

/// Registers a C-ABI switch from an external plugin DLL, applying its `mods.ini` value if any.
pub fn register_c_switch(
    group: &'static str,
    key: &'static str,
    label: &'static str,
    help: &'static str,
    get: extern "C" fn() -> bool,
    set: extern "C" fn(bool),
) {
    register_entry(SwitchEntry {
        group,
        key,
        label,
        help,
        kind: SwitchKind::C { get, set },
    });
}

fn register_entry(entry: SwitchEntry) {
    note_group(entry.group);
    if let Some(on) = saved_value(entry.key) {
        entry.set(on);
    }
    let mut list = switches();
    if !list.iter().any(|s| s.key == entry.key) {
        list.push(entry);
    }
    start_saver();
}

/// The switches, grouped by mod in registration order: (mod name, its switches).
pub fn groups() -> Vec<(&'static str, Vec<SwitchEntry>)> {
    let mut out: Vec<(&'static str, Vec<SwitchEntry>)> = Vec::new();
    for s in switches().iter() {
        match out.iter_mut().find(|(g, _)| *g == s.group) {
            Some((_, v)) => v.push(*s),
            None => out.push((s.group, vec![*s])),
        }
    }
    out
}

/// Sets a switch by key; false for an unknown key. Cheap: the file is written later, off this thread.
pub fn set(key: &str, on: bool) -> bool {
    let found = switches().iter().find(|s| s.key == key).copied();
    let Some(s) = found else {
        return false;
    };
    if s.get() != on {
        s.set(on);
        tracing::info!("mod settings: {key} = {}", if on { "on" } else { "off" });
        wake_saver();
    }
    true
}

fn launcher_root_from_exe(exe: &std::path::Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    if dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin")) {
        dir.parent().map(PathBuf::from).or_else(|| Some(dir.to_path_buf()))
    } else {
        Some(dir.to_path_buf())
    }
}

fn launcher_root() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    launcher_root_from_exe(&exe)
}

fn ini_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BBC_MODS_INI").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(p));
    }
    Some(launcher_root()?.join("mods.ini"))
}

/// Returns the resolved `mods.ini` path used to load and save Mod Settings switches.
pub fn resolved_ini_path() -> Option<PathBuf> {
    ini_path()
}

fn saved_raw_value(key: &str) -> Option<String> {
    let text = std::fs::read_to_string(ini_path()?).ok()?;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == key
        {
            return Some(v.trim().to_owned());
        }
    }
    None
}

fn saved_value(key: &str) -> Option<bool> {
    let v = saved_raw_value(key)?;
    Some(v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"))
}

fn parse_slider_value(raw: &str, entry: SliderEntry) -> i32 {
    let raw = raw.trim();
    if let Some(legacy_on) = entry.legacy_on {
        if raw == "1" || raw.eq_ignore_ascii_case("on") || raw.eq_ignore_ascii_case("true") {
            return entry.normalize(legacy_on);
        }
        if raw == "0" || raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("false") {
            return entry.normalize(entry.min);
        }
    }
    raw.parse::<i32>()
        .map(|v| entry.normalize(v))
        .unwrap_or_else(|_| entry.normalize(entry.get()))
}

fn text() -> String {
    let mut out = String::from("; Mod Settings (pause menu > Mod Settings). 1 = on, 0 = off. Written by the game.\n");
    for (group, list, _choices, sliders) in tabs() {
        if list.is_empty() && sliders.is_empty() {
            continue;
        }
        out.push_str(&format!("\n; {group}\n"));
        for s in list {
            out.push_str(&format!("{} = {}\n", s.key, u8::from(s.get())));
        }
        for s in sliders {
            out.push_str(&format!("{} = {}\n", s.key, s.get()));
        }
    }
    out
}

struct Saver {
    dirty: Mutex<bool>,
    wake: Condvar,
}

static SAVER: OnceLock<&'static Saver> = OnceLock::new();

fn start_saver() {
    SAVER.get_or_init(|| {
        let saver: &'static Saver = Box::leak(Box::new(Saver { dirty: Mutex::new(false), wake: Condvar::new() }));
        let _ = std::thread::Builder::new().name("bbc-mods-save".into()).spawn(move || {
            loop {
                let mut dirty = saver.dirty.lock().unwrap_or_else(|e| e.into_inner());
                while !*dirty {
                    dirty = saver.wake.wait(dirty).unwrap_or_else(|e| e.into_inner());
                }
                *dirty = false;
                drop(dirty);
                // A burst of changes is written once.
                std::thread::sleep(std::time::Duration::from_millis(300));
                if let Some(path) = ini_path() {
                    match std::fs::write(&path, text()) {
                        Ok(()) => tracing::info!("mod settings: saved {}", path.display()),
                        Err(e) => tracing::warn!("mod settings: {} not saved: {e}", path.display()),
                    }
                }
            }
        });
        saver
    });
}

fn wake_saver() {
    if let Some(saver) = SAVER.get() {
        // try_lock: the UI thread never waits on the saver.
        if let Ok(mut d) = saver.dirty.try_lock() {
            *d = true;
            saver.wake.notify_one();
        } else {
            let _ = std::thread::Builder::new().name("bbc-mods-mark".into()).spawn(|| {
                if let Some(s) = SAVER.get() {
                    *s.dirty.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    s.wake.notify_one();
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn slider_formats_values_and_maps_legacy_bool_settings() {
        fn get() -> i32 {
            100
        }
        fn set(_: i32) {}
        let entry = SliderEntry {
            group: "Test",
            key: "test.jiggle",
            label: "Jiggle",
            help: "",
            min: 0,
            max: 200,
            step: 5,
            suffix: "%",
            legacy_on: Some(100),
            kind: SliderKind::Rust { get, set },
        };
        let values = entry.values();
        assert_eq!(values.len(), 41);
        assert_eq!(values[0], "0%");
        assert_eq!(values[20], "100%");
        assert_eq!(values[40], "200%");
        assert_eq!(entry.index_of(100), 20);
        assert_eq!(entry.value_at(20), 100);
        assert_eq!(entry.index_of(57), 11);
        assert_eq!(entry.value_at(999), 200);
        assert_eq!(parse_slider_value("1", entry), 100);
        assert_eq!(parse_slider_value("on", entry), 100);
        assert_eq!(parse_slider_value("true", entry), 100);
        assert_eq!(parse_slider_value("0", entry), 0);
        assert_eq!(parse_slider_value("off", entry), 0);
        assert_eq!(parse_slider_value("150", entry), 150);
        assert_eq!(parse_slider_value("157", entry), 155);
    }

    #[test]
    fn launcher_root_supports_vodka_flat_and_larp_bin_layouts() {
        let vodka_exe = Path::new(r"C:\Games\XboxTitle\test-builds\vodka-fappages-test\vodka.exe");
        assert_eq!(
            launcher_root_from_exe(vodka_exe),
            Some(PathBuf::from(r"C:\Games\XboxTitle\test-builds\vodka-fappages-test"))
        );

        let larp_exe = Path::new(r"C:\Games\XboxTitle\test-builds\visf-fappages-test\Larp\bin\larp.exe");
        assert_eq!(
            launcher_root_from_exe(larp_exe),
            Some(PathBuf::from(r"C:\Games\XboxTitle\test-builds\visf-fappages-test\Larp"))
        );
    }
}
