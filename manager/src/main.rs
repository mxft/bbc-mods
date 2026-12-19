//! BBC Mod Manager:
//! - Installs universal, LARP-version-independent mod support (`bin\xinput1_4.dll` +
//!   `bin\bbc_mods.dll`) so mods keep working across LARP updates (`v1.2.2`, `v1.2.3`,
//!   `v1.2.4`, `v1.2.5+`, NVIDIA & AMD) without ever replacing `bin\larp.exe`.
//! - Still supports legacy per-version launcher packages (`catalog.builds` / `catalog.package`)
//!   with version-safe backups (`bbc-backup\backup.json`).
//! - Built-in 1-click **Update LARP** from `https://github.com/larpcity/larp/releases` that
//!   updates LARP while preserving `mods.ini`, `custom-radios\`, `data\` (saves), `cache\`,
//!   `options.ini`, `controls.ini`, `game-dir.txt`, and all installed mod DLLs.
//! - Switches mods on and off in `mods.ini` and starts the game.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, State};

const OWNER: &str = concat!("fx", "celess");
const REPO: &str = "bbc-mods";
const LARP_OWNER: &str = "larpcity";
const LARP_REPO: &str = "larp";
const VODKA_OWNER: &str = "skuza-oss";
const VODKA_REPO: &str = "vodka";
const CATALOG_ASSET: &str = "catalog.json";
const BACKUP_DIR: &str = "bbc-backup";
const BACKUP_LIST: &str = "backup.json";
const LOADER_DLL: &str = "xinput1_4.dll";
const PAYLOAD_DLL: &str = "bbc_mods.dll";
const BUILT_IN_CATALOG: &str = include_str!("../catalog.json");
const EMBED_RADIO_EDITOR_CMD: &[u8] = include_bytes!("../../mods/custom-radio/tools/Edit-Radio-Stations.cmd");
const EMBED_RADIO_GUIDE_TXT: &[u8] = include_bytes!("../../mods/custom-radio/tools/HOW-TO-ADD-MUSIC.txt");
const EMBED_RADIO_EDITOR_PS1: &[u8] = include_bytes!("../../mods/custom-radio/tools/radio-editor.ps1");
const INI_HEADER: &str = "; Mod Settings (pause menu > Mod Settings). 1 = on, 0 = off. Written by the game.\n";

// ---------------------------------------------------------------------------------------------
// Catalog (what the release offers)

#[derive(Serialize, Deserialize, Clone, Debug)]
struct Catalog {
    version: String,
    #[serde(default)]
    base: String,
    /// Optional newer BBC Mod Manager executable for 1-click self-update from `fxceless/bbc-mods`.
    #[serde(default)]
    manager: Option<ManagerPackage>,
    /// Universal version-independent mod DLL zip (`bin/xinput1_4.dll` + `bin/bbc_mods.dll`),
    /// works on ANY unmodified LARP release (v1.2.2, v1.2.3, v1.2.4, v1.2.5+, NVIDIA & AMD).
    #[serde(default)]
    universal: Option<UniversalPackage>,
    /// Legacy BBC-CNF launcher package.
    package: Option<Package>,
    #[serde(default)]
    previous: Vec<Known>,
    #[serde(default)]
    min_launcher: Option<String>,
    #[serde(default)]
    max_launcher: Option<String>,
    /// Legacy per-LARP-version rebuilt `larp.exe` builds.
    #[serde(default)]
    builds: Vec<LauncherBuild>,
    mods: Vec<ModInfo>,
}

/// Optional Mod Manager self-update asset published on `fxceless/bbc-mods` releases.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct ManagerPackage {
    version: String,
    file: String,
    sha256: String,
    #[serde(default)]
    size: u64,
}

/// Universal DLL package: never touches `bin\larp.exe`, survives every LARP update.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct UniversalPackage {
    file: String,
    sha256: String,
    #[serde(default)]
    size: u64,
    loader_sha256: String,
    payload_sha256: String,
    #[serde(default)]
    plugins: BTreeMap<String, String>,
    #[serde(default)]
    previous: Vec<Known>,
}

/// One legacy "launcher + all mods" build for one launcher release.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct LauncherBuild {
    family: String,
    launcher: String,
    package: Package,
    #[serde(default)]
    previous: Vec<Known>,
}

/// Legacy launcher zip whose `bin/` files go into the player's `bin\`.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct Package {
    file: String,
    sha256: String,
    #[serde(default)]
    size: u64,
    exe_sha256: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct Known {
    version: String,
    exe_sha256: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct ModInfo {
    id: String,
    name: String,
    version: String,
    #[serde(default)]
    tag: String,
    #[serde(default)]
    always_on: bool,
    description: String,
    switches: Vec<SwitchInfo>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct SwitchInfo {
    key: String,
    label: String,
    help: String,
    needs: Option<String>,
    #[serde(default)]
    default_on: bool,
}

/// Latest upstream LARP release discovered from `https://github.com/larpcity/larp/releases`.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct LarpRelease {
    version: String,
    tag: String,
    html_url: String,
    nvidia_asset: Option<LarpAsset>,
    amd_asset: Option<LarpAsset>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct LarpAsset {
    name: String,
    url: String,
    size: u64,
    #[serde(default)]
    sha256: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
struct LarpUpdateInfo {
    current: String,
    latest: String,
    available: bool,
    asset_name: Option<String>,
    asset_size: u64,
    html_url: String,
}

// ---------------------------------------------------------------------------------------------
// Saved settings

fn default_true() -> bool {
    true
}

#[derive(Serialize, Deserialize, Clone)]
struct Config {
    root: Option<PathBuf>,
    start: Option<PathBuf>,
    #[serde(default)]
    larp_root: Option<PathBuf>,
    #[serde(default)]
    vodka_root: Option<PathBuf>,
    #[serde(default)]
    game_dir: Option<PathBuf>,
    #[serde(default = "default_true")]
    auto_update_mods: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            root: None,
            start: None,
            larp_root: None,
            vodka_root: None,
            game_dir: None,
            auto_update_mods: true,
        }
    }
}

fn config_path() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    base.join("bbc-mod-manager").join("config.json")
}

fn load_config() -> Config {
    let mut c: Config = fs::read_to_string(config_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    if let Some(r) = c.root.clone() {
        remember_family_root(&mut c, &r);
    }
    c
}

fn save_config(c: &Config) -> Result<(), String> {
    let p = config_path();
    if let Some(d) = p.parent() {
        fs::create_dir_all(d).map_err(|e| format!("Could not save settings: {e}"))?;
    }
    fs::write(&p, serde_json::to_string_pretty(c).unwrap_or_default())
        .map_err(|e| format!("Could not save settings: {e}"))
}

struct App {
    config: Mutex<Config>,
    catalog: Mutex<(Catalog, &'static str)>,
    larp_release: Mutex<Option<LarpRelease>>,
    /// File path -> (size, modified, sha256): hashing large binaries on every refresh is slow.
    hashes: Mutex<HashMap<PathBuf, (u64, SystemTime, String)>>,
    /// File path -> (size, modified, has_compiled_in_mods): detects legacy/custom compiled-in `larp.exe`.
    compiled_mods: Mutex<HashMap<PathBuf, (u64, SystemTime, bool)>>,
    /// Cached Mandy areola texture inspection keyed by `(ttpf_path, size, modified, backup_exists)`.
    mandy_patch: Mutex<Option<(PathBuf, u64, SystemTime, bool, MandyPatchInfo)>>,
    /// Cached Pester & Fappages UI art inspection keyed by `(ttpf_path, size, modified, backup_exists)`.
    pester_patch: Mutex<Option<(PathBuf, u64, SystemTime, bool, MandyPatchInfo)>>,
    busy: Mutex<bool>,
}

fn built_in_catalog() -> Catalog {
    serde_json::from_str(BUILT_IN_CATALOG).expect("built-in catalog.json parses")
}

// ---------------------------------------------------------------------------------------------
// The launcher folder

#[derive(Clone, Debug, PartialEq)]
struct Layout {
    /// The folder the player picked (start files, BUILD.txt, mods.ini, bbc-backup).
    home: PathBuf,
    /// The folder that holds the launcher exe and its DLLs (`<home>\bin` or `<home>`).
    dir: PathBuf,
    /// The launcher exe, under whatever name this variant gives it.
    exe: PathBuf,
}

impl Layout {
    fn ini(&self) -> PathBuf {
        self.home.join("mods.ini")
    }
    fn intimacy_keys_ini(&self) -> PathBuf {
        self.home.join("intimacy-keys.ini")
    }
    fn loader_dll(&self) -> PathBuf {
        self.dir.join(LOADER_DLL)
    }
    fn payload_dll(&self) -> PathBuf {
        self.dir.join(PAYLOAD_DLL)
    }
}

const CNF_EXE: &str = concat!("vic", "tory.exe");
const VODKA_EXE: &str = "vodka.exe";
const VODKA_LAUNCHER_EXE: &str = "vodka-launcher.exe";

fn launcher_exe_in(dir: &Path) -> Option<PathBuf> {
    let exes: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe")))
        .collect();
    let named = |n: &str| exes.iter().find(|p| p.file_name().is_some_and(|f| f.eq_ignore_ascii_case(n))).cloned();
    named("larp.exe")
        .or_else(|| named(VODKA_EXE))
        .or_else(|| named(CNF_EXE))
        .or_else(|| {
            exes.iter()
                .filter(|p| {
                    p.file_name().is_none_or(|f| {
                        let low = f.to_string_lossy().to_ascii_lowercase();
                        low != VODKA_LAUNCHER_EXE
                            && low != "bbc-mod-manager.exe"
                            && !low.starts_with("uninst")
                    })
                })
                .max_by_key(|p| p.metadata().map(|m| m.len()).unwrap_or(0))
                .cloned()
        })
}

fn find_layout(home: &Path) -> Option<Layout> {
    let bin = home.join("bin");
    if let Some(exe) = launcher_exe_in(&bin) {
        return Some(Layout { home: home.to_path_buf(), dir: bin, exe });
    }
    let vodka = home.join(VODKA_EXE);
    if vodka.is_file() {
        return Some(Layout { home: home.to_path_buf(), dir: home.to_path_buf(), exe: vodka });
    }
    if home.join("shader-replace").is_dir() {
        let exe = launcher_exe_in(home)?;
        return Some(Layout { home: home.to_path_buf(), dir: home.to_path_buf(), exe });
    }
    None
}

fn is_vodka_layout(layout: &Layout) -> bool {
    layout.exe.file_name().is_some_and(|n| n.eq_ignore_ascii_case(VODKA_EXE))
}

fn vodka_version(layout: &Layout) -> Option<(u32, u32, u32)> {
    let text = fs::read_to_string(layout.home.join("CHANGELOG.md")).ok()?;
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("## ") {
            let token = rest
                .trim_start()
                .trim_start_matches('[')
                .split(|c: char| c.is_whitespace() || c == ']' || c == '-')
                .next()
                .unwrap_or("");
            if let Some(v) = parse_version(token) {
                return Some(v);
            }
        }
    }
    None
}

fn normalise_root(picked: &Path) -> Result<PathBuf, String> {
    let mut p = picked.to_path_buf();
    if p.is_file() {
        p = p.parent().map(Path::to_path_buf).unwrap_or_default();
    }
    if p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin"))
        && let Some(up) = p.parent()
        && find_layout(up).is_some_and(|l| l.dir == p)
    {
        p = up.to_path_buf();
    }
    if find_layout(&p).is_some() {
        Ok(p)
    } else {
        Err("That does not look like a LARP or VODKA folder. Pick the folder you play from (with \"bin\\larp.exe\" or \"vodka.exe\").".into())
    }
}

fn start_scripts(root: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(root)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("cmd") || x.eq_ignore_ascii_case("bat"))
                })
                .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .filter(|n| {
                    let l = n.to_ascii_lowercase();
                    !l.starts_with("configure")
                        && !l.starts_with("import-cache")
                        && !l.starts_with("update-from-old-folder")
                        && !l.contains("defender")
                        && !l.contains("runasadmin")
                })
                .collect()
        })
        .unwrap_or_default();
    if root.join(VODKA_LAUNCHER_EXE).is_file() && !v.iter().any(|n| n.eq_ignore_ascii_case(VODKA_LAUNCHER_EXE)) {
        v.push(VODKA_LAUNCHER_EXE.to_owned());
    } else if v.is_empty() && root.join(VODKA_EXE).is_file() {
        v.push(VODKA_EXE.to_owned());
    }
    v.sort_by_key(|n| n.to_ascii_lowercase());
    v
}

#[derive(Serialize, Clone, Debug, PartialEq)]
struct LauncherCheck {
    family: String,
    version: Option<String>,
    amd: bool,
    ok: bool,
    universal: bool,
    message: String,
}

fn parse_version(text: &str) -> Option<(u32, u32, u32)> {
    let t = text.trim().trim_start_matches(['v', 'V']);
    let mut it = t.split('.').map(|p| p.trim().parse::<u32>().ok());
    Some((it.next()??, it.next()??, it.next().flatten().unwrap_or(0)))
}

fn version_in(line: &str) -> Option<(u32, u32, u32)> {
    let b = line.as_bytes();
    for i in 0..b.len() {
        if (b[i] == b'v' || b[i] == b'V') && b.get(i + 1).is_some_and(u8::is_ascii_digit) {
            let rest: String = line[i + 1..].chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
            if rest.matches('.').count() >= 1 {
                return parse_version(rest.trim_end_matches('.'));
            }
        }
    }
    None
}

fn build_line(layout: &Layout) -> String {
    fs::read_to_string(layout.home.join("BUILD.txt"))
        .ok()
        .and_then(|t| t.lines().map(str::trim).find(|l| !l.is_empty()).map(str::to_owned))
        .unwrap_or_default()
}

fn larp_version(line: &str) -> Option<(u32, u32, u32)> {
    let up = line.trim_start().to_ascii_uppercase();
    if up.starts_with("LARP V") || up.starts_with("LARPCITY V") || up.starts_with("LARPCITY ") {
        version_in(line)
    } else {
        None
    }
}

fn larp_build(cat: &Catalog, v: (u32, u32, u32)) -> Option<&LauncherBuild> {
    cat.builds.iter().find(|b| b.family.eq_ignore_ascii_case("LARP") && parse_version(&b.launcher) == Some(v))
}

fn legacy_package_for(layout: &Layout, cat: &Catalog) -> Option<Package> {
    match larp_version(&build_line(layout)) {
        Some(v) => larp_build(cat, v).map(|b| b.package.clone()),
        None => cat.package.clone(),
    }
}

const OTHER_FAMILY_SHADERS: &str = "heap-2097152";

fn check_launcher(layout: &Layout, cat: &Catalog) -> LauncherCheck {
    let want = cat.max_launcher.clone().unwrap_or_else(|| cat.base.clone());
    let line = build_line(layout);
    let is_bbc_cnf = line.to_ascii_uppercase().contains("BBC-CNF");
    let amd = line.to_ascii_lowercase().contains("amd");
    let version = version_in(&line);
    let shown = version.map(|(a, b, c)| format!("{a}.{b}.{c}"));
    let exe_name = layout.exe.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let has_universal = cat.universal.is_some();

    if is_vodka_layout(layout) {
        let v_shown = vodka_version(layout).map(|(a, b, c)| format!("{a}.{b}.{c}"));
        let label = match &v_shown {
            Some(v) => format!("VODKA v{v}"),
            None => "VODKA".into(),
        };
        if has_universal {
            return LauncherCheck {
                family: "VODKA".into(),
                version: v_shown,
                amd: false,
                ok: true,
                universal: true,
                message: format!(
                    "{label} found: universal mod support adds xinput1_4.dll + bbc_mods.dll without touching vodka.exe, works with VODKA Launcher, and stays intact across VODKA updates."
                ),
            };
        }
        return LauncherCheck {
            family: "VODKA".into(),
            version: v_shown,
            amd: false,
            ok: false,
            universal: false,
            message: format!(
                "{label} found: legacy launcher builds do not support VODKA — refresh online or install a universal DLL mod zip (.zip button below)."
            ),
        };
    }

    let other_family = !has_universal
        && !is_bbc_cnf
        && larp_version(&line).is_none()
        && (line.to_ascii_lowercase().contains("enhanced fork")
            || layout.dir.join("shader-replace").join(OTHER_FAMILY_SHADERS).is_dir());
    if other_family {
        return LauncherCheck {
            family: "Other".into(),
            version: shown,
            amd,
            ok: false,
            universal: false,
            message: "This is an unsupported launcher family. Download LARP with the button below, set it up, then pick its folder here.".into(),
        };
    }

    if let Some(v) = larp_version(&line) {
        let v_text = format!("{}.{}.{}", v.0, v.1, v.2);
        // Universal DLL mode works on ANY LARP version (1.2.2, 1.2.3, 1.2.4, 1.2.5+, NVIDIA & AMD)!
        if has_universal {
            return LauncherCheck {
                family: "LARP".into(),
                version: Some(v_text.clone()),
                amd,
                ok: true,
                universal: true,
                message: format!(
                    "LARP v{v_text}{} found: universal mod support works without replacing larp.exe, and stays intact when you update LARP.",
                    if amd { " (AMD)" } else { "" }
                ),
            };
        }
        if amd {
            return LauncherCheck {
                family: "LARP".into(),
                version: Some(v_text),
                amd,
                ok: false,
                universal: false,
                message: "This is an AMD build. Legacy launcher builds are NVIDIA-only; install a universal DLL mod package instead.".into(),
            };
        }
        if larp_build(cat, v).is_some() {
            return LauncherCheck {
                family: "LARP".into(),
                version: Some(v_text.clone()),
                amd,
                ok: true,
                universal: false,
                message: format!(
                    "LARP v{v_text} found: works with mods. Installing puts LARP v{v_text} with the mods in its place (your original is backed up)."
                ),
            };
        }
        let out: Vec<String> =
            cat.builds.iter().filter(|b| b.family.eq_ignore_ascii_case("LARP")).map(|b| format!("v{}", b.launcher)).collect();
        let now = if out.is_empty() { String::new() } else { format!(" (legacy builds out for LARP {})", out.join(", ")) };
        return LauncherCheck {
            family: "LARP".into(),
            version: Some(v_text.clone()),
            amd,
            ok: false,
            universal: false,
            message: format!(
                "Your launcher is LARP v{v_text}. A legacy launcher build for it isn't out yet{now} — you can still install a universal DLL mod zip (.zip button below)."
            ),
        };
    }

    if has_universal {
        return LauncherCheck {
            family: if is_bbc_cnf { "BBC-CNF".into() } else { "CNF".into() },
            version: shown,
            amd,
            ok: true,
            universal: true,
            message: format!(
                "Launcher found ({exe_name}): universal mod support adds xinput1_4.dll + bbc_mods.dll without replacing your launcher exe."
            ),
        };
    }

    if amd {
        return LauncherCheck {
            family: if is_bbc_cnf { "BBC-CNF".into() } else { "CNF".into() },
            version: shown,
            amd,
            ok: false,
            universal: false,
            message: "This is an AMD build. Legacy launcher builds are made for NVIDIA builds.".into(),
        };
    }

    if !is_bbc_cnf {
        return LauncherCheck {
            family: "CNF".into(),
            version: None,
            amd,
            ok: true,
            universal: false,
            message: format!(
                "CNF launcher found ({exe_name}): installing puts BBC-CNF v{want} with the mods in its place (your files are backed up)."
            ),
        };
    }

    let min = cat.min_launcher.as_deref().and_then(parse_version);
    let max = cat.max_launcher.as_deref().and_then(parse_version);
    let v_text = shown.clone().unwrap_or_else(|| "?".into());
    match version {
        Some(v) if min.is_some_and(|m| v < m) => LauncherCheck {
            family: "BBC-CNF".into(),
            version: shown,
            amd,
            ok: false,
            universal: false,
            message: format!("Your BBC-CNF is v{v_text}: update it to v{want} first, then come back."),
        },
        Some(v) if max.is_some_and(|m| v > m) => LauncherCheck {
            family: "BBC-CNF".into(),
            version: shown,
            amd,
            ok: false,
            universal: false,
            message: format!("Your BBC-CNF is v{v_text}, newer than this legacy mod build (made for v{want})."),
        },
        Some(_) => LauncherCheck {
            family: "BBC-CNF".into(),
            version: shown,
            amd,
            ok: true,
            universal: false,
            message: format!("BBC-CNF v{v_text} found: works with mods."),
        },
        None => LauncherCheck {
            family: "BBC-CNF".into(),
            version: None,
            amd,
            ok: false,
            universal: false,
            message: "Couldn't read the BBC-CNF version from BUILD.txt.".into(),
        },
    }
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("Could not read {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("Could not read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn file_hash(app: &App, path: &Path) -> Option<String> {
    let meta = path.metadata().ok()?;
    let key = (meta.len(), meta.modified().ok()?);
    if let Some((len, when, h)) = app.hashes.lock().unwrap().get(path)
        && (*len, *when) == key
    {
        return Some(h.clone());
    }
    let h = sha256_file(path).ok()?;
    app.hashes.lock().unwrap().insert(path.to_path_buf(), (key.0, key.1, h.clone()));
    Some(h)
}

fn process_running(file_name: &str) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
    };
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE {
            return false;
        }
        let mut e: PROCESSENTRY32W = std::mem::zeroed();
        e.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        let mut found = false;
        let mut ok = Process32FirstW(snap, &mut e) != 0;
        while ok {
            let len = e.szExeFile.iter().position(|&c| c == 0).unwrap_or(e.szExeFile.len());
            if String::from_utf16_lossy(&e.szExeFile[..len]).eq_ignore_ascii_case(file_name) {
                found = true;
                break;
            }
            ok = Process32NextW(snap, &mut e) != 0;
        }
        CloseHandle(snap);
        found
    }
}

/// Atomic-style rename with short retries for transient Windows Defender / AV locks on newly written files.
fn rename_with_retry(from: &Path, to: &Path) -> Result<(), std::io::Error> {
    let mut last_err = None;
    for attempt in 0..6 {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = Some(e);
                if attempt < 5 {
                    std::thread::sleep(Duration::from_millis(150));
                }
            }
        }
    }
    Err(last_err.unwrap())
}

fn temp_sibling(dest: &Path, suffix: &str) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

// ---------------------------------------------------------------------------------------------
// mods.ini (same file and format the in-game Mod Settings uses: <launcher>\mods.ini)

fn read_switches(ini: &Path) -> BTreeMap<String, bool> {
    let mut out = BTreeMap::new();
    let Ok(text) = fs::read_to_string(ini) else { return out };
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let v = v.trim();
            let on = v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.parse::<i64>().is_ok_and(|n| n != 0);
            out.insert(k.trim().to_owned(), on);
        }
    }
    out
}

fn write_switch(path: &Path, group: &str, key: &str, on: bool) -> Result<(), String> {
    let text = fs::read_to_string(path).unwrap_or_else(|_| INI_HEADER.to_owned());
    let value = u8::from(on);
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let mut done = false;
    for l in lines.iter_mut() {
        let t = l.trim();
        if t.starts_with(';') || t.starts_with('#') {
            continue;
        }
        if let Some((k, _)) = t.split_once('=')
            && k.trim() == key
        {
            *l = format!("{key} = {value}");
            done = true;
        }
    }
    if !done {
        let header = format!("; {group}");
        if let Some(i) = lines.iter().position(|l| l.trim() == header) {
            let mut at = i + 1;
            while at < lines.len() && !lines[at].trim().is_empty() && !lines[at].trim().starts_with(';') {
                at += 1;
            }
            lines.insert(at, format!("{key} = {value}"));
        } else {
            if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                lines.push(String::new());
            }
            lines.push(header);
            lines.push(format!("{key} = {value}"));
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    let tmp = temp_sibling(path, ".bbc-tmp");
    fs::write(&tmp, out).map_err(|e| format!("Could not write mods.ini: {e}"))?;
    rename_with_retry(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Could not write mods.ini: {e}")
    })
}

// ---------------------------------------------------------------------------------------------
// State for the window

#[derive(Serialize, Clone, Debug)]
struct MandyPatchInfo {
    /// `"not_set"`, `"not_found"`, `"stock"`, `"patched"`, or `"unknown"`.
    state: &'static str,
    game_dir: Option<String>,
    ttpf_path: Option<String>,
    backup: bool,
    detail: String,
}

#[derive(Serialize, Clone, Debug)]
struct DetectedLauncher {
    family: String,
    label: String,
    folder_name: String,
    path: String,
    active: bool,
}

#[derive(Serialize)]
struct Status {
    root: Option<String>,
    exe_name: Option<String>,
    scripts: Vec<String>,
    start: Option<String>,
    /// The installed mod version (`"0.5.0"`, `"local"`, etc.) if mods are active.
    installed: Option<String>,
    /// `"universal"` (DLL loader — survives LARP updates), `"legacy"` (rebuilt exe), or `None`.
    install_mode: Option<&'static str>,
    /// True ONLY when the exact current target build / DLL SHA-256 is installed.
    up_to_date: bool,
    backup: bool,
    running: bool,
    switches: BTreeMap<String, bool>,
    catalog: Catalog,
    catalog_source: &'static str,
    ini: Option<String>,
    launcher: Option<LauncherCheck>,
    larp_update: Option<LarpUpdateInfo>,
    auto_update_mods: bool,
    manager_version: &'static str,
    manager_update_available: bool,
    /// True when `bin\larp.exe` itself has older compiled-in `bbc-mods` hooks (which causes the
    /// universal DLL loader `xinput1_4.dll` to back off so hooks don't collide).
    legacy_compiled_exe: bool,
    mandy_patch: MandyPatchInfo,
    pester_patch: MandyPatchInfo,
    detected_launchers: Vec<DetectedLauncher>,
    visf_keybinds: Option<VisfKeybinds>,
}

#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
struct VisfKeybinds {
    preset: String,
    pad_preset: String,
    controller_swap_modifiers: bool,
    keys: BTreeMap<String, String>,
    pad: BTreeMap<String, String>,
    ini_path: String,
    prompt_keys: Vec<String>,
}

const VISF_PAD_KEYS: &[&str] = &[
    "pad_spend_time",
    "pad_send_home",
    "pad_open_modal",
    "pad_quick_start",
    "pad_end_scene",
    "pad_next_stage",
    "pad_prev_stage",
    "pad_next_pack",
    "pad_speed_up",
    "pad_speed_down",
    "pad_cycle_camera",
    "pad_cycle_outfit",
    "pad_move_mod",
    "pad_reset_pos",
    "pad_erect_up",
    "pad_erect_down",
];

fn visf_pad_defaults(swapped: bool) -> BTreeMap<String, String> {
    let act = if swapped { "RB" } else { "LB" };
    let mv = if swapped { "LB" } else { "RB" };
    [
        ("pad_spend_time", "None".to_owned()),
        ("pad_send_home", "None".to_owned()),
        ("pad_open_modal", "None".to_owned()),
        ("pad_quick_start", format!("{act}+DpadUp")),
        ("pad_end_scene", format!("{act}+B")),
        ("pad_next_stage", format!("{act}+DpadRight")),
        ("pad_prev_stage", format!("{act}+DpadLeft")),
        ("pad_next_pack", format!("{act}+X")),
        ("pad_speed_up", format!("{act}+DpadUp")),
        ("pad_speed_down", format!("{act}+DpadDown")),
        ("pad_cycle_camera", format!("{act}+{mv}")),
        ("pad_cycle_outfit", format!("{act}+Y")),
        ("pad_move_mod", mv.to_owned()),
        ("pad_reset_pos", format!("{mv}+L3")),
        ("pad_erect_up", "None".to_owned()),
        ("pad_erect_down", "None".to_owned()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

fn detect_visf_pad_preset(pad: &BTreeMap<String, String>) -> &'static str {
    for (name, swapped) in [("standard", false), ("swapped", true)] {
        let base = visf_pad_defaults(swapped);
        if VISF_PAD_KEYS.iter().all(|k| {
            let a = pad.get(*k).map(String::as_str).unwrap_or("None").trim();
            let b = base.get(*k).map(String::as_str).unwrap_or("None").trim();
            a.eq_ignore_ascii_case(b)
        }) {
            return name;
        }
    }
    "custom"
}

const VISF_ACTION_KEYS: &[&str] = &[
    "open_modal",
    "quick_start",
    "end_scene",
    "spend_time",
    "send_home",
    "next_stage",
    "prev_stage",
    "next_pack",
    "speed_up",
    "speed_down",
    "cycle_camera",
    "cycle_outfit",
    "kb_move_mod",
    "cam_yaw_left",
    "cam_yaw_right",
    "cam_pitch_up",
    "cam_pitch_down",
    "cam_zoom_in",
    "cam_zoom_out",
    "erect_down",
    "erect_up",
    "nudge_target",
    "nudge_left",
    "nudge_right",
    "nudge_forward",
    "nudge_back",
    "nudge_down",
    "nudge_up",
    "nudge_rot_left",
    "nudge_rot_right",
    "nudge_reset",
];

fn visf_preset_keys(preset: &str) -> BTreeMap<String, String> {
    let mut m: BTreeMap<String, String> = [
        ("open_modal", "F7"),
        ("quick_start", "F8"),
        ("end_scene", "Backspace, F10"),
        ("spend_time", "None"),
        ("send_home", "None"),
        ("next_stage", "RightBracket, PageUp"),
        ("prev_stage", "LeftBracket, PageDown"),
        ("next_pack", "None"),
        ("speed_up", "Plus, NumpadAdd"),
        ("speed_down", "Minus, NumpadSub"),
        ("cycle_camera", "F6"),
        ("cycle_outfit", "F9"),
        ("kb_move_mod", "None"),
        ("cam_yaw_left", "J"),
        ("cam_yaw_right", "L"),
        ("cam_pitch_up", "I"),
        ("cam_pitch_down", "K"),
        ("cam_zoom_in", "O"),
        ("cam_zoom_out", "P"),
        ("erect_down", "Numpad1"),
        ("erect_up", "Numpad3"),
        ("nudge_target", "Numpad0"),
        ("nudge_left", "Numpad4"),
        ("nudge_right", "Numpad6"),
        ("nudge_forward", "Numpad8"),
        ("nudge_back", "Numpad2"),
        ("nudge_down", "Numpad7"),
        ("nudge_up", "Numpad9"),
        ("nudge_rot_left", "NumpadDiv"),
        ("nudge_rot_right", "NumpadMul"),
        ("nudge_reset", "Numpad5"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();

    let norm = preset.trim().to_ascii_lowercase();
    if matches!(norm.as_str(), "vodka" | "vodka_safe" | "vodka-safe" | "vodka_tkl" | "vodka-tkl") {
        m.insert("open_modal".into(), "F5".into());
        m.insert("end_scene".into(), "Backspace".into());
    }
    if matches!(norm.as_str(), "tkl" | "60" | "no_numpad" | "vodka_tkl" | "vodka-tkl") {
        for (k, v) in [
            ("speed_up", "Plus"),
            ("speed_down", "Minus"),
            ("erect_down", "Semicolon"),
            ("erect_up", "Quote"),
            ("nudge_target", "Backslash"),
            ("nudge_left", "Left"),
            ("nudge_right", "Right"),
            ("nudge_forward", "Up"),
            ("nudge_back", "Down"),
            ("nudge_down", "End"),
            ("nudge_up", "Home"),
            ("nudge_rot_left", "Comma"),
            ("nudge_rot_right", "Period"),
            ("nudge_reset", "Slash"),
        ] {
            m.insert(k.into(), v.into());
        }
    }
    m
}

fn detect_visf_preset(keys: &BTreeMap<String, String>) -> &'static str {
    for p in ["default", "tkl", "vodka_safe", "vodka_tkl"] {
        let base = visf_preset_keys(p);
        if VISF_ACTION_KEYS.iter().all(|k| {
            let a = keys.get(*k).map(String::as_str).unwrap_or("None").trim();
            let b = base.get(*k).map(String::as_str).unwrap_or("None").trim();
            a.eq_ignore_ascii_case(b)
        }) {
            return p;
        }
    }
    "custom"
}

fn canonical_prompt_key_name(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    let low = t.to_ascii_lowercase();
    let named = match low.as_str() {
        "mouse1" | "lmb" | "leftclick" => "LMB",
        "mouse2" | "rmb" | "rightclick" => "RMB",
        "mouse3" | "mmb" | "middleclick" => "MMB",
        "mouse4" | "m4" | "xbutton1" => "Mouse4",
        "mouse5" | "m5" | "xbutton2" => "Mouse5",
        "backspace" | "bksp" => "Backspace",
        "tab" => "Tab",
        "enter" | "return" => "Enter",
        "shift" | "lshift" | "rshift" | "0x10" | "0xa0" | "0xa1" => "Shift",
        "ctrl" | "control" | "lctrl" | "rctrl" | "0x11" | "0xa2" | "0xa3" => "Ctrl",
        "alt" | "menu" | "lalt" | "ralt" | "0x12" | "0xa4" | "0xa5" => "Alt",
        "space" | "0x20" => "Space",
        "left" | "arrowleft" => "Left",
        "up" | "arrowup" => "Up",
        "right" | "arrowright" => "Right",
        "down" | "arrowdown" => "Down",
        _ => "",
    };
    if !named.is_empty() {
        return Some(named.to_owned());
    }
    if t.len() == 1 {
        let ch = t.as_bytes()[0].to_ascii_uppercase();
        if ch.is_ascii_uppercase() || ch.is_ascii_digit() {
            return Some((ch as char).to_string());
        }
    }
    None
}

fn read_native_prompt_keys(layout: &Layout) -> Vec<String> {
    let vodka = is_vodka_layout(layout);
    let default_slots: [(&str, &str); 15] = if vodka {
        [
            ("y", "F"),
            ("x", "Space"),
            ("a", "Shift"),
            ("b", "R"),
            ("lb", "Tab"),
            ("rb", "Q"),
            ("lt", "RMB"),
            ("rt", "LMB"),
            ("ls", "Ctrl"),
            ("rs", "C"),
            ("dpadright", "E"),
            ("dpadup", "Up"),
            ("dpaddown", "Down"),
            ("dpadleft", "Left"),
            ("view", "V"),
        ]
    } else {
        [
            ("y", "Y"),
            ("x", "X"),
            ("a", "Enter"),
            ("b", "Backspace"),
            ("lb", "Q"),
            ("rb", "E"),
            ("lt", "Z"),
            ("rt", "C"),
            ("ls", "F"),
            ("rs", "H"),
            ("dpadright", "Right"),
            ("dpadup", "Up"),
            ("dpaddown", "Down"),
            ("dpadleft", "Left"),
            ("view", "Tab"),
        ]
    };
    let mut slots: Vec<(&str, Option<String>)> = default_slots
        .iter()
        .map(|&(k, v)| (k, Some(v.to_owned())))
        .collect();

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(raw) = fs::read_to_string(layout.home.join("launcher-config.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.trim_start_matches('\u{feff}'))
    {
        if let Some(b) = val
            .get("paths")
            .and_then(|p| p.get("bindings"))
            .or_else(|| val.get("bindings"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            candidates.push(PathBuf::from(b));
        }
        if let Some(gd) = val
            .get("paths")
            .and_then(|p| p.get("gameDir"))
            .or_else(|| val.get("gameDir"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            candidates.push(PathBuf::from(gd).join("bindings.ini"));
        }
    }
    candidates.push(layout.home.join("bindings.ini"));
    if let Some(path) = candidates.into_iter().find(|p| p.is_file())
        && let Ok(text) = fs::read_to_string(&path)
    {
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let key_low = k.trim().to_ascii_lowercase();
            let norm_slot = match key_low.as_str() {
                "a" => "a",
                "b" => "b",
                "x" => "x",
                "y" => "y",
                "lb" | "leftshoulder" => "lb",
                "rb" | "rightshoulder" => "rb",
                "lt" | "lefttrigger" => "lt",
                "rt" | "righttrigger" => "rt",
                "ls" | "leftstick" => "ls",
                "rs" | "rightstick" => "rs",
                "view" | "back" => "view",
                "dpadup" | "up" => "dpadup",
                "dpaddown" | "down" => "dpaddown",
                "dpadleft" | "left" => "dpadleft",
                "dpadright" | "right" => "dpadright",
                _ => continue,
            };
            let first = v.split(',').find_map(canonical_prompt_key_name);
            for (slot_k, slot_v) in &mut slots {
                if *slot_k == norm_slot {
                    *slot_v = first;
                    break;
                }
            }
        }
    }
    let mut out = Vec::new();
    for (_, val) in slots {
        if let Some(name) = val
            && !out.iter().any(|e: &String| e.eq_ignore_ascii_case(&name))
        {
            out.push(name);
        }
    }
    out
}

fn validate_native_prompt_keybind(val: &str, allowed: &[String]) -> Result<(), String> {
    if val.eq_ignore_ascii_case("None") {
        return Ok(());
    }
    let parts: Vec<&str> = val.split('+').map(str::trim).filter(|s| !s.is_empty()).collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err(format!(
            "Invalid prompt bind '{val}'. Use a single key or 2-key combo from your bindings.ini keycaps: {}",
            allowed.join(", ")
        ));
    }
    if parts.len() == 2 && parts[0].eq_ignore_ascii_case(parts[1]) {
        return Err("Modifier and key must be two different keys.".to_owned());
    }
    for part in parts {
        let ok = canonical_prompt_key_name(part)
            .is_some_and(|c| allowed.iter().any(|a| a.eq_ignore_ascii_case(&c)));
        if !ok {
            return Err(format!(
                "'{part}' has no native in-game keycap icon in bindings.ini. Use one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn read_visf_keybinds(layout: &Layout) -> VisfKeybinds {
    let path = layout.intimacy_keys_ini();
    let prompt_keys = read_native_prompt_keys(layout);
    let default_preset = if is_vodka_layout(layout) { "vodka_safe" } else { "default" };
    let Ok(text) = fs::read_to_string(&path) else {
        return VisfKeybinds {
            preset: default_preset.to_owned(),
            pad_preset: "standard".to_owned(),
            controller_swap_modifiers: false,
            keys: visf_preset_keys(default_preset),
            pad: visf_pad_defaults(false),
            ini_path: path.display().to_string(),
            prompt_keys,
        };
    };

    let mut preset_hint = "default".to_owned();
    let mut swap = false;
    let mut overrides: Vec<(String, String)> = Vec::new();
    let mut pad_overrides: Vec<(String, String)> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let k_low = k.trim().to_ascii_lowercase();
        let v_trim = v.trim();
        if k_low == "preset" {
            preset_hint = v_trim.to_ascii_lowercase();
        } else if k_low == "controller_swap_modifiers" {
            swap = v_trim == "1" || v_trim.eq_ignore_ascii_case("true") || v_trim.eq_ignore_ascii_case("on");
        } else if VISF_PAD_KEYS.contains(&k_low.as_str()) {
            let val = if v_trim.is_empty() || v_trim == "0" || v_trim.eq_ignore_ascii_case("none") {
                "None".to_owned()
            } else {
                v_trim.to_owned()
            };
            pad_overrides.push((k_low, val));
        } else if VISF_ACTION_KEYS.contains(&k_low.as_str()) {
            let val = if v_trim.is_empty() || v_trim == "0" || v_trim.eq_ignore_ascii_case("none") {
                "None".to_owned()
            } else {
                v_trim.to_owned()
            };
            overrides.push((k_low, val));
        }
    }

    let mut keys = visf_preset_keys(&preset_hint);
    for (k, v) in overrides {
        keys.insert(k, v);
    }
    let mut pad = visf_pad_defaults(swap);
    for (k, v) in pad_overrides {
        pad.insert(k, v);
    }
    let preset = detect_visf_preset(&keys).to_owned();
    let pad_preset = detect_visf_pad_preset(&pad).to_owned();
    if pad_preset == "swapped" {
        swap = true;
    } else if pad_preset == "standard" {
        swap = false;
    }
    VisfKeybinds {
        preset,
        pad_preset,
        controller_swap_modifiers: swap,
        keys,
        pad,
        ini_path: path.display().to_string(),
        prompt_keys,
    }
}

fn write_visf_keybinds(path: &Path, kb: &VisfKeybinds) -> Result<(), String> {
    let mut s = String::from(
        "; VISF (VI Sex Framework) Keybinds (Keyboard + Mouse + Controller) — edit here, in Pause Menu > Mod Settings > Intimacy, or in BBC Mod Manager.\r\n\
         ; Changes hot-reload automatically in-game (~1.5s).\r\n\
         ; Keyboard & Mouse names: F1..F12, Backspace, Tab, Enter, Space, Insert, Delete, Home, End, PageUp, PageDown,\r\n\
         ; Left, Right, Up, Down, A..Z, 0..9, Numpad0..Numpad9, NumpadDiv, NumpadMul, NumpadAdd, NumpadSub,\r\n\
         ; LeftBracket, RightBracket, Plus, Minus, Semicolon, Quote, Comma, Period, Slash, Backslash, Tilde,\r\n\
         ; Shift, Ctrl, Alt, LMB, RMB, MMB, Mouse4, Mouse5, WheelUp, WheelDown, None.\r\n\
         ; KB+M combos use '+' (e.g. spend_time = Ctrl+E, send_home = Ctrl+R, next_stage = Alt+WheelUp). Comma separates 2 alternates.\r\n\
         ; Controller names: A, B, X, Y, LB, RB, LT, RT, L3, R3, DpadUp, DpadDown, DpadLeft, DpadRight, Start, Back, None.\r\n\
         ; Combos use '+' (e.g. pad_end_scene = LB+B). PlayStation names (L1/R1/L2/R2/Cross/Circle/Square/Triangle) also parse.\r\n\r\n",
    );
    let preset = detect_visf_preset(&kb.keys);
    s.push_str(&format!("preset = {preset}\r\n"));
    s.push_str(&format!(
        "controller_swap_modifiers = {}\r\n\r\n",
        u8::from(kb.controller_swap_modifiers)
    ));
    for &k in VISF_ACTION_KEYS {
        let v = kb.keys.get(k).map(String::as_str).unwrap_or("None");
        s.push_str(&format!("{k} = {v}\r\n"));
    }
    s.push_str("\r\n; Controller bindings\r\n");
    for &k in VISF_PAD_KEYS {
        let v = kb.pad.get(k).map(String::as_str).unwrap_or("None");
        s.push_str(&format!("{k} = {v}\r\n"));
    }
    let tmp = temp_sibling(path, ".bbc-tmp");
    fs::write(&tmp, s).map_err(|e| format!("Could not write intimacy-keys.ini: {e}"))?;
    rename_with_retry(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Could not write intimacy-keys.ini: {e}")
    })
}

/// Streaming scan for the compiled-in `bbc-mods` marker (`BBC_PAUSE_ENTRIES`) inside an `.exe`.
/// Returns `true` for ANY older legacy/custom modded `larp.exe` and `false` for stock `larp.exe`.
fn exe_has_compiled_in_mods(path: &Path) -> bool {
    const MARKER: &[u8] = b"BBC_PAUSE_ENTRIES";
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut buf = vec![0u8; 256 * 1024 + MARKER.len()];
    let mut carry = 0usize;
    loop {
        let n = match f.read(&mut buf[carry..]) {
            Ok(0) => return false,
            Ok(n) => n,
            Err(_) => return false,
        };
        let end = carry + n;
        if buf[..end].windows(MARKER.len()).any(|w| w == MARKER) {
            return true;
        }
        carry = (MARKER.len() - 1).min(end);
        buf.copy_within(end - carry..end, 0);
    }
}

fn cached_exe_has_compiled_in_mods(app: &App, path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return exe_has_compiled_in_mods(path);
    };
    let size = meta.len();
    {
        let cache = app.compiled_mods.lock().unwrap();
        if let Some((s, m, v)) = cache.get(path)
            && *s == size
            && *m == modified
        {
            return *v;
        }
    }
    let val = exe_has_compiled_in_mods(path);
    app.compiled_mods.lock().unwrap().insert(path.to_path_buf(), (size, modified, val));
    val
}

/// Checks whether `exe_hash` belongs to ANY known modded `larp.exe` in `catalog`.
fn is_known_modded_exe(cat: &Catalog, hash: &str) -> bool {
    let cur = cat.package.iter().chain(cat.builds.iter().map(|b| &b.package));
    if cur.into_iter().any(|p| p.exe_sha256.eq_ignore_ascii_case(hash)) {
        return true;
    }
    cat.previous
        .iter()
        .chain(cat.builds.iter().flat_map(|b| b.previous.iter()))
        .any(|k| k.exe_sha256.eq_ignore_ascii_case(hash))
}

/// All bundled VISF `.panim` animation packs expected in `<home>\mods\intimacy\packs\`.
const BUNDLED_INTIMACY_PACKS: &[&str] = &[
    "mandy_bedroom_core",
    "billyy_extended",
    "crib_bed_extra",
    "crib_couch",
    "crib_chair",
    "crib_table",
    "public_wall",
    "car_front",
    "car_rear",
    "lucia_femdom_riding",
    "lucia_furniture_pleasure",
    "lucia_pleasure_bed",
    "lucia_table_pleasure",
    "lucia_wall_pleasure",
];

/// Verifies that all bundled VISF `.panim` animation packs are actually extracted in `<home>\mods\intimacy\packs\`.
fn intimacy_packs_present(layout: &Layout) -> bool {
    let packs_root = layout.home.join("mods").join("intimacy").join("packs");
    BUNDLED_INTIMACY_PACKS
        .iter()
        .all(|pack| packs_root.join(pack).join("pack.json").is_file())
}

fn detect_install(app: &App, layout: &Layout, cat: &Catalog) -> (Option<String>, Option<&'static str>, bool) {
    // 1) Universal DLL mod loader (`bin\xinput1_4.dll` + `bin\bbc_mods.dll`): survives every LARP update!
    let loader = layout.loader_dll();
    let payload = layout.payload_dll();
    if loader.is_file() && payload.is_file() {
        let lh = file_hash(app, &loader);
        let ph = file_hash(app, &payload);
        let packs_ok = !cat.mods.iter().any(|m| m.id == "intimacy") || intimacy_packs_present(layout);
        if let (Some(u), Some(lh), Some(ph)) = (&cat.universal, lh.as_deref(), ph.as_deref()) {
            let plugins_ok = u.plugins.iter().all(|(rel, want)| {
                let p = layout.dir.join(rel);
                file_hash(app, &p).is_some_and(|got| got.eq_ignore_ascii_case(want))
            });
            if u.loader_sha256.eq_ignore_ascii_case(lh) && u.payload_sha256.eq_ignore_ascii_case(ph) && plugins_ok {
                if packs_ok {
                    return (Some(cat.version.clone()), Some("universal"), true);
                }
                return (Some(format!("{} (missing animation packs)", cat.version)), Some("universal"), false);
            }
            if let Some(prev) = u.previous.iter().find(|k| k.exe_sha256.eq_ignore_ascii_case(ph)) {
                return (Some(prev.version.clone()), Some("universal"), false);
            }
            return (Some("outdated".into()), Some("universal"), false);
        }
        // Built-in catalog (before online fetch): still verify bundled plugin DLLs & VISF packs exist on disk!
        let bundled_plugins_present = [
            "mods/custom_radio.dll",
            "mods/chainsaw.dll",
            "mods/vi_body.dll",
            "mods/car_wardrobe.dll",
            "mods/lucia_emotes.dll",
            "mods/salon_plus.dll",
        ]
            .iter()
            .all(|rel| layout.dir.join(rel).is_file());
        if !bundled_plugins_present {
            return (Some("outdated".into()), Some("universal"), false);
        }
        if !packs_ok {
            return (Some(format!("{} (missing animation packs)", cat.version)), Some("universal"), false);
        }
        return (Some(cat.version.clone()), Some("universal"), true);
    }

    // 2) Legacy rebuilt `larp.exe` — scoped strictly to THIS folder's launcher version (fixes Bug #2 & #3!).
    let Some(h) = file_hash(app, &layout.exe) else {
        return (None, None, false);
    };
    let line = build_line(layout);
    if let Some(v) = larp_version(&line) {
        if let Some(b) = larp_build(cat, v) {
            if b.package.exe_sha256.eq_ignore_ascii_case(&h) {
                return (Some(cat.version.clone()), Some("legacy"), cat.universal.is_none());
            }
            if let Some(k) = b.previous.iter().find(|k| k.exe_sha256.eq_ignore_ascii_case(&h)) {
                return (Some(k.version.clone()), Some("legacy"), false);
            }
        }
        // Recognize an exe from a different LARP version as legacy but NOT up_to_date.
        if is_known_modded_exe(cat, &h) {
            return (Some("mismatch".into()), Some("legacy"), false);
        }
        return (None, None, false);
    }

    if let Some(pkg) = &cat.package
        && pkg.exe_sha256.eq_ignore_ascii_case(&h)
    {
        return (Some(cat.version.clone()), Some("legacy"), cat.universal.is_none());
    }
    if let Some(k) = cat.previous.iter().find(|k| k.exe_sha256.eq_ignore_ascii_case(&h)) {
        return (Some(k.version.clone()), Some("legacy"), false);
    }
    (None, None, false)
}

fn larp_update_for(layout: &Layout, rel: &LarpRelease) -> Option<LarpUpdateInfo> {
    if is_vodka_layout(layout) {
        return None;
    }
    let line = build_line(layout);
    let cur = larp_version(&line)?;
    let lat = parse_version(&rel.version)?;
    let amd = line.to_ascii_lowercase().contains("amd");
    let asset = if amd { rel.amd_asset.as_ref() } else { rel.nvidia_asset.as_ref() };
    Some(LarpUpdateInfo {
        current: format!("{}.{}.{}", cur.0, cur.1, cur.2),
        latest: rel.version.clone(),
        // Also offer a 1-click repair if a Linux/Proton build was mistakenly extracted on Windows.
        available: lat > cur || is_non_windows_label(&line),
        asset_name: asset.map(|a| a.name.clone()),
        asset_size: asset.map_or(0, |a| a.size),
        html_url: rel.html_url.clone(),
    })
}

fn read_game_dir_txt(layout: &Layout) -> Option<PathBuf> {
    for cand in [layout.home.join("game-dir.txt"), layout.dir.join("game-dir.txt")] {
        if let Ok(text) = fs::read_to_string(&cand) {
            if let Some(line) = text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#')) {
                let p = PathBuf::from(line.trim_matches('"'));
                if mandy_areola_patcher::resolve_ttpf(&p).is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn read_vodka_game_dir(layout: &Layout) -> Option<PathBuf> {
    let raw = fs::read_to_string(layout.home.join("launcher-config.json")).ok()?;
    let trimmed = raw.trim_start_matches('\u{feff}');
    let val: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let gd = val
        .get("paths")
        .and_then(|p| p.get("gameDir"))
        .or_else(|| val.get("gameDir"))
        .and_then(|v| v.as_str())?
        .trim();
    if gd.is_empty() {
        return None;
    }
    let p = PathBuf::from(gd);
    mandy_areola_patcher::resolve_ttpf(&p).is_file().then_some(p)
}

fn resolve_game_dir(config: &Config, layout: Option<&Layout>) -> Option<PathBuf> {
    if let Some(p) = config.game_dir.as_ref()
        && mandy_areola_patcher::resolve_ttpf(p).is_file()
    {
        return Some(p.clone());
    }
    if let Some(l) = layout {
        if let Some(p) = read_game_dir_txt(l) {
            return Some(p);
        }
        if let Some(p) = read_vodka_game_dir(l) {
            return Some(p);
        }
    }
    config.game_dir.clone()
}

fn inspect_mandy_patch(app: &App, config: &Config, layout: Option<&Layout>) -> MandyPatchInfo {
    let Some(game_dir) = resolve_game_dir(config, layout) else {
        return MandyPatchInfo {
            state: "not_set",
            game_dir: None,
            ttpf_path: None,
            backup: false,
            detail: "Pick your the Xbox title game folder (containing data\\ttdb\\peds\\ttdb_peds_1_3.ttpf) to apply Mandy's areola texture patch.".into(),
        };
    };
    let ttpf = mandy_areola_patcher::resolve_ttpf(&game_dir);
    let backup = mandy_areola_patcher::backup_path_for(&ttpf).is_file();
    if let Ok(meta) = fs::metadata(&ttpf)
        && let Ok(modified) = meta.modified()
    {
        let len = meta.len();
        if let Some((cp, clen, cmod, cbak, info)) = app.mandy_patch.lock().unwrap().as_ref()
            && *cp == ttpf
            && *clen == len
            && *cmod == modified
            && *cbak == backup
        {
            return info.clone();
        }
        let ins = mandy_areola_patcher::inspect(&game_dir);
        let state = match ins.state {
            mandy_areola_patcher::PatchState::NotFound => "not_found",
            mandy_areola_patcher::PatchState::Stock => "stock",
            mandy_areola_patcher::PatchState::Patched => "patched",
            mandy_areola_patcher::PatchState::Unknown => "unknown",
        };
        let info = MandyPatchInfo {
            state,
            game_dir: Some(game_dir.display().to_string()),
            ttpf_path: Some(ins.ttpf_path.display().to_string()),
            backup: ins.backup_exists,
            detail: ins.detail,
        };
        *app.mandy_patch.lock().unwrap() = Some((ttpf, len, modified, backup, info.clone()));
        return info;
    }
    MandyPatchInfo {
        state: "not_found",
        game_dir: Some(game_dir.display().to_string()),
        ttpf_path: Some(ttpf.display().to_string()),
        backup,
        detail: "data\\ttdb\\peds\\ttdb_peds_1_3.ttpf was not found in that folder.".into(),
    }
}

fn inspect_pester_patch(app: &App, config: &Config, layout: Option<&Layout>) -> MandyPatchInfo {
    let Some(game_dir) = resolve_game_dir(config, layout) else {
        return MandyPatchInfo {
            state: "not_set",
            game_dir: None,
            ttpf_path: None,
            backup: false,
            detail: "Pick your the Xbox title game folder (containing data\\ttdb\\ui\\ttdb_ui.ttpf) to install Pester's 50 AI profile portraits and custom Pester & Fappages phone icons.".into(),
        };
    };
    let ttpf = pester_ui_patcher::resolve_ttpf(&game_dir);
    let backup = pester_ui_patcher::backup_path_for(&ttpf).is_file();
    if let Ok(meta) = fs::metadata(&ttpf)
        && let Ok(modified) = meta.modified()
    {
        let len = meta.len();
        if let Some((cp, clen, cmod, cbak, info)) = app.pester_patch.lock().unwrap().as_ref()
            && *cp == ttpf
            && *clen == len
            && *cmod == modified
            && *cbak == backup
        {
            return info.clone();
        }
        let ins = pester_ui_patcher::inspect(&game_dir);
        let state = match ins.state {
            pester_ui_patcher::PatchState::NotFound => "not_found",
            pester_ui_patcher::PatchState::Stock => "stock",
            pester_ui_patcher::PatchState::Patched => "patched",
            pester_ui_patcher::PatchState::Unknown => "unknown",
        };
        let info = MandyPatchInfo {
            state,
            game_dir: Some(game_dir.display().to_string()),
            ttpf_path: Some(ins.ttpf_path.display().to_string()),
            backup: ins.backup_exists,
            detail: ins.detail,
        };
        *app.pester_patch.lock().unwrap() = Some((ttpf, len, modified, backup, info.clone()));
        return info;
    }
    MandyPatchInfo {
        state: "not_found",
        game_dir: Some(game_dir.display().to_string()),
        ttpf_path: Some(ttpf.display().to_string()),
        backup,
        detail: "data\\ttdb\\ui\\ttdb_ui.ttpf was not found in that folder.".into(),
    }
}

fn is_ignored_scan_dir(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "official"
            | "bbc-backup"
            | ".git"
            | "target"
            | "node_modules"
            | "src"
            | "backups"
            | "kept-builds"
            | "cache"
            | "vodka-cache"
            | "downloads"
            | "notes"
            | "council"
            | "tools"
    )
}

const MAX_DETECTED_PER_FAMILY: usize = 6;

fn family_count(out: &[DetectedLauncher], family: &str) -> usize {
    out.iter().filter(|d| d.family == family).count()
}

fn push_detected_launcher(
    out: &mut Vec<DetectedLauncher>,
    seen: &mut std::collections::HashSet<String>,
    candidate: &Path,
    active_root: Option<&Path>,
    force_keep: bool,
) {
    let Some(layout) = find_layout(candidate) else { return };
    let key = layout.home.to_string_lossy().to_ascii_lowercase();
    if !seen.insert(key) {
        return;
    }
    let active = active_root.is_some_and(|a| a.to_string_lossy().eq_ignore_ascii_case(&layout.home.to_string_lossy()));
    let (family, label) = if is_vodka_layout(&layout) {
        let lbl = match vodka_version(&layout) {
            Some((a, b, c)) => format!("VODKA v{a}.{b}.{c}"),
            None => "VODKA".into(),
        };
        ("VODKA".to_owned(), lbl)
    } else {
        let line = build_line(&layout);
        let lbl = match larp_version(&line).or_else(|| version_in(&line)) {
            Some((a, b, c)) => format!("LARP v{a}.{b}.{c}"),
            None => "LARP".into(),
        };
        ("LARP".to_owned(), lbl)
    };
    if !force_keep && !active && family_count(out, &family) >= MAX_DETECTED_PER_FAMILY {
        return;
    }
    let base_name = layout
        .home
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| layout.home.display().to_string());
    let folder_name = if base_name.eq_ignore_ascii_case("larp")
        && let Some(parent) = layout.home.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned())
    {
        format!("{parent}\\{base_name}")
    } else {
        base_name
    };
    out.push(DetectedLauncher {
        family,
        label,
        folder_name,
        path: layout.home.display().to_string(),
        active,
    });
}

fn scan_dir_for_launchers(
    out: &mut Vec<DetectedLauncher>,
    seen: &mut std::collections::HashSet<String>,
    base: &Path,
    depth: u8,
    active_root: Option<&Path>,
) {
    if !base.is_dir() {
        return;
    }
    if family_count(out, "LARP") >= MAX_DETECTED_PER_FAMILY
        && family_count(out, "VODKA") >= MAX_DETECTED_PER_FAMILY
    {
        return;
    }
    if find_layout(base).is_some() {
        push_detected_launcher(out, seen, base, active_root, false);
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(rd) = fs::read_dir(base) else { return };
    let mut dirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.') && !is_ignored_scan_dir(n))
        })
        .collect();
    dirs.sort();
    for d in dirs {
        if family_count(out, "LARP") >= MAX_DETECTED_PER_FAMILY
            && family_count(out, "VODKA") >= MAX_DETECTED_PER_FAMILY
        {
            break;
        }
        if find_layout(&d).is_some() {
            push_detected_launcher(out, seen, &d, active_root, false);
        } else if depth > 1 {
            scan_dir_for_launchers(out, seen, &d, depth - 1, active_root);
        }
    }
}

fn discover_launchers(config: &Config) -> Vec<DetectedLauncher> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let active_root = config.root.as_deref();

    for saved in [config.root.as_deref(), config.larp_root.as_deref(), config.vodka_root.as_deref()]
        .into_iter()
        .flatten()
    {
        push_detected_launcher(&mut out, &mut seen, saved, active_root, true);
    }

    // Scan sibling & nearby parent directories of the currently configured root and of the manager exe.
    let mut scan_bases: Vec<(PathBuf, u8)> = Vec::new();
    if let Some(r) = config.root.as_deref() {
        if let Some(p1) = r.parent() {
            scan_bases.push((p1.to_path_buf(), 2));
            if let Some(p2) = p1.parent() {
                scan_bases.push((p2.to_path_buf(), 2));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        scan_bases.push((dir.to_path_buf(), 2));
        if let Some(p1) = dir.parent() {
            scan_bases.push((p1.to_path_buf(), 2));
        }
    }
    if let Some(profile) = std::env::var_os("USERPROFILE").map(PathBuf::from) {
        for sub in ["Desktop", "Downloads", "Documents"] {
            scan_bases.push((profile.join(sub), 2));
        }
    }
    scan_bases.push((PathBuf::from("C:\\Games"), 2));

    for (base, depth) in scan_bases {
        scan_dir_for_launchers(&mut out, &mut seen, &base, depth, active_root);
    }
    out
}

fn remember_family_root(c: &mut Config, root: &Path) {
    if let Some(l) = find_layout(root) {
        if is_vodka_layout(&l) {
            c.vodka_root = Some(l.home);
        } else {
            c.larp_root = Some(l.home);
        }
    }
}

fn status(app: &App) -> Status {
    let config = app.config.lock().unwrap().clone();
    let (catalog, source) = app.catalog.lock().unwrap().clone();
    let larp_rel = app.larp_release.lock().unwrap().clone();
    let layout = config.root.as_deref().and_then(find_layout);
    let mandy_patch = inspect_mandy_patch(app, &config, layout.as_ref());
    let pester_patch = inspect_pester_patch(app, &config, layout.as_ref());
    let root = layout.as_ref().map(|l| l.home.clone());
    let exe = layout.as_ref().map(|l| l.exe.clone());
    let legacy_compiled_exe = layout.as_ref().is_some_and(|l| {
        cached_exe_has_compiled_in_mods(app, &l.exe)
            || file_hash(app, &l.exe).is_some_and(|h| is_known_modded_exe(&catalog, &h))
    });
    let (installed, install_mode, mut up_to_date) = layout
        .as_ref()
        .map(|l| detect_install(app, l, &catalog))
        .unwrap_or((None, None, false));
    if legacy_compiled_exe && install_mode == Some("universal") {
        up_to_date = false;
    }
    let exe_name = exe.as_ref().and_then(|e| e.file_name()).map(|n| n.to_string_lossy().into_owned());
    let running = exe_name.as_deref().is_some_and(process_running);
    let scripts = layout.as_ref().map(scripts_of).unwrap_or_default();
    let is_vodka = layout.as_ref().is_some_and(is_vodka_layout);
    let start = config
        .start
        .as_ref()
        .filter(|p| p.is_file())
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .or_else(|| {
            if is_vodka {
                scripts.iter().find(|n| n.eq_ignore_ascii_case(VODKA_LAUNCHER_EXE)).cloned()
            } else {
                None
            }
        })
        .or_else(|| scripts.iter().find(|n| n.eq_ignore_ascii_case("start.cmd")).cloned())
        .or_else(|| scripts.iter().find(|n| n.eq_ignore_ascii_case("series-x.cmd")).cloned())
        .or_else(|| scripts.iter().find(|n| n.eq_ignore_ascii_case(VODKA_LAUNCHER_EXE)).cloned())
        .or_else(|| scripts.first().cloned());
    let larp_update = layout.as_ref().and_then(|l| larp_rel.as_ref().and_then(|r| larp_update_for(l, r)));
    let has_backup = root.as_ref().is_some_and(|r| r.join(BACKUP_DIR).join(BACKUP_LIST).is_file())
        || install_mode == Some("universal");
    let manager_update_available = catalog.manager.as_ref().is_some_and(|m| {
        parse_version(&m.version).zip(parse_version(env!("CARGO_PKG_VERSION"))).is_some_and(|(new, cur)| new > cur)
    });
    Status {
        root: root.as_ref().map(|r| r.display().to_string()),
        exe_name,
        scripts,
        start,
        installed,
        install_mode,
        up_to_date,
        backup: has_backup,
        running,
        switches: layout.as_ref().map(|l| read_switches(&l.ini())).unwrap_or_default(),
        ini: layout.as_ref().map(|l| l.ini().display().to_string()),
        launcher: layout.as_ref().map(|l| check_launcher(l, &catalog)),
        larp_update,
        auto_update_mods: config.auto_update_mods,
        manager_version: env!("CARGO_PKG_VERSION"),
        manager_update_available,
        legacy_compiled_exe,
        mandy_patch,
        pester_patch,
        detected_launchers: discover_launchers(&config),
        visf_keybinds: layout.as_ref().map(read_visf_keybinds),
        catalog,
        catalog_source: source,
    }
}

fn layout_or_err(app: &App) -> Result<Layout, String> {
    app.config
        .lock()
        .unwrap()
        .root
        .as_deref()
        .and_then(find_layout)
        .ok_or_else(|| "Pick your launcher folder first.".to_owned())
}

fn scripts_of(l: &Layout) -> Vec<String> {
    let mut v = start_scripts(&l.home);
    if l.dir != l.home {
        for n in start_scripts(&l.dir) {
            if !v.contains(&n) {
                v.push(n);
            }
        }
    }
    v
}

fn script_path(l: &Layout, name: &str) -> PathBuf {
    let here = l.home.join(name);
    if here.is_file() { here } else { l.dir.join(name) }
}

// ---------------------------------------------------------------------------------------------
// Downloads (BBC Mods releases + official upstream LARP releases)

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(60))
        .user_agent("bbc-mod-manager")
        .build()
}

fn allowed_mod_download(url: &str) -> bool {
    url.starts_with(&format!("https://github.com/{OWNER}/{REPO}/releases/download/"))
        || url.starts_with(&format!("https://github.com/{OWNER}/{REPO}/releases/latest/download/"))
}

fn allowed_larp_download(url: &str) -> bool {
    url.starts_with(&format!("https://github.com/{LARP_OWNER}/{LARP_REPO}/releases/download/"))
}

/// Fetches the newest catalog WITHOUT hitting GitHub's 60 req/hr REST API rate limit first:
/// tries `releases/latest/download/catalog.json` directly, falling back to the REST API if needed.
fn fetch_catalog() -> Result<(Catalog, HashMap<String, String>), String> {
    let direct_url = format!("https://github.com/{OWNER}/{REPO}/releases/latest/download/{CATALOG_ASSET}");
    if let Ok(resp) = agent().get(&direct_url).call() {
        let base_dl = format!("https://github.com/{OWNER}/{REPO}/releases/latest/download/");
        if let Ok(text) = resp.into_string()
            && let Ok(cat) = serde_json::from_str::<Catalog>(&text)
        {
            let mut assets = HashMap::new();
            if let Some(m) = &cat.manager {
                assets.insert(m.file.clone(), format!("{base_dl}{}", m.file));
            }
            if let Some(u) = &cat.universal {
                assets.insert(u.file.clone(), format!("{base_dl}{}", u.file));
            }
            if let Some(p) = &cat.package {
                assets.insert(p.file.clone(), format!("{base_dl}{}", p.file));
            }
            for b in &cat.builds {
                assets.insert(b.package.file.clone(), format!("{base_dl}{}", b.package.file));
            }
            return Ok((cat, assets));
        }
    }

    let url = format!("https://api.github.com/repos/{OWNER}/{REPO}/releases?per_page=15");
    let releases: serde_json::Value = agent()
        .get(&url)
        .set("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("Could not reach GitHub: {e}"))?
        .into_json()
        .map_err(|e| format!("GitHub sent something unexpected: {e}"))?;
    for rel in releases.as_array().into_iter().flatten() {
        if rel["draft"].as_bool() == Some(true) || rel["prerelease"].as_bool() == Some(true) {
            continue;
        }
        let assets: HashMap<String, String> = rel["assets"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|a| Some((a["name"].as_str()?.to_owned(), a["browser_download_url"].as_str()?.to_owned())))
            .filter(|(_, u)| allowed_mod_download(u))
            .collect();
        let Some(cat_url) = assets.get(CATALOG_ASSET) else { continue };
        let text = agent()
            .get(cat_url)
            .call()
            .map_err(|e| format!("Could not download the mod list: {e}"))?
            .into_string()
            .map_err(|e| format!("Could not download the mod list: {e}"))?;
        let cat: Catalog = serde_json::from_str(&text).map_err(|e| format!("The mod list is damaged: {e}"))?;
        return Ok((cat, assets));
    }
    Err("No release with a mod list was found yet.".into())
}

/// Returns true when a release tag or asset filename targets a non-Windows OS
/// (e.g. `v1.3.0-linux`, `larp-v1.3.0-linux-linux-FULL.zip`, Proton/SteamOS/macOS builds).
fn is_non_windows_label(s: &str) -> bool {
    let lc = s.to_ascii_lowercase();
    ["linux", "proton", "steamos", "steamdeck", "macos", "darwin", "osx"]
        .iter()
        .any(|tok| lc.contains(tok))
}

/// Picks the newest stable **Windows** release from GitHub's `/releases` list, ignoring drafts,
/// prereleases, non-Windows-only tags (`v1.3.0-linux`), and non-Windows/Intel-Arc assets while
/// supporting combined multi-platform releases (e.g. `LarpCity v1.3.0 - NVIDIA, AMD and Linux`).
fn pick_latest_windows_larp(releases: &[serde_json::Value]) -> Result<LarpRelease, String> {
    let mut best: Option<((u32, u32, u32), LarpRelease)> = None;

    for rel in releases {
        if rel["draft"].as_bool().unwrap_or(false) || rel["prerelease"].as_bool().unwrap_or(false) {
            continue;
        }
        let Some(tag) = rel["tag_name"].as_str() else { continue };
        if is_non_windows_label(tag) {
            continue;
        }
        let Some(v) = parse_version(tag) else { continue };
        let version = format!("{}.{}.{}", v.0, v.1, v.2);
        let html_url = rel["html_url"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("https://github.com/{LARP_OWNER}/{LARP_REPO}/releases/tag/{tag}"));

        let mut nvidia_asset: Option<LarpAsset> = None;
        let mut amd_asset: Option<LarpAsset> = None;
        let mut fallback_zip: Option<LarpAsset> = None;

        for a in rel["assets"].as_array().into_iter().flatten() {
            let Some(name) = a["name"].as_str() else { continue };
            let Some(dl) = a["browser_download_url"].as_str() else { continue };
            let lc = name.to_ascii_lowercase();
            if !lc.ends_with(".zip")
                || !allowed_larp_download(dl)
                || is_non_windows_label(&lc)
                || lc.contains("-arc-")
                || lc.contains("_arc_")
            {
                continue;
            }
            let size = a["size"].as_u64().unwrap_or(0);
            let sha256 = a["digest"]
                .as_str()
                .and_then(|d| d.strip_prefix("sha256:"))
                .map(str::to_owned);
            let asset = LarpAsset { name: name.to_owned(), url: dl.to_owned(), size, sha256 };
            let rank = |n: &str| -> u8 {
                let l = n.to_ascii_lowercase();
                (if l.contains("windows") || l.contains("win64") { 2 } else { 0 })
                    + (if l.contains("full") { 1 } else { 0 })
            };
            if lc.contains("amd") {
                if amd_asset.as_ref().is_none_or(|cur| rank(&asset.name) > rank(&cur.name)) {
                    amd_asset = Some(asset);
                }
            } else if lc.contains("nvidia") || lc.contains("windows") || lc.contains("full") {
                if nvidia_asset.as_ref().is_none_or(|cur| rank(&asset.name) > rank(&cur.name)) {
                    nvidia_asset = Some(asset);
                }
            } else if fallback_zip.is_none() {
                fallback_zip = Some(asset);
            }
        }
        if nvidia_asset.is_none() {
            nvidia_asset = fallback_zip;
        }
        if nvidia_asset.is_none() && amd_asset.is_none() {
            continue;
        }
        let candidate = LarpRelease { version, tag: tag.to_owned(), html_url, nvidia_asset, amd_asset };
        if best.as_ref().is_none_or(|(bv, _)| v > *bv) {
            best = Some((v, candidate));
        }
    }

    best.map(|(_, r)| r).ok_or_else(|| "No Windows LARP release found on larpcity/larp.".into())
}

/// Checks `https://github.com/larpcity/larp/releases` for the newest upstream **Windows** LARP release.
fn fetch_latest_larp() -> Result<LarpRelease, String> {
    let url = format!("https://api.github.com/repos/{LARP_OWNER}/{LARP_REPO}/releases?per_page=25");
    let rels: Vec<serde_json::Value> = agent()
        .get(&url)
        .set("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("Could not check LARP releases: {e}"))?
        .into_json()
        .map_err(|e| format!("Unexpected response from LARP GitHub: {e}"))?;
    pick_latest_windows_larp(&rels)
}

#[derive(Serialize, Clone)]
struct Progress {
    stage: String,
    done: u64,
    total: u64,
}

fn emit(handle: &AppHandle, stage: &str, done: u64, total: u64) {
    let _ = handle.emit("progress", Progress { stage: stage.into(), done, total });
}

fn download(
    handle: &AppHandle,
    stage: &str,
    url: &str,
    allow: fn(&str) -> bool,
    to: &Path,
    expect_size: u64,
) -> Result<(), String> {
    if !allow(url) {
        return Err("Refused a download from an untrusted URL.".into());
    }
    let resp = agent().get(url).call().map_err(|e| format!("Download failed: {e}"))?;
    let total = resp.header("Content-Length").and_then(|v| v.parse().ok()).unwrap_or(expect_size);
    let mut reader = resp.into_reader();
    let mut out = fs::File::create(to).map_err(|e| format!("Could not save the download: {e}"))?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("Download broke off: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| format!("Could not save the download: {e}"))?;
        done += n as u64;
        emit(handle, stage, done, total);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Install / restore / LARP update

#[derive(Serialize, Deserialize, Default)]
struct BackupList {
    replaced: Vec<String>,
    added: Vec<String>,
    /// Version from BUILD.txt at the time `bbc-backup` was created (prevents accidental downgrade!).
    #[serde(default)]
    launcher_version: Option<String>,
    /// SHA-256 of the backed-up stock launcher exe.
    #[serde(default)]
    launcher_exe_sha256: Option<String>,
}

fn safe_rel(name: &str) -> Option<PathBuf> {
    let p = Path::new(name);
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::Normal(s) => out.push(s),
            Component::CurDir => {}
            _ => return None,
        }
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

/// Installs either a **Universal DLL mod zip** (`bin/xinput1_4.dll` + `bin/bbc_mods.dll`, never
/// replacing `larp.exe`) OR a **Legacy launcher zip** (`bin/*.exe` + runtime files).
fn install_zip(
    progress: &dyn Fn(&str, u64, u64),
    layout: &Layout,
    cat: &Catalog,
    zip_path: &Path,
) -> Result<(), String> {
    let root = layout.home.as_path();
    let file = fs::File::open(zip_path).map_err(|e| format!("Could not open the package: {e}"))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("The package is not a valid zip: {e}"))?;

    let mut plan: Vec<(usize, PathBuf, bool)> = Vec::new();
    let mut has_exe = false;
    let mut has_loader_dll = false;
    let mut has_payload_dll = false;

    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(|e| format!("The package is damaged: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let rel = safe_rel(entry.name()).ok_or("The package holds a file outside its own folder: refused.")?;
        let mut parts = rel.components();
        let first = parts.next().map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase());
        let rest: PathBuf = parts.collect();
        if rest.as_os_str().is_empty() {
            // Allow standalone VI Body Preset Installer at the archive root without tracking in Restore.
            if first.as_deref() == Some("vi-body-preset-installer.exe") {
                plan.push((i, rel, false));
            }
            continue;
        }
        match first.as_deref() {
            Some("bin") => {
                let is_single = rest.components().count() == 1;
                let is_launcher = is_single && rest.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe"));
                if is_single && rest.file_name().is_some_and(|n| n.eq_ignore_ascii_case(LOADER_DLL)) {
                    has_loader_dll = true;
                }
                if is_single && rest.file_name().is_some_and(|n| n.eq_ignore_ascii_case(PAYLOAD_DLL)) {
                    has_payload_dll = true;
                }
                let dest = if is_launcher { layout.exe.clone() } else { layout.dir.join(&rest) };
                let rel_home = dest
                    .strip_prefix(root)
                    .map(Path::to_path_buf)
                    .map_err(|_| "The launcher is outside the picked folder.".to_owned())?;
                plan.push((i, rel_home, true));
                if is_launcher {
                    has_exe = true;
                }
            }
            Some("mods") => {
                let rest_s = rest.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
                if rest_s.starts_with("body_studio/") || rest_s.starts_with("lucia_emotes/") {
                    // Strictly additive for VI CBBE presets & Lucia Emotes custom solo .panim poses:
                    // never overwrite existing user presets/poses/config and never delete them on Restore.
                    if root.join(&rel).is_file() {
                        continue;
                    }
                    plan.push((i, rel, false));
                } else {
                    plan.push((i, rel, true));
                }
            }
            Some("custom-radios") => {
                // Never overwrite a player's existing stations.ini, and don't track custom-radios
                // in backup `added` so Restore never deletes user music or station tools.
                if rest.to_string_lossy().eq_ignore_ascii_case("stations.ini") && root.join(&rel).is_file() {
                    continue;
                }
                plan.push((i, rel, false));
            }
            _ => continue,
        }
    }

    let is_universal = has_loader_dll && has_payload_dll && !has_exe;
    if !is_universal && !has_exe {
        return Err("The package has neither universal mod DLLs (xinput1_4.dll + bbc_mods.dll) nor a launcher .exe in bin/.".into());
    }

    let backup = root.join(BACKUP_DIR);
    let list_path = backup.join(BACKUP_LIST);
    let mut list: BackupList =
        fs::read_to_string(&list_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    fs::create_dir_all(&backup).map_err(|e| format!("Could not make the backup folder: {e}"))?;

    // Automatic Legacy -> Universal migration:
    // If the player previously installed an older compiled-in modded `larp.exe` (via BBC Mod
    // Manager v0.1/v0.2/v0.4) and we have their clean stock `larp.exe` in `bbc-backup`,
    // automatically restore stock `larp.exe` before placing the universal DLLs so `xinput1_4.dll`
    // does NOT back off and skip loading `bbc_mods.dll` / `custom_radio.dll`!
    let cur_ver = version_in(&build_line(layout)).map(|(a, b, c)| format!("{a}.{b}.{c}"));
    if is_universal
        && (exe_has_compiled_in_mods(&layout.exe)
            || sha256_file(&layout.exe).is_ok_and(|h| is_known_modded_exe(cat, &h)))
        && let Ok(rel_exe) = layout.exe.strip_prefix(root)
    {
        let bak_exe = backup.join(rel_exe);
        let bak_ver = list.launcher_version.as_deref().and_then(parse_version);
        let cur_v = cur_ver.as_deref().and_then(parse_version);
        let version_ok = match (cur_v, bak_ver) {
            (Some(c), Some(b)) => c == b,
            _ => true,
        };
        if version_ok && bak_exe.is_file() && !exe_has_compiled_in_mods(&bak_exe) {
            progress("Restoring stock launcher for Universal mods", 0, plan.len() as u64);
            let tmp_exe = temp_sibling(&layout.exe, ".bbc-stock");
            if fs::copy(&bak_exe, &tmp_exe).is_ok() {
                if rename_with_retry(&tmp_exe, &layout.exe).is_ok() {
                    let key = rel_exe.to_string_lossy().replace('\\', "/");
                    list.replaced.retain(|k| !k.eq_ignore_ascii_case(&key));
                    list.launcher_version = None;
                    list.launcher_exe_sha256 = None;
                    let _ = fs::remove_file(&bak_exe);
                    let _ = fs::write(&list_path, serde_json::to_string_pretty(&list).unwrap_or_default());
                } else {
                    let _ = fs::remove_file(&tmp_exe);
                }
            }
        }
    }

    // Audit Bug #1 fix: if user updated LARP manually since an earlier legacy install, refresh the backup
    // to the new stock exe instead of clinging to an older LARP version's exe!
    if has_exe
        && let Ok(cur_exe_hash) = sha256_file(&layout.exe)
        && !is_known_modded_exe(cat, &cur_exe_hash)
        && list.launcher_exe_sha256.as_deref() != Some(cur_exe_hash.as_str())
    {
        if let Ok(rel_exe) = layout.exe.strip_prefix(root) {
            let b = backup.join(rel_exe);
            if let Some(d) = b.parent() {
                let _ = fs::create_dir_all(d);
            }
            let _ = fs::copy(&layout.exe, &b);
            let key = rel_exe.to_string_lossy().replace('\\', "/");
            if !list.replaced.contains(&key) {
                list.replaced.push(key);
            }
            list.launcher_version = cur_ver.clone();
            list.launcher_exe_sha256 = Some(cur_exe_hash);
            let _ = fs::write(&list_path, serde_json::to_string_pretty(&list).unwrap_or_default());
        }
    }

    let total = plan.len() as u64;
    let mut applied: Vec<PathBuf> = Vec::new();
    for (n, (i, rel, track_in_backup)) in plan.iter().enumerate() {
        progress("Installing", n as u64, total);
        let key = rel.to_string_lossy().replace('\\', "/");
        let dest = root.join(rel);
        let known = list.replaced.contains(&key) || list.added.contains(&key);
        if *track_in_backup && !known {
            if dest.is_file() {
                let b = backup.join(rel);
                if let Some(d) = b.parent() {
                    fs::create_dir_all(d).map_err(|e| format!("Backup failed: {e}"))?;
                }
                if !b.exists() {
                    fs::copy(&dest, &b).map_err(|e| format!("Backup of {key} failed: {e}"))?;
                }
                list.replaced.push(key.clone());
                if dest == layout.exe {
                    list.launcher_version = cur_ver.clone();
                    list.launcher_exe_sha256 = sha256_file(&dest).ok();
                }
            } else {
                list.added.push(key.clone());
            }
            fs::write(&list_path, serde_json::to_string_pretty(&list).unwrap_or_default())
                .map_err(|e| format!("Backup list not saved: {e}"))?;
        }
        if let Some(d) = dest.parent() {
            fs::create_dir_all(d).map_err(|e| format!("Could not make {}: {e}", d.display()))?;
        }
        let mut entry = zip.by_index(*i).map_err(|e| format!("The package is damaged: {e}"))?;
        let tmp = temp_sibling(&dest, ".bbc-new");
        {
            let mut out = fs::File::create(&tmp).map_err(|e| format!("Could not write {key}: {e}"))?;
            std::io::copy(&mut entry, &mut out).map_err(|e| format!("Could not write {key}: {e}"))?;
        }
        if let Err(e) = rename_with_retry(&tmp, &dest) {
            let _ = fs::remove_file(&tmp);
            // Roll back any files we already wrote in this install attempt.
            for prev_rel in &applied {
                let b = backup.join(prev_rel);
                let dst = root.join(prev_rel);
                if b.is_file() {
                    let _ = fs::copy(&b, &dst);
                } else {
                    let _ = fs::remove_file(&dst);
                }
            }
            return Err(format!("Could not replace {key} (is the game still open?): {e}"));
        }
        applied.push(rel.clone());
    }
    progress("Done", total, total);
    Ok(())
}

/// Restores the folder to unmodded state:
/// - Removes universal mod DLLs (`bin\xinput1_4.dll`, `bin\bbc_mods.dll`) if present.
/// - Restores any backed-up files from `bbc-backup`, refusing to silently downgrade `bin\larp.exe`
///   if the folder's `BUILD.txt` was updated to a newer LARP version since the backup was taken.
fn restore_backup(layout: &Layout) -> Result<(), String> {
    let root = layout.home.as_path();
    let backup = root.join(BACKUP_DIR);
    let mut removed_dlls = false;
    for dll in [
        layout.loader_dll(),
        layout.payload_dll(),
        layout.dir.join("mods").join("custom_radio.dll"),
        layout.dir.join("mods").join("chainsaw.dll"),
        layout.dir.join("mods").join("vi_body.dll"),
        layout.dir.join("mods").join("car_wardrobe.dll"),
        layout.dir.join("mods").join("lucia_emotes.dll"),
        layout.dir.join("mods").join("salon_plus.dll"),
    ] {
        if dll.is_file() {
            fs::remove_file(&dll).map_err(|e| format!("Could not remove {}: {e}", dll.display()))?;
            removed_dlls = true;
        }
    }

    let list_path = backup.join(BACKUP_LIST);
    let Some(list) = fs::read_to_string(&list_path).ok().and_then(|t| serde_json::from_str::<BackupList>(&t).ok()) else {
        if removed_dlls {
            return Ok(());
        }
        return Err("There is no backup to restore.".into());
    };

    // Guard against downgrading a newer LARP version with an old backup exe.
    let cur_ver = version_in(&build_line(layout));
    let bak_ver = list.launcher_version.as_deref().and_then(parse_version);
    let version_changed = matches!((cur_ver, bak_ver), (Some(c), Some(b)) if c != b);

    for key in &list.replaced {
        let rel = safe_rel(key).ok_or("The backup list is damaged.")?;
        let dst = root.join(&rel);
        if version_changed && dst == layout.exe {
            // Skip overwriting the newer LARP exe with an outdated backup!
            continue;
        }
        let src = backup.join(&rel);
        if src.is_file() {
            fs::copy(&src, &dst).map_err(|e| format!("Could not restore {key}: {e}"))?;
        }
    }
    for key in &list.added {
        if let Some(rel) = safe_rel(key) {
            let _ = fs::remove_file(root.join(rel));
        }
    }
    fs::remove_dir_all(&backup)
        .map_err(|e| format!("Restored, but the backup folder could not be removed: {e}"))?;
    Ok(())
}

/// Returns true for user data & mod files that MUST NEVER be overwritten when updating LARP in place.
fn is_preserved_on_larp_update(rel: &Path) -> bool {
    let s = rel.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    let first = s.split('/').next().unwrap_or("");
    matches!(
        first,
        "mods.ini"
            | "character-swap.ini"
            | "intimacy-keys.ini"
            | "game-dir.txt"
            | "vi-body-preset-installer.exe"
            | "custom-radios"
            | "mods"
            | "data"
            | "cache"
            | "logs"
            | "bbc-backup"
    ) || s == format!("bin/{LOADER_DLL}")
        || s == format!("bin/{PAYLOAD_DLL}")
        || s.starts_with("bin/mods/")
}

/// Returns true for user-editable config & launch wrapper files that should be kept if they
/// already exist in the player's folder, and extracted from the update zip only if missing.
fn is_preserved_if_existing_on_larp_update(rel: &Path) -> bool {
    let s = rel.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    matches!(
        s.as_str(),
        "options.ini" | "controls.ini" | "series-x.cmd" | "series-s.cmd" | "start.cmd"
    )
}

/// Strips a `#` comment outside single/double quotes on a PowerShell line.
fn strip_ps_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'`' && in_double && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == b'"' && !in_single {
            in_double = !in_double;
        } else if b == b'#' && !in_single && !in_double {
            return &line[..i];
        }
        i += 1;
    }
    line
}

/// Parses an active `$env:NAME = EXPR` assignment, returning `(NAME_UPPER, trimmed_expr)`.
fn parse_ps_env_assignment(line: &str) -> Option<(String, String)> {
    let code = strip_ps_comment(line).trim();
    if code.len() < 6 || !code[..5].eq_ignore_ascii_case("$env:") {
        return None;
    }
    let rest = &code[5..];
    let eq = rest.find('=')?;
    let name = rest[..eq].trim();
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let expr = rest[eq + 1..].trim();
    if expr.is_empty() {
        return None;
    }
    Some((name.to_ascii_uppercase(), expr.to_string()))
}

/// Parses a commented-out `# $env:NAME = ...` line, returning `NAME_UPPER`.
fn parse_ps_commented_env_name(line: &str) -> Option<String> {
    let t = line.trim_start();
    if !t.starts_with('#') {
        return None;
    }
    let inner = t.trim_start_matches('#').trim_start();
    parse_ps_env_assignment(inner).map(|(name, _)| name)
}

fn normalize_ps_expr(expr: &str) -> String {
    let t = expr.trim();
    if t.len() >= 2 && ((t.starts_with('\'') && t.ends_with('\'')) || (t.starts_with('"') && t.ends_with('"'))) {
        let inner = &t[1..t.len() - 1];
        if !inner.contains('$') && !inner.contains('`') {
            return format!("'{inner}'");
        }
    }
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Standard dynamic path/options plumbing lines in stock `bin/launch.ps1` whose upstream formula
/// should not override a newer script unless the user replaced them with a custom hardcoded value.
fn is_stock_plumbing_env(name_upper: &str, expr: &str) -> bool {
    if !matches!(
        name_upper,
        "LARP_CACHE_DIR" | "LARP_DATA_DIR" | "LARP_DLSS_PATH" | "LARP_FSR_PATH" | "LARP_FRAME_RATE"
    ) {
        return false;
    }
    let low = expr.to_ascii_lowercase();
    low.contains("$here") || low.contains("$bin") || low.contains("$opt")
}

/// Extracts quoted literal tokens from a `$args_ = @(...)` line so inline user flags (e.g.
/// `'--fullscreen'`, `'-noVignette'`) are detected even when edited directly into `$args_ = @(...)`.
fn extract_args_array_literals(line: &str) -> Vec<String> {
    let code = strip_ps_comment(line).trim();
    let low = code.to_ascii_lowercase();
    if !low.starts_with("$args_") {
        return Vec::new();
    }
    let Some(open) = code.find("@(") else { return Vec::new() };
    let Some(close) = code[open + 2..].rfind(')') else { return Vec::new() };
    let body = &code[open + 2..open + 2 + close];
    let mut out = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let q = b;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'`' && q == b'"' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(body[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

fn normalize_ps_code_line(line: &str) -> String {
    strip_ps_comment(line).split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_ps_env_clear_line(code_low: &str) -> bool {
    code_low.contains("get-childitem") && code_low.contains("env:larp_") && code_low.contains("remove-item")
}

fn is_ps_double_dash_args_line(code_low: &str) -> bool {
    code_low.contains("$args_") && code_low.contains("+=") && (code_low.contains("'--'") || code_low.contains("\"--\""))
}

/// Smart-merges a player's existing `bin/launch.ps1` customizations (fullscreen/borderless, HDR,
/// MFGUnlocker, preload threads, removed vignette / custom title args, overridden or commented
/// stock toggles, commented-out `LARP_*` env clear) into an updated upstream `bin/launch.ps1`.
/// Idempotent across repeated updates.
fn merge_launch_ps1(old_text: &str, new_text: &str) -> String {
    let eol = if new_text.contains("\r\n") { "\r\n" } else { "\n" };

    // 1. Catalog stock active $env:, $args_ +=, and $args_ = @(...) tokens in the new script.
    let mut new_envs: HashMap<String, String> = HashMap::new();
    let mut new_args_lines: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut new_args_array_tokens: std::collections::HashSet<String> = std::collections::HashSet::new();
    for line in new_text.lines() {
        if let Some((name, expr)) = parse_ps_env_assignment(line) {
            new_envs.insert(name, expr);
        }
        let norm = normalize_ps_code_line(line);
        let low = norm.to_ascii_lowercase();
        if low.contains("$args_") && low.contains("+=") {
            new_args_lines.insert(low.clone());
        }
        for tok in extract_args_array_literals(line) {
            new_args_array_tokens.insert(normalize_ps_expr(&tok));
        }
    }

    // 2. Inspect the old script for user customizations.
    let mut old_active_envs: Vec<(String, String, String)> = Vec::new();
    let mut old_commented_envs: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut old_has_active_env_clear = false;
    let mut old_has_commented_env_clear = false;
    let mut old_has_active_skip_iis = false;
    let mut old_has_commented_skip_iis = false;
    let mut after_double_dash = false;
    let mut pre_args: Vec<String> = Vec::new();
    let mut post_args: Vec<String> = Vec::new();
    let mut seen_custom_args: std::collections::HashSet<String> = std::collections::HashSet::new();

    for line in old_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            if let Some(name) = parse_ps_commented_env_name(trimmed) {
                old_commented_envs.insert(name);
            }
            let inner_low = trimmed.trim_start_matches('#').trim().to_ascii_lowercase();
            if is_ps_env_clear_line(&inner_low) {
                old_has_commented_env_clear = true;
            }
            if inner_low.contains("-skiptoiis") {
                old_has_commented_skip_iis = true;
            }
            continue;
        }

        if let Some((name, expr)) = parse_ps_env_assignment(trimmed) {
            // Keep the last assignment if the same variable appears more than once.
            old_active_envs.retain(|(n, _, _)| n != &name);
            old_active_envs.push((name, expr, trimmed.to_string()));
            continue;
        }

        let norm = normalize_ps_code_line(trimmed);
        let low = norm.to_ascii_lowercase();
        if is_ps_env_clear_line(&low) {
            old_has_active_env_clear = true;
            continue;
        }
        if low.contains("-skiptoiis") {
            old_has_active_skip_iis = true;
        }

        let arr_tokens = extract_args_array_literals(trimmed);
        if !arr_tokens.is_empty() {
            let mut saw_sep_inline = false;
            for tok in arr_tokens {
                let norm_tok = normalize_ps_expr(&tok);
                if norm_tok == "'--'" {
                    saw_sep_inline = true;
                    after_double_dash = true;
                    continue;
                }
                if !new_args_array_tokens.contains(&norm_tok) && !norm_tok.to_ascii_lowercase().contains("$title") {
                    let stmt = format!("$args_ += {tok}");
                    let key = stmt.to_ascii_lowercase();
                    if seen_custom_args.insert(key) {
                        if saw_sep_inline || after_double_dash {
                            post_args.push(stmt);
                        } else {
                            pre_args.push(stmt);
                        }
                    }
                }
            }
            continue;
        }

        if is_ps_double_dash_args_line(&low) {
            after_double_dash = true;
            continue;
        }

        if low.contains("$args_") && low.contains("+=") && !new_args_lines.contains(&low) {
            if seen_custom_args.insert(low) {
                if after_double_dash {
                    post_args.push(trimmed.to_string());
                } else {
                    pre_args.push(trimmed.to_string());
                }
            }
        }
    }

    let old_active_set: std::collections::HashSet<String> = old_active_envs.iter().map(|(n, _, _)| n.clone()).collect();
    let mut preserved_envs: Vec<String> = Vec::new();
    for (name, expr, raw) in &old_active_envs {
        if is_stock_plumbing_env(name, expr) {
            continue;
        }
        if let Some(new_expr) = new_envs.get(name)
            && normalize_ps_expr(new_expr) == normalize_ps_expr(expr)
        {
            continue;
        }
        preserved_envs.push(raw.clone());
    }

    let mut commented_out_stock_envs: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (name, new_expr) in &new_envs {
        if !is_stock_plumbing_env(name, new_expr)
            && !old_active_set.contains(name)
            && old_commented_envs.contains(name)
        {
            commented_out_stock_envs.insert(name.clone());
        }
    }

    let comment_env_clear = !old_has_active_env_clear && old_has_commented_env_clear;
    let comment_skip_iis = !old_has_active_skip_iis && old_has_commented_skip_iis;

    if preserved_envs.is_empty()
        && commented_out_stock_envs.is_empty()
        && pre_args.is_empty()
        && post_args.is_empty()
        && !comment_env_clear
        && !comment_skip_iis
    {
        return new_text.to_string();
    }

    // 3. Locate insertion anchor for preserved $env: lines (after the last $env: / commented # $env: line).
    let new_lines: Vec<&str> = new_text.lines().collect();
    let mut env_anchor: Option<usize> = None;
    for (idx, line) in new_lines.iter().enumerate() {
        if parse_ps_env_assignment(line).is_some() || parse_ps_commented_env_name(line).is_some() {
            env_anchor = Some(idx);
        }
    }
    let has_new_skip_iis = new_lines
        .iter()
        .any(|l| !l.trim_start().starts_with('#') && normalize_ps_code_line(l).to_ascii_lowercase().contains("-skiptoiis"));

    // 4. Rebuild new_text with all user customizations merged cleanly.
    let mut out: Vec<String> = Vec::with_capacity(new_lines.len() + preserved_envs.len() + pre_args.len() + post_args.len() + 6);
    let mut envs_inserted = false;
    let mut pre_inserted = false;
    let mut post_inserted = false;

    for (idx, line) in new_lines.iter().enumerate() {
        let norm = normalize_ps_code_line(line);
        let low = norm.to_ascii_lowercase();

        // Pre-'--' custom launcher args go right before `$args_ += '--'`.
        if !pre_inserted && !pre_args.is_empty() && is_ps_double_dash_args_line(&low) {
            out.push("# Preserved launcher arguments (BBC Mod Manager):".to_string());
            out.extend(pre_args.iter().cloned());
            pre_inserted = true;
        }

        let mut emitted = (*line).to_string();
        if !line.trim_start().starts_with('#') {
            if comment_env_clear && is_ps_env_clear_line(&low) {
                emitted = format!("# {line} # preserved commented-out by BBC Mod Manager");
            } else if comment_skip_iis && low.contains("-skiptoiis") {
                emitted = format!("# {line} # preserved commented-out by BBC Mod Manager");
            } else if let Some((name, _)) = parse_ps_env_assignment(line)
                && commented_out_stock_envs.contains(&name)
            {
                emitted = format!("# {line} # preserved commented-out by BBC Mod Manager");
            }
        }
        out.push(emitted);

        if !envs_inserted && !preserved_envs.is_empty() && env_anchor == Some(idx) {
            out.push("# Preserved by BBC Mod Manager from your previous launch.ps1:".to_string());
            out.extend(preserved_envs.iter().cloned());
            envs_inserted = true;
        }

        if !post_inserted && !post_args.is_empty() {
            let is_post_anchor = if has_new_skip_iis {
                !line.trim_start().starts_with('#') && low.contains("-skiptoiis")
            } else {
                is_ps_double_dash_args_line(&low)
            };
            if is_post_anchor {
                out.push("# Preserved game arguments (BBC Mod Manager):".to_string());
                out.extend(post_args.iter().cloned());
                post_inserted = true;
            }
        }
    }

    if !envs_inserted && !preserved_envs.is_empty() {
        let mut prefix = vec!["# Preserved by BBC Mod Manager from your previous launch.ps1:".to_string()];
        prefix.extend(preserved_envs);
        prefix.extend(out);
        out = prefix;
    }
    if !pre_inserted && !pre_args.is_empty() {
        out.push("# Preserved launcher arguments (BBC Mod Manager):".to_string());
        out.extend(pre_args);
    }
    if !post_inserted && !post_args.is_empty() {
        out.push("# Preserved game arguments (BBC Mod Manager):".to_string());
        out.extend(post_args);
    }

    let mut joined = out.join(eol);
    if new_text.ends_with('\n') {
        joined.push_str(eol);
    }
    joined
}

/// Strips a single shared top-level wrapper folder (e.g. `Larp/` or `LARP-v1.2.4/`) from a LARP release zip.
fn detect_zip_prefix(zip: &mut zip::ZipArchive<fs::File>) -> Option<String> {
    let mut prefix: Option<String> = None;
    for i in 0..zip.len() {
        let Ok(e) = zip.by_index(i) else { continue };
        let Some(rel) = safe_rel(e.name()) else { continue };
        let mut comps = rel.components();
        let Some(Component::Normal(first)) = comps.next() else { continue };
        // If there is a top-level file like `BUILD.txt`, there is no wrapper directory.
        if comps.next().is_none() && !e.is_dir() {
            return None;
        }
        let first_s = first.to_string_lossy().into_owned();
        match &prefix {
            None => prefix = Some(first_s),
            Some(p) if p.eq_ignore_ascii_case(&first_s) => {}
            Some(_) => return None,
        }
    }
    prefix
}

/// Applies an official LARP release zip directly over the player's folder while preserving
/// ALL mods (`xinput1_4.dll`, `bbc_mods.dll`, `mods\`), `mods.ini`, `custom-radios\`, saves
/// (`data\`), shader cache (`cache\`), `game-dir.txt`, `options.ini`, `controls.ini`,
/// existing `series-x.cmd`/`series-s.cmd`, and merging custom `$env:` / `$args_` settings
/// inside `bin\launch.ps1`.
fn apply_larp_update_zip(progress: &dyn Fn(&str, u64, u64), layout: &Layout, zip_path: &Path) -> Result<(), String> {
    let root = layout.home.as_path();
    let file = fs::File::open(zip_path).map_err(|e| format!("Could not open LARP package: {e}"))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("LARP package is not a valid zip: {e}"))?;
    let prefix = detect_zip_prefix(&mut zip);

    let mut plan: Vec<(usize, PathBuf)> = Vec::new();
    let mut has_larp_exe = false;
    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(|e| format!("LARP package is damaged: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let mut rel = safe_rel(entry.name()).ok_or("LARP package contains an unsafe path.")?;
        if let Some(p) = &prefix
            && let Ok(stripped) = rel.strip_prefix(p)
        {
            rel = stripped.to_path_buf();
        }
        if rel.as_os_str().is_empty() || is_preserved_on_larp_update(&rel) {
            continue;
        }
        if is_preserved_if_existing_on_larp_update(&rel) && root.join(&rel).is_file() {
            continue;
        }
        if rel.to_string_lossy().replace('\\', "/").eq_ignore_ascii_case("bin/larp.exe") {
            has_larp_exe = true;
        }
        plan.push((i, rel));
    }
    if !has_larp_exe {
        return Err("This release archive does not contain bin/larp.exe.".into());
    }

    // Clear stale old-version legacy backup exe before writing any new backup files so Restore
    // can never downgrade the freshly updated LARP.
    let old_bak_exe = root.join(BACKUP_DIR).join("bin").join("larp.exe");
    if old_bak_exe.is_file() {
        let _ = fs::remove_dir_all(root.join(BACKUP_DIR));
    }

    let total = plan.len() as u64;
    for (n, (i, rel)) in plan.iter().enumerate() {
        progress("Updating LARP", n as u64, total);
        let dest = root.join(rel);
        if let Some(d) = dest.parent() {
            fs::create_dir_all(d).map_err(|e| format!("Could not create {}: {e}", d.display()))?;
        }
        let mut entry = zip.by_index(*i).map_err(|e| format!("LARP package is damaged: {e}"))?;
        let is_launch_ps1 = rel.to_string_lossy().replace('\\', "/").eq_ignore_ascii_case("bin/launch.ps1");
        let tmp = temp_sibling(&dest, ".larp-new");
        if is_launch_ps1 && dest.is_file() {
            let mut new_bytes = Vec::new();
            std::io::copy(&mut entry, &mut new_bytes)
                .map_err(|e| format!("Could not read {}: {e}", rel.display()))?;
            if let (Ok(old_text), Ok(new_text)) = (fs::read_to_string(&dest), String::from_utf8(new_bytes.clone())) {
                let merged = merge_launch_ps1(&old_text, &new_text);
                if merged != new_text {
                    let bak_dir = root.join(BACKUP_DIR);
                    if fs::create_dir_all(&bak_dir).is_ok() {
                        let _ = fs::write(bak_dir.join("launch.ps1.prev"), &old_text);
                    }
                }
                fs::write(&tmp, merged.as_bytes())
                    .map_err(|e| format!("Could not write {}: {e}", rel.display()))?;
            } else {
                fs::write(&tmp, &new_bytes)
                    .map_err(|e| format!("Could not write {}: {e}", rel.display()))?;
            }
        } else {
            let mut out = fs::File::create(&tmp).map_err(|e| format!("Could not write {}: {e}", rel.display()))?;
            std::io::copy(&mut entry, &mut out).map_err(|e| format!("Could not write {}: {e}", rel.display()))?;
        }
        rename_with_retry(&tmp, &dest).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("Could not update {} (is the game still open?): {e}", rel.display())
        })?;
    }

    progress("Done", total, total);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Commands

struct BusyGuard<'a>(&'a Mutex<bool>);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        *self.0.lock().unwrap() = false;
    }
}
fn begin(app: &App) -> Result<BusyGuard<'_>, String> {
    let mut b = app.busy.lock().unwrap();
    if *b {
        return Err("Still working on the last job.".into());
    }
    *b = true;
    Ok(BusyGuard(&app.busy))
}

fn refuse_if_running(app: &App) -> Result<(), String> {
    if status(app).running {
        Err("Close the game first.".into())
    } else {
        Ok(())
    }
}

#[tauri::command]
async fn get_status(app: State<'_, App>) -> Result<Status, String> {
    Ok(status(&app))
}

#[tauri::command]
async fn refresh_catalog(app: State<'_, App>) -> Result<Status, String> {
    let fetched = tauri::async_runtime::spawn_blocking(fetch_catalog).await.map_err(|e| e.to_string())?;
    let larp_fetched = tauri::async_runtime::spawn_blocking(fetch_latest_larp).await.ok().and_then(Result::ok);
    if let Some(lr) = larp_fetched {
        *app.larp_release.lock().unwrap() = Some(lr);
    }
    match fetched {
        Ok((cat, _)) if parse_version(&cat.version) < parse_version(&built_in_catalog().version) => {
            *app.catalog.lock().unwrap() = (built_in_catalog(), "built-in")
        }
        Ok((cat, _)) => *app.catalog.lock().unwrap() = (cat, "online"),
        Err(e) => {
            *app.catalog.lock().unwrap() = (built_in_catalog(), "built-in");
            return Err(e);
        }
    }
    Ok(status(&app))
}

#[tauri::command]
async fn check_larp_update(app: State<'_, App>) -> Result<Status, String> {
    let rel = tauri::async_runtime::spawn_blocking(fetch_latest_larp).await.map_err(|e| e.to_string())??;
    *app.larp_release.lock().unwrap() = Some(rel);
    Ok(status(&app))
}

#[tauri::command]
async fn update_larp(handle: AppHandle, app: State<'_, App>) -> Result<Status, String> {
    let _busy = begin(&app)?;
    let layout = layout_or_err(&app)?;
    refuse_if_running(&app)?;
    let line = build_line(&layout);
    if larp_version(&line).is_none() {
        return Err("LARP auto-update only applies to LARP launcher folders (with a LARP BUILD.txt).".into());
    }
    emit(&handle, "Checking larpcity/larp releases", 0, 0);
    let rel = tauri::async_runtime::spawn_blocking(fetch_latest_larp).await.map_err(|e| e.to_string())??;
    *app.larp_release.lock().unwrap() = Some(rel.clone());
    let amd = line.to_ascii_lowercase().contains("amd");
    let asset = if amd { rel.amd_asset } else { rel.nvidia_asset }
        .ok_or_else(|| format!("No matching {} zip found in LARP v{}.", if amd { "AMD" } else { "NVIDIA" }, rel.version))?;
    let tmp = std::env::temp_dir().join(format!("bbc-larp-update-{}.zip", std::process::id()));
    let h2 = handle.clone();
    let t2 = tmp.clone();
    let stage = format!("Downloading LARP v{}", rel.version);
    let expected_sha = asset.sha256.clone();
    let res = tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        download(&h2, &stage, &asset.url, allowed_larp_download, &t2, asset.size)?;
        if let Some(want) = expected_sha {
            emit(&h2, "Verifying LARP checksum", 0, 0);
            let got = sha256_file(&t2)?;
            if !got.eq_ignore_ascii_case(&want) {
                return Err("LARP download checksum mismatch; nothing was changed. Try again.".into());
            }
        }
        apply_larp_update_zip(&|s, d, t| emit(&h2, s, d, t), &layout, &t2)
    })
    .await
    .map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&tmp);
    res?;
    app.hashes.lock().unwrap().clear();
    app.compiled_mods.lock().unwrap().clear();
    Ok(status(&app))
}

#[tauri::command]
async fn pick_folder(window: tauri::WebviewWindow, app: State<'_, App>) -> Result<Status, String> {
    let picked = tauri::async_runtime::spawn_blocking(move || {
        rfd::FileDialog::new()
            .set_parent(&window)
            .set_title("Pick your LARP or VODKA launcher folder")
            .pick_folder()
    })
    .await
    .map_err(|e| e.to_string())?;
    let Some(p) = picked else { return Ok(status(&app)) };
    let root = normalise_root(&p)?;
    {
        let mut c = app.config.lock().unwrap();
        if let Some(prev) = c.root.clone() {
            remember_family_root(&mut c, &prev);
        }
        if c.root.as_ref() != Some(&root) {
            c.start = None;
        }
        remember_family_root(&mut c, &root);
        c.root = Some(root);
        save_config(&c)?;
    }
    app.hashes.lock().unwrap().clear();
    app.compiled_mods.lock().unwrap().clear();
    *app.mandy_patch.lock().unwrap() = None;
    *app.pester_patch.lock().unwrap() = None;
    Ok(status(&app))
}

#[tauri::command]
async fn select_launcher(app: State<'_, App>, path: String) -> Result<Status, String> {
    let root = normalise_root(Path::new(&path))?;
    {
        let mut c = app.config.lock().unwrap();
        if let Some(prev) = c.root.clone() {
            remember_family_root(&mut c, &prev);
        }
        if c.root.as_ref() != Some(&root) {
            c.start = None;
        }
        remember_family_root(&mut c, &root);
        c.root = Some(root);
        save_config(&c)?;
    }
    app.hashes.lock().unwrap().clear();
    app.compiled_mods.lock().unwrap().clear();
    *app.mandy_patch.lock().unwrap() = None;
    *app.pester_patch.lock().unwrap() = None;
    Ok(status(&app))
}

#[tauri::command]
async fn set_auto_update_mods(app: State<'_, App>, on: bool) -> Result<Status, String> {
    let mut c = app.config.lock().unwrap();
    c.auto_update_mods = on;
    save_config(&c)?;
    drop(c);
    Ok(status(&app))
}

#[tauri::command]
async fn update_manager(handle: AppHandle, app: State<'_, App>) -> Result<(), String> {
    let _busy = begin(&app)?;
    emit(&handle, "Checking manager release", 0, 0);
    let (cat, assets) = tauri::async_runtime::spawn_blocking(fetch_catalog).await.map_err(|e| e.to_string())??;
    let mgr = cat.manager.ok_or("This release does not include a manager self-update.")?;
    let url = assets.get(&mgr.file).cloned().ok_or("The release is missing the manager executable.")?;
    let cur_exe = std::env::current_exe().map_err(|e| format!("Could not locate current manager exe: {e}"))?;
    let tmp = temp_sibling(&cur_exe, ".new");
    let old = temp_sibling(&cur_exe, ".old");
    let h2 = handle.clone();
    let t2 = tmp.clone();
    let stage = format!("Downloading Manager v{}", mgr.version);
    let dl_res = tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        download(&h2, &stage, &url, allowed_mod_download, &t2, mgr.size)?;
        emit(&h2, "Verifying checksum", 0, 0);
        let got = sha256_file(&t2)?;
        if !got.eq_ignore_ascii_case(&mgr.sha256) {
            return Err("Manager download checksum mismatch; update aborted.".into());
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?;
    if let Err(e) = dl_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    let _ = fs::remove_file(&old);
    // Windows allows renaming a running executable out of the way before placing the new one.
    rename_with_retry(&cur_exe, &old).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Could not stage manager update: {e}")
    })?;
    if let Err(e) = rename_with_retry(&tmp, &cur_exe) {
        let _ = rename_with_retry(&old, &cur_exe);
        let _ = fs::remove_file(&tmp);
        return Err(format!("Could not install manager update: {e}"));
    }
    let _ = std::process::Command::new(&cur_exe).spawn();
    handle.exit(0);
    Ok(())
}

#[tauri::command]
async fn set_start(app: State<'_, App>, name: String) -> Result<Status, String> {
    let layout = layout_or_err(&app)?;
    if !scripts_of(&layout).contains(&name) {
        return Err("That start file is not in your launcher folder.".into());
    }
    let mut c = app.config.lock().unwrap();
    c.start = Some(script_path(&layout, &name));
    save_config(&c)?;
    drop(c);
    Ok(status(&app))
}

#[tauri::command]
async fn set_switch(app: State<'_, App>, key: String, on: bool) -> Result<Status, String> {
    let layout = layout_or_err(&app)?;
    refuse_if_running(&app)?;
    let (cat, _) = app.catalog.lock().unwrap().clone();
    let group = cat
        .mods
        .iter()
        .find(|m| m.switches.iter().any(|s| s.key == key))
        .map(|m| m.name.clone())
        .ok_or("Unknown switch.")?;
    write_switch(&layout.ini(), &group, &key, on)?;
    Ok(status(&app))
}

#[tauri::command]
async fn set_visf_keybind(app: State<'_, App>, action: String, value: String) -> Result<Status, String> {
    let layout = layout_or_err(&app)?;
    let act = action.trim().to_ascii_lowercase();
    if !VISF_ACTION_KEYS.contains(&act.as_str()) {
        return Err(format!("Unknown VISF keybind action: {action}"));
    }
    let clean = value.trim();
    let val = if clean.is_empty() || clean == "0" || clean.eq_ignore_ascii_case("none") {
        "None".to_owned()
    } else {
        clean.to_owned()
    };
    let mut kb = read_visf_keybinds(&layout);
    if matches!(act.as_str(), "spend_time" | "send_home") {
        validate_native_prompt_keybind(&val, &kb.prompt_keys)?;
    }
    kb.keys.insert(act, val);
    kb.preset = detect_visf_preset(&kb.keys).to_owned();
    write_visf_keybinds(&layout.intimacy_keys_ini(), &kb)?;
    Ok(status(&app))
}

#[tauri::command]
async fn apply_visf_keybind_preset(app: State<'_, App>, preset: String) -> Result<Status, String> {
    let layout = layout_or_err(&app)?;
    let norm = preset.trim().to_ascii_lowercase();
    if !matches!(norm.as_str(), "default" | "tkl" | "vodka_safe" | "vodka_tkl") {
        return Err(format!("Unknown VISF keybind preset: {preset}"));
    }
    let mut kb = read_visf_keybinds(&layout);
    kb.keys = visf_preset_keys(&norm);
    kb.preset = norm;
    write_visf_keybinds(&layout.intimacy_keys_ini(), &kb)?;
    Ok(status(&app))
}

#[tauri::command]
async fn set_visf_padbind(app: State<'_, App>, action: String, value: String) -> Result<Status, String> {
    let layout = layout_or_err(&app)?;
    let act = action.trim().to_ascii_lowercase();
    if !VISF_PAD_KEYS.contains(&act.as_str()) {
        return Err(format!("Unknown VISF controller action: {action}"));
    }
    let clean = value.trim();
    let val = if clean.is_empty() || clean == "0" || clean.eq_ignore_ascii_case("none") {
        "None".to_owned()
    } else {
        clean.to_owned()
    };
    let mut kb = read_visf_keybinds(&layout);
    kb.pad.insert(act, val);
    kb.pad_preset = detect_visf_pad_preset(&kb.pad).to_owned();
    if kb.pad_preset == "swapped" {
        kb.controller_swap_modifiers = true;
    } else if kb.pad_preset == "standard" {
        kb.controller_swap_modifiers = false;
    }
    write_visf_keybinds(&layout.intimacy_keys_ini(), &kb)?;
    Ok(status(&app))
}

#[tauri::command]
async fn set_visf_controller_swap(app: State<'_, App>, swap: bool) -> Result<Status, String> {
    let layout = layout_or_err(&app)?;
    let mut kb = read_visf_keybinds(&layout);
    kb.controller_swap_modifiers = swap;
    kb.pad = visf_pad_defaults(swap);
    kb.pad_preset = if swap { "swapped".to_owned() } else { "standard".to_owned() };
    write_visf_keybinds(&layout.intimacy_keys_ini(), &kb)?;
    Ok(status(&app))
}

#[tauri::command]
async fn install_online(handle: AppHandle, app: State<'_, App>) -> Result<Status, String> {
    let _busy = begin(&app)?;
    let layout = layout_or_err(&app)?;
    refuse_if_running(&app)?;
    emit(&handle, "Checking for the newest version", 0, 0);
    let (cat, assets) = tauri::async_runtime::spawn_blocking(fetch_catalog).await.map_err(|e| e.to_string())??;
    // Audit Bug #5 fix: never downgrade a newer built-in catalog with an older online release.
    if parse_version(&cat.version) >= parse_version(&built_in_catalog().version) {
        *app.catalog.lock().unwrap() = (cat.clone(), "online");
    }
    let check = check_launcher(&layout, &cat);
    if !check.ok {
        return Err(check.message);
    }

    // Prefer universal DLL package (works across every LARP version without touching larp.exe).
    let (file_name, expected_sha, expected_size) = if let Some(u) = &cat.universal {
        (u.file.clone(), u.sha256.clone(), u.size)
    } else {
        let pkg = legacy_package_for(&layout, &cat)
            .ok_or("This release has no download for your launcher yet.")?;
        (pkg.file, pkg.sha256, pkg.size)
    };
    let url = assets.get(&file_name).cloned().ok_or("The release is missing its mod package download.")?;
    let tmp = std::env::temp_dir().join(format!("bbc-mod-manager-{}.zip", std::process::id()));
    let h2 = handle.clone();
    let t2 = tmp.clone();
    let cat_for_inst = cat.clone();
    let result = tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        download(&h2, "Downloading", &url, allowed_mod_download, &t2, expected_size)?;
        emit(&h2, "Checking the download", 0, 0);
        let got = sha256_file(&t2)?;
        if !got.eq_ignore_ascii_case(&expected_sha) {
            return Err("The download doesn't match its checksum, so nothing was changed. Try again.".into());
        }
        install_zip(&|s, d, t| emit(&h2, s, d, t), &layout, &cat_for_inst, &t2)
    })
    .await
    .map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&tmp);
    result?;
    app.hashes.lock().unwrap().clear();
    app.compiled_mods.lock().unwrap().clear();
    Ok(status(&app))
}

/// Install from a local `.zip` (supports BOTH universal DLL zips on any LARP version and legacy zips).
#[tauri::command]
async fn install_file(
    window: tauri::WebviewWindow,
    handle: AppHandle,
    app: State<'_, App>,
    path: Option<String>,
    force: bool,
) -> Result<serde_json::Value, String> {
    let _busy = begin(&app)?;
    let layout = layout_or_err(&app)?;
    refuse_if_running(&app)?;
    let zip_path = match path {
        Some(p) => PathBuf::from(p),
        None => {
            let picked = tauri::async_runtime::spawn_blocking(move || {
                rfd::FileDialog::new()
                    .set_parent(&window)
                    .set_title("Pick the mod package (.zip)")
                    .add_filter("Zip", &["zip"])
                    .pick_file()
            })
            .await
            .map_err(|e| e.to_string())?;
            match picked {
                Some(p) => p,
                None => return Ok(serde_json::json!({ "cancelled": true })),
            }
        }
    };
    let (cat, _) = app.catalog.lock().unwrap().clone();
    let zp = zip_path.clone();
    let got = tauri::async_runtime::spawn_blocking(move || sha256_file(&zp))
        .await
        .map_err(|e| e.to_string())??;
    let known = cat.universal.as_ref().is_some_and(|u| u.sha256.eq_ignore_ascii_case(&got))
        || legacy_package_for(&layout, &cat).is_some_and(|p| p.sha256.eq_ignore_ascii_case(&got));
    if !known && !force {
        return Ok(serde_json::json!({ "unknown": true, "path": zip_path.display().to_string() }));
    }
    let h2 = handle.clone();
    tauri::async_runtime::spawn_blocking(move || install_zip(&|s, d, t| emit(&h2, s, d, t), &layout, &cat, &zip_path))
        .await
        .map_err(|e| e.to_string())??;
    app.hashes.lock().unwrap().clear();
    app.compiled_mods.lock().unwrap().clear();
    Ok(serde_json::json!({ "status": status(&app) }))
}

#[tauri::command]
async fn restore(app: State<'_, App>) -> Result<Status, String> {
    let _busy = begin(&app)?;
    let layout = layout_or_err(&app)?;
    refuse_if_running(&app)?;
    restore_backup(&layout)?;
    app.hashes.lock().unwrap().clear();
    app.compiled_mods.lock().unwrap().clear();
    Ok(status(&app))
}

#[tauri::command]
async fn play(app: State<'_, App>) -> Result<Status, String> {
    let layout = layout_or_err(&app)?;
    let root = layout.home.clone();
    refuse_if_running(&app).map_err(|_| "The game is already running.".to_owned())?;
    let s = status(&app);
    let name = s.start.ok_or("No start file (.cmd, .bat, or vodka-launcher.exe) found in your launcher folder: pick one in Settings.")?;
    let script = script_path(&layout, &name);
    if script.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe")) {
        std::process::Command::new(&script)
            .current_dir(script.parent().unwrap_or(&root))
            .spawn()
            .map_err(|e| format!("Could not start {name}: {e}"))?;
    } else {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
        // Audit Bug #10 fix: invoke via `cmd.exe /C` so paths with spaces / special chars always run cleanly.
        std::process::Command::new("cmd.exe")
            .args(["/C", &script.to_string_lossy()])
            .current_dir(script.parent().unwrap_or(&root))
            .creation_flags(CREATE_NEW_CONSOLE)
            .spawn()
            .map_err(|e| format!("Could not start {name}: {e}"))?;
    }
    Ok(status(&app))
}

fn ensure_radio_editor_files(home: &Path) -> Result<(PathBuf, PathBuf), String> {
    let radio_dir = home.join("custom-radios");
    let tools_dir = radio_dir.join("tools");
    fs::create_dir_all(&tools_dir).map_err(|e| format!("Could not create custom-radios folder: {e}"))?;
    let cmd_path = radio_dir.join("Edit-Radio-Stations.cmd");
    let guide_path = radio_dir.join("HOW-TO-ADD-MUSIC.txt");
    let ps1_path = tools_dir.join("radio-editor.ps1");
    for (p, bytes) in [
        (&cmd_path, EMBED_RADIO_EDITOR_CMD),
        (&guide_path, EMBED_RADIO_GUIDE_TXT),
        (&ps1_path, EMBED_RADIO_EDITOR_PS1),
    ] {
        if fs::read(p).ok().as_deref() != Some(bytes) {
            fs::write(p, bytes).map_err(|e| format!("Could not write {}: {e}", p.display()))?;
        }
    }
    Ok((cmd_path, ps1_path))
}

/// Resolves Windows PowerShell 5.1 (`%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe`),
/// which hosts WPF (`PresentationFramework`) reliably even when `PATH` is customized or missing it.
fn resolve_powershell_exe() -> PathBuf {
    if let Some(sysroot) = std::env::var_os("SystemRoot").filter(|v| !v.is_empty()) {
        let full = PathBuf::from(sysroot)
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        if full.is_file() {
            return full;
        }
    }
    let fallback = PathBuf::from(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe");
    if fallback.is_file() {
        return fallback;
    }
    PathBuf::from("powershell.exe")
}

#[tauri::command]
async fn pick_game_dir(window: tauri::WebviewWindow, app: State<'_, App>) -> Result<Status, String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(status(&app));
    }
    let picked = tauri::async_runtime::spawn_blocking(move || {
        rfd::FileDialog::new()
            .set_parent(&window)
            .set_title("Pick your the Xbox title game folder (containing data\\ttdb\\peds\\ttdb_peds_1_3.ttpf)")
            .pick_folder()
    })
    .await
    .map_err(|e| e.to_string())?;
    let Some(p) = picked else { return Ok(status(&app)) };
    if mandy_areola_patcher::inspect(&p).state == mandy_areola_patcher::PatchState::NotFound {
        return Err("That folder does not contain data\\ttdb\\peds\\ttdb_peds_1_3.ttpf. Pick your main the Xbox title game folder.".into());
    }
    {
        let mut c = app.config.lock().unwrap();
        c.game_dir = Some(p);
        save_config(&c)?;
    }
    *app.mandy_patch.lock().unwrap() = None;
    *app.pester_patch.lock().unwrap() = None;
    Ok(status(&app))
}

#[tauri::command]
async fn apply_mandy_patch(
    window: tauri::WebviewWindow,
    handle: AppHandle,
    app: State<'_, App>,
) -> Result<Status, String> {
    let _busy = begin(&app)?;
    if status(&app).running {
        return Err("Close the Xbox title before patching the texture file.".into());
    }
    let config = app.config.lock().unwrap().clone();
    let layout = config.root.as_deref().and_then(find_layout);
    let game_dir = match resolve_game_dir(&config, layout.as_ref()) {
        Some(p) if mandy_areola_patcher::resolve_ttpf(&p).is_file() => p,
        _ => {
            let picked = tauri::async_runtime::spawn_blocking(move || {
                rfd::FileDialog::new()
                    .set_parent(&window)
                    .set_title("Pick your the Xbox title game folder (containing data\\ttdb\\peds\\ttdb_peds_1_3.ttpf)")
                    .pick_folder()
            })
            .await
            .map_err(|e| e.to_string())?;
            let Some(p) = picked else { return Ok(status(&app)) };
            if mandy_areola_patcher::inspect(&p).state == mandy_areola_patcher::PatchState::NotFound {
                return Err("That folder does not contain data\\ttdb\\peds\\ttdb_peds_1_3.ttpf. Pick your main the Xbox title game folder.".into());
            }
            {
                let mut c = app.config.lock().unwrap();
                c.game_dir = Some(p.clone());
                save_config(&c)?;
            }
            p
        }
    };
    let h2 = handle.clone();
    let gd = game_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mandy_areola_patcher::apply_patch_in_place(&gd, |msg| emit(&h2, msg, 0, 0))
    })
    .await
    .map_err(|e| e.to_string())??;
    *app.mandy_patch.lock().unwrap() = None;
    *app.pester_patch.lock().unwrap() = None;
    Ok(status(&app))
}

#[tauri::command]
async fn restore_mandy_patch(handle: AppHandle, app: State<'_, App>) -> Result<Status, String> {
    let _busy = begin(&app)?;
    if status(&app).running {
        return Err("Close the Xbox title before restoring the texture file.".into());
    }
    let config = app.config.lock().unwrap().clone();
    let layout = config.root.as_deref().and_then(find_layout);
    let game_dir = resolve_game_dir(&config, layout.as_ref())
        .ok_or("No the Xbox title game folder is configured yet.")?;
    let h2 = handle.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mandy_areola_patcher::restore_original(&game_dir, |msg| emit(&h2, msg, 0, 0))
    })
    .await
    .map_err(|e| e.to_string())??;
    *app.mandy_patch.lock().unwrap() = None;
    Ok(status(&app))
}

#[tauri::command]
async fn apply_pester_patch(
    window: tauri::WebviewWindow,
    handle: AppHandle,
    app: State<'_, App>,
) -> Result<Status, String> {
    let _busy = begin(&app)?;
    if status(&app).running {
        return Err("Close the Xbox title before patching the UI archive.".into());
    }
    let config = app.config.lock().unwrap().clone();
    let layout = config.root.as_deref().and_then(find_layout);
    let game_dir = match resolve_game_dir(&config, layout.as_ref()) {
        Some(p) if pester_ui_patcher::resolve_ttpf(&p).is_file() => p,
        _ => {
            let picked = tauri::async_runtime::spawn_blocking(move || {
                rfd::FileDialog::new()
                    .set_parent(&window)
                    .set_title("Pick your the Xbox title game folder (containing data\\ttdb\\ui\\ttdb_ui.ttpf)")
                    .pick_folder()
            })
            .await
            .map_err(|e| e.to_string())?;
            let Some(p) = picked else { return Ok(status(&app)) };
            if pester_ui_patcher::inspect(&p).state == pester_ui_patcher::PatchState::NotFound {
                return Err("That folder does not contain data\\ttdb\\ui\\ttdb_ui.ttpf. Pick your main the Xbox title game folder.".into());
            }
            {
                let mut c = app.config.lock().unwrap();
                c.game_dir = Some(p.clone());
                save_config(&c)?;
            }
            p
        }
    };
    let h2 = handle.clone();
    let gd = game_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        pester_ui_patcher::apply_patch_in_place(&gd, |msg| emit(&h2, msg, 0, 0))
    })
    .await
    .map_err(|e| e.to_string())??;
    *app.pester_patch.lock().unwrap() = None;
    *app.mandy_patch.lock().unwrap() = None;
    Ok(status(&app))
}

#[tauri::command]
async fn restore_pester_patch(handle: AppHandle, app: State<'_, App>) -> Result<Status, String> {
    let _busy = begin(&app)?;
    if status(&app).running {
        return Err("Close the Xbox title before restoring the UI archive.".into());
    }
    let config = app.config.lock().unwrap().clone();
    let layout = config.root.as_deref().and_then(find_layout);
    let game_dir = resolve_game_dir(&config, layout.as_ref())
        .ok_or("No the Xbox title game folder is configured yet.")?;
    let h2 = handle.clone();
    tauri::async_runtime::spawn_blocking(move || {
        pester_ui_patcher::restore_original(&game_dir, |msg| emit(&h2, msg, 0, 0))
    })
    .await
    .map_err(|e| e.to_string())??;
    *app.pester_patch.lock().unwrap() = None;
    Ok(status(&app))
}

#[tauri::command]
async fn open_body_preset_installer(window: tauri::WebviewWindow, app: State<'_, App>) -> Result<(), String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(());
    }
    let layout = layout_or_err(&app)?;
    let exe = layout.home.join("VI-Body-Preset-Installer.exe");
    if !exe.is_file() {
        return Err("VI-Body-Preset-Installer.exe was not found in your launcher folder. Click Install / Update on the Install tab first.".into());
    }
    std::process::Command::new(&exe)
        .current_dir(&layout.home)
        .spawn()
        .map_err(|e| format!("Could not launch VI-Body-Preset-Installer.exe: {e}"))?;
    Ok(())
}

#[tauri::command]
async fn open_body_presets_folder(window: tauri::WebviewWindow, app: State<'_, App>) -> Result<(), String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(());
    }
    let layout = layout_or_err(&app)?;
    let dir = layout.home.join("mods").join("body_studio").join("presets");
    let _ = fs::create_dir_all(&dir);
    let _ = std::process::Command::new("explorer.exe").arg(&dir).spawn();
    Ok(())
}

#[tauri::command]
async fn open_radio_editor(window: tauri::WebviewWindow, app: State<'_, App>) -> Result<(), String> {
    // Only ignore if the manager window is minimized/hidden (never silently drop real clicks when
    // WebView2 reports flaky `is_focused() == false`; gamepad polling already guards background input).
    if window.is_minimized().unwrap_or(false) || !window.is_visible().unwrap_or(true) {
        return Ok(());
    }
    let layout = layout_or_err(&app)?;
    let (_cmd_path, ps1_path) = ensure_radio_editor_files(&layout.home)?;
    let radio_dir = layout.home.join("custom-radios");
    let log_path = radio_dir.join("tools").join("editor-last.log");

    tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        use std::os::windows::process::CommandExt;
        use std::process::Stdio;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        let ps_exe = resolve_powershell_exe();
        let (stdout_cfg, stderr_cfg) = match fs::File::create(&log_path) {
            Ok(f) => {
                let err_f = f.try_clone().map(Stdio::from).unwrap_or_else(|_| Stdio::null());
                (Stdio::from(f), err_f)
            }
            Err(_) => (Stdio::null(), Stdio::null()),
        };

        // Launch PowerShell directly (bypassing `cmd.exe /C` quoting/AutoRun bugs) without
        // `-WindowStyle Hidden` so WPF activates cleanly in front of BBC Mod Manager.
        let mut child = std::process::Command::new(&ps_exe)
            .args([
                "-NoLogo",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-STA",
                "-File",
            ])
            .arg(&ps1_path)
            .arg("-RadioDir")
            .arg(&radio_dir)
            .current_dir(&radio_dir)
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(stdout_cfg)
            .stderr(stderr_cfg)
            .spawn()
            .map_err(|e| format!("Could not launch PowerShell for the Radio Station Editor: {e}"))?;

        // Catch immediate startup crashes instead of silently reporting success.
        for _ in 0..10 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            if let Ok(Some(exit)) = child.try_wait() {
                if !exit.success() {
                    let detail = fs::read_to_string(&log_path)
                        .ok()
                        .map(|s| {
                            s.lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .take(3)
                                .collect::<Vec<_>>()
                                .join(" | ")
                        })
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| format!("see {}", log_path.display()));
                    return Err(format!(
                        "Radio Station Editor exited early ({exit}): {detail}"
                    ));
                }
                return Ok(());
            }
        }
        Ok(())
    })
    .await
    .map_err(|e| format!("Could not open the Radio Station Editor: {e}"))?
}

#[tauri::command]
async fn open_radio_folder(window: tauri::WebviewWindow, app: State<'_, App>) -> Result<(), String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(());
    }
    let layout = layout_or_err(&app)?;
    let _ = ensure_radio_editor_files(&layout.home);
    let radio_dir = layout.home.join("custom-radios");
    std::process::Command::new("explorer")
        .arg(&radio_dir)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
async fn open_folder(window: tauri::WebviewWindow, app: State<'_, App>) -> Result<(), String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(());
    }
    let layout = layout_or_err(&app)?;
    let root = layout.home.clone();
    std::process::Command::new("explorer").arg(&root).spawn().map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
async fn open_larp_releases(window: tauri::WebviewWindow) -> Result<(), String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(());
    }
    std::process::Command::new("explorer")
        .arg(format!("https://github.com/{LARP_OWNER}/{LARP_REPO}/releases"))
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
async fn open_vodka_releases(window: tauri::WebviewWindow) -> Result<(), String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(());
    }
    std::process::Command::new("explorer")
        .arg(format!("https://github.com/{VODKA_OWNER}/{VODKA_REPO}/releases"))
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
async fn open_releases(window: tauri::WebviewWindow) -> Result<(), String> {
    if !window.is_focused().unwrap_or(false) {
        return Ok(());
    }
    std::process::Command::new("explorer")
        .arg(format!("https://github.com/{OWNER}/{REPO}/releases"))
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    // Clean up any `.old` binary left over from a previous manager self-update.
    if let Ok(cur) = std::env::current_exe() {
        let _ = fs::remove_file(temp_sibling(&cur, ".old"));
    }
    let app = App {
        config: Mutex::new(load_config()),
        catalog: Mutex::new((built_in_catalog(), "built-in")),
        larp_release: Mutex::new(None),
        hashes: Mutex::new(HashMap::new()),
        compiled_mods: Mutex::new(HashMap::new()),
        mandy_patch: Mutex::new(None),
        pester_patch: Mutex::new(None),
        busy: Mutex::new(false),
    };
    tauri::Builder::default()
        .manage(app)
        .on_window_event(|win, ev| {
            if let tauri::WindowEvent::Focused(focused) = ev {
                let _ = win.emit("window-focus", *focused);
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_status,
            refresh_catalog,
            check_larp_update,
            update_larp,
            set_auto_update_mods,
            update_manager,
            pick_folder,
            select_launcher,
            set_start,
            set_switch,
            set_visf_keybind,
            set_visf_padbind,
            apply_visf_keybind_preset,
            set_visf_controller_swap,
            install_online,
            install_file,
            restore,
            play,
            open_folder,
            open_radio_editor,
            open_radio_folder,
            open_body_preset_installer,
            open_body_presets_folder,
            pick_game_dir,
            apply_mandy_patch,
            restore_mandy_patch,
            apply_pester_patch,
            restore_pester_patch,
            open_releases,
            open_larp_releases,
            open_vodka_releases
        ])
        .run(tauri::generate_context!())
        .expect("the manager window could not start");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_catalog_parses() {
        let c = built_in_catalog();
        assert!(c.mods.iter().any(|m| m.id == "custom-radio"));
        assert!(c.mods.iter().any(|m| m.id == "classic-mode"));
        assert!(c.mods.iter().any(|m| m.id == "first-person"));
        assert!(c.mods.iter().any(|m| m.id == "chainsaw"));
        assert!(c.mods.iter().any(|m| m.id == "car-wardrobe"));
        assert!(c.mods.iter().any(|m| m.id == "lucia-emotes"));
    }

    #[test]
    fn zip_names_outside_the_folder_are_refused() {
        assert!(safe_rel("../evil.exe").is_none());
        assert!(safe_rel("C:/Windows/x.dll").is_none());
        assert!(safe_rel("/abs").is_none());
        assert_eq!(safe_rel("bin/x.exe"), Some(PathBuf::from("bin").join("x.exe")));
    }

    #[test]
    fn switches_are_written_and_read_back() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let ini = dir.join("mods.ini");
        write_switch(&ini, "Classic Mode", "classic_mode.free_combat", true).unwrap();
        write_switch(&ini, "Classic Mode", "classic_mode.free_karma", false).unwrap();
        write_switch(&ini, "Classic Mode", "classic_mode.free_combat", false).unwrap();
        write_switch(&ini, "Other", "other.on", true).unwrap();
        let s = read_switches(&ini);
        assert_eq!(s.get("classic_mode.free_combat"), Some(&false));
        assert_eq!(s.get("classic_mode.free_karma"), Some(&false));
        assert_eq!(s.get("other.on"), Some(&true));
        let with_slider = fs::read_to_string(&ini).unwrap()
            + "intimacy.breast_physics = 150\nintimacy.butt_physics = 0\n";
        fs::write(&ini, with_slider).unwrap();
        let s = read_switches(&ini);
        assert_eq!(s.get("intimacy.breast_physics"), Some(&true));
        assert_eq!(s.get("intimacy.butt_physics"), Some(&false));
        let text = fs::read_to_string(&ini).unwrap();
        assert_eq!(text.matches("; Classic Mode").count(), 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    fn make_universal_zip(dir: &Path, name: &str, payload: &[u8]) -> PathBuf {
        let zp = dir.join(name);
        let mut z = zip::ZipWriter::new(fs::File::create(&zp).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        z.start_file("bin/xinput1_4.dll", o).unwrap();
        z.write_all(b"LOADER").unwrap();
        z.start_file("bin/bbc_mods.dll", o).unwrap();
        z.write_all(payload).unwrap();
        z.start_file("bin/mods/custom_radio.dll", o).unwrap();
        z.write_all(b"CUSTOM_RADIO_PLUGIN").unwrap();
        z.start_file("bin/mods/chainsaw.dll", o).unwrap();
        z.write_all(b"CHAINSAW_PLUGIN").unwrap();
        z.start_file("bin/mods/car_wardrobe.dll", o).unwrap();
        z.write_all(b"CAR_WARDROBE_PLUGIN").unwrap();
        z.start_file("bin/mods/lucia_emotes.dll", o).unwrap();
        z.write_all(b"LUCIA_EMOTES_PLUGIN").unwrap();
        z.start_file("bin/mods/salon_plus.dll", o).unwrap();
        z.write_all(b"SALON_PLUS_PLUGIN").unwrap();
        z.start_file("mods/lucia_emotes/poses/01_tease_sway.panim", o).unwrap();
        z.write_all(b"PANM_STARTER").unwrap();
        z.start_file("custom-radios/Edit-Radio-Stations.cmd", o).unwrap();
        z.write_all(b"@echo off\r\n").unwrap();
        z.start_file("custom-radios/stations.ini", o).unwrap();
        z.write_all(b"SHOULD NOT OVERWRITE EXISTING").unwrap();
        z.finish().unwrap();
        zp
    }

    fn make_larp_zip(dir: &Path, name: &str, version: &str, exe: &[u8]) -> PathBuf {
        let zp = dir.join(name);
        let mut z = zip::ZipWriter::new(fs::File::create(&zp).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        z.start_file("Larp/BUILD.txt", o).unwrap();
        z.write_all(format!("LARP v{version} (FULL - Windows NVIDIA (main))\r\n").as_bytes()).unwrap();
        z.start_file("Larp/bin/larp.exe", o).unwrap();
        z.write_all(exe).unwrap();
        z.start_file("Larp/mods.ini", o).unwrap();
        z.write_all(b"SHOULD NOT OVERWRITE").unwrap();
        z.finish().unwrap();
        zp
    }

    #[test]
    fn universal_dll_mods_survive_larp_update_and_preserve_user_data() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-univ-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::create_dir_all(dir.join("custom-radios")).unwrap();
        fs::create_dir_all(dir.join("data")).unwrap();
        fs::write(dir.join("BUILD.txt"), "LARP v1.2.3 (FULL - Windows NVIDIA (main))\r\n").unwrap();
        fs::write(dir.join("bin").join("larp.exe"), b"STOCK_123").unwrap();
        fs::write(dir.join("mods.ini"), "custom_radio.on = 1\n").unwrap();
        fs::write(dir.join("custom-radios").join("stations.ini"), "yeat\n").unwrap();
        fs::write(dir.join("data").join("save.dat"), b"MY_SAVE").unwrap();

        let l = find_layout(&dir).unwrap();
        let cat = built_in_catalog();
        let none = |_: &str, _: u64, _: u64| {};

        // Install universal mod DLLs — stock larp.exe stays untouched!
        install_zip(&none, &l, &cat, &make_universal_zip(&dir, "univ.zip", b"PAYLOAD_V1")).unwrap();
        assert_eq!(fs::read(dir.join("bin").join("larp.exe")).unwrap(), b"STOCK_123");
        assert_eq!(fs::read(dir.join("bin").join("xinput1_4.dll")).unwrap(), b"LOADER");
        assert_eq!(fs::read(dir.join("bin").join("bbc_mods.dll")).unwrap(), b"PAYLOAD_V1");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("custom_radio.dll")).unwrap(), b"CUSTOM_RADIO_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("chainsaw.dll")).unwrap(), b"CHAINSAW_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("car_wardrobe.dll")).unwrap(), b"CAR_WARDROBE_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("lucia_emotes.dll")).unwrap(), b"LUCIA_EMOTES_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("salon_plus.dll")).unwrap(), b"SALON_PLUS_PLUGIN");
        assert_eq!(fs::read(dir.join("mods").join("lucia_emotes").join("poses").join("01_tease_sway.panim")).unwrap(), b"PANM_STARTER");
        assert!(dir.join("custom-radios").join("Edit-Radio-Stations.cmd").is_file());
        // Existing user stations.ini must NOT be overwritten on install/update!
        assert_eq!(fs::read_to_string(dir.join("custom-radios").join("stations.ini")).unwrap(), "yeat\n");

        // Update LARP from v1.2.3 -> v1.2.4: larp.exe & BUILD.txt update, ALL mods + user data preserved!
        apply_larp_update_zip(&none, &l, &make_larp_zip(&dir, "larp124.zip", "1.2.4", b"STOCK_124")).unwrap();
        assert_eq!(fs::read(dir.join("bin").join("larp.exe")).unwrap(), b"STOCK_124");
        assert!(fs::read_to_string(dir.join("BUILD.txt")).unwrap().contains("v1.2.4"));
        assert_eq!(fs::read(dir.join("bin").join("xinput1_4.dll")).unwrap(), b"LOADER");
        assert_eq!(fs::read(dir.join("bin").join("bbc_mods.dll")).unwrap(), b"PAYLOAD_V1");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("custom_radio.dll")).unwrap(), b"CUSTOM_RADIO_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("chainsaw.dll")).unwrap(), b"CHAINSAW_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("car_wardrobe.dll")).unwrap(), b"CAR_WARDROBE_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("lucia_emotes.dll")).unwrap(), b"LUCIA_EMOTES_PLUGIN");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("salon_plus.dll")).unwrap(), b"SALON_PLUS_PLUGIN");
        assert_eq!(fs::read_to_string(dir.join("mods.ini")).unwrap(), "custom_radio.on = 1\n");
        assert_eq!(fs::read_to_string(dir.join("custom-radios").join("stations.ini")).unwrap(), "yeat\n");
        assert_eq!(fs::read(dir.join("data").join("save.dat")).unwrap(), b"MY_SAVE");

        // Restore cleanly removes mod DLLs without touching stock LARP v1.2.4 exe or custom-radios!
        restore_backup(&l).unwrap();
        assert_eq!(fs::read(dir.join("bin").join("larp.exe")).unwrap(), b"STOCK_124");
        assert!(!dir.join("bin").join("xinput1_4.dll").exists());
        assert!(!dir.join("bin").join("bbc_mods.dll").exists());
        assert!(!dir.join("bin").join("mods").join("custom_radio.dll").exists());
        assert!(!dir.join("bin").join("mods").join("chainsaw.dll").exists());
        assert!(!dir.join("bin").join("mods").join("car_wardrobe.dll").exists());
        assert!(!dir.join("bin").join("mods").join("lucia_emotes.dll").exists());
        assert!(!dir.join("bin").join("mods").join("salon_plus.dll").exists());
        assert!(dir.join("mods").join("lucia_emotes").join("poses").join("01_tease_sway.panim").is_file());
        assert!(dir.join("custom-radios").join("Edit-Radio-Stations.cmd").is_file());
        assert_eq!(fs::read_to_string(dir.join("custom-radios").join("stations.ini")).unwrap(), "yeat\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn restore_does_not_downgrade_updated_larp_exe() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-nodowngrade-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::write(dir.join("BUILD.txt"), "LARP v1.2.3 (FULL - Windows NVIDIA (main))\r\n").unwrap();
        fs::write(dir.join("bin").join("larp.exe"), b"STOCK_123").unwrap();
        let l = find_layout(&dir).unwrap();
        let cat = built_in_catalog();
        let none = |_: &str, _: u64, _: u64| {};

        // Simulate legacy modded exe install on v1.2.3.
        let zp = dir.join("legacy.zip");
        let mut z = zip::ZipWriter::new(fs::File::create(&zp).unwrap());
        z.start_file("bin/larp.exe", zip::write::SimpleFileOptions::default()).unwrap();
        z.write_all(b"MODDED_123").unwrap();
        z.finish().unwrap();
        install_zip(&none, &l, &cat, &zp).unwrap();
        assert_eq!(fs::read(dir.join(BACKUP_DIR).join("bin").join("larp.exe")).unwrap(), b"STOCK_123");

        // User manually updates folder to LARP v1.2.4.
        fs::write(dir.join("BUILD.txt"), "LARP v1.2.4 (FULL - Windows NVIDIA (main))\r\n").unwrap();
        fs::write(dir.join("bin").join("larp.exe"), b"STOCK_124").unwrap();

        // Clicking Restore must NOT overwrite v1.2.4 with v1.2.3!
        restore_backup(&l).unwrap();
        assert_eq!(fs::read(dir.join("bin").join("larp.exe")).unwrap(), b"STOCK_124");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn legacy_compiled_in_exe_migrates_automatically_to_stock_on_universal_install() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-migrate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::write(dir.join("BUILD.txt"), "LARP v1.2.3 (FULL - Windows NVIDIA (main))\r\n").unwrap();
        fs::write(dir.join("bin").join("larp.exe"), b"CLEAN_STOCK_123").unwrap();
        let l = find_layout(&dir).unwrap();
        let cat = built_in_catalog();
        let none = |_: &str, _: u64, _: u64| {};

        // 1) Simulate old legacy BBC Mod Manager installing a compiled-in modded larp.exe.
        let zp = dir.join("legacy.zip");
        let mut z = zip::ZipWriter::new(fs::File::create(&zp).unwrap());
        z.start_file("bin/larp.exe", zip::write::SimpleFileOptions::default()).unwrap();
        z.write_all(b"OLD_MODDED_EXE_WITH_BBC_PAUSE_ENTRIES_INSIDE").unwrap();
        z.finish().unwrap();
        install_zip(&none, &l, &cat, &zp).unwrap();
        assert!(exe_has_compiled_in_mods(&l.exe));

        // 2) Now upgrade via Universal zip: stock larp.exe MUST be restored automatically from bbc-backup!
        install_zip(&none, &l, &cat, &make_universal_zip(&dir, "univ.zip", b"PAYLOAD_V6")).unwrap();
        assert!(!exe_has_compiled_in_mods(&l.exe));
        assert_eq!(fs::read(&l.exe).unwrap(), b"CLEAN_STOCK_123");
        assert_eq!(fs::read(dir.join("bin").join("xinput1_4.dll")).unwrap(), b"LOADER");
        assert_eq!(fs::read(dir.join("bin").join("mods").join("custom_radio.dll")).unwrap(), b"CUSTOM_RADIO_PLUGIN");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn larpcity_v124_with_heap_shaders_is_recognized() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-v124-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin").join("shader-replace").join(OTHER_FAMILY_SHADERS)).unwrap();
        fs::write(dir.join("bin").join("larp.exe"), b"STOCK_124").unwrap();
        fs::write(dir.join("BUILD.txt"), "LarpCity v1.2.4 - Windows NVIDIA (FULL)\r\n").unwrap();
        let l = find_layout(&dir).unwrap();
        assert_eq!(larp_version(&build_line(&l)), Some((1, 2, 4)));
        let mut cat = built_in_catalog();
        cat.universal = Some(UniversalPackage {
            file: "bbc-mods-universal-0.5.1.zip".into(),
            sha256: "a".into(),
            size: 1,
            loader_sha256: "b".into(),
            payload_sha256: "c".into(),
            plugins: BTreeMap::new(),
            previous: vec![],
        });
        let c = check_launcher(&l, &cat);
        assert!(c.ok && c.universal && c.family == "LARP" && c.version.as_deref() == Some("1.2.4"), "{c:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn larp_release_picker_skips_linux_and_picks_windows() {
        let rels = vec![
            serde_json::json!({
                "tag_name": "v1.3.0-linux",
                "name": "LarpCity v1.3.0-linux - Linux/Proton (FULL)",
                "draft": false,
                "prerelease": false,
                "html_url": "https://github.com/larpcity/larp/releases/tag/v1.3.0-linux",
                "assets": [{
                    "name": "larp-v1.3.0-linux-FULL.zip",
                    "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.3.0-linux/larp-v1.3.0-linux-FULL.zip",
                    "size": 123456
                }]
            }),
            serde_json::json!({
                "tag_name": "v1.2.4",
                "name": "LarpCity v1.2.4 - Windows",
                "draft": false,
                "prerelease": false,
                "html_url": "https://github.com/larpcity/larp/releases/tag/v1.2.4",
                "assets": [
                    {
                        "name": "larp-v1.2.4-linux-FULL.zip",
                        "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.2.4/larp-v1.2.4-linux-FULL.zip",
                        "size": 111
                    },
                    {
                        "name": "larp-v1.2.4-windows-FULL.zip",
                        "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.2.4/larp-v1.2.4-windows-FULL.zip",
                        "size": 222
                    },
                    {
                        "name": "larp-v1.2.4-windows-AMD-FULL.zip",
                        "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.2.4/larp-v1.2.4-windows-AMD-FULL.zip",
                        "size": 333
                    }
                ]
            }),
        ];
        let picked = pick_latest_windows_larp(&rels).unwrap();
        assert_eq!(picked.tag, "v1.2.4");
        assert_eq!(picked.version, "1.2.4");
        assert_eq!(picked.nvidia_asset.as_ref().unwrap().name, "larp-v1.2.4-windows-FULL.zip");
        assert_eq!(picked.amd_asset.as_ref().unwrap().name, "larp-v1.2.4-windows-AMD-FULL.zip");
    }

    #[test]
    fn larp_release_picker_handles_combined_v130_multiplatform_release() {
        let rels = vec![serde_json::json!({
            "tag_name": "v1.3.0",
            "name": "LarpCity v1.3.0 - NVIDIA, AMD and Linux",
            "draft": false,
            "prerelease": false,
            "html_url": "https://github.com/larpcity/larp/releases/tag/v1.3.0",
            "assets": [
                {
                    "name": "larp-v1.3.0-amd-windows-amd-FULL.zip",
                    "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.3.0/larp-v1.3.0-amd-windows-amd-FULL.zip",
                    "size": 100
                },
                {
                    "name": "larp-v1.3.0-amd-windows-amd-UPDATE.zip",
                    "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.3.0/larp-v1.3.0-amd-windows-amd-UPDATE.zip",
                    "size": 90
                },
                {
                    "name": "larp-v1.3.0-linux-linux-FULL.zip",
                    "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.3.0/larp-v1.3.0-linux-linux-FULL.zip",
                    "size": 110
                },
                {
                    "name": "larp-v1.3.0-linux-linux-UPDATE.zip",
                    "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.3.0/larp-v1.3.0-linux-linux-UPDATE.zip",
                    "size": 95
                },
                {
                    "name": "larp-v1.3.0-windows-FULL.zip",
                    "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.3.0/larp-v1.3.0-windows-FULL.zip",
                    "size": 120
                },
                {
                    "name": "larp-v1.3.0-windows-UPDATE.zip",
                    "browser_download_url": "https://github.com/larpcity/larp/releases/download/v1.3.0/larp-v1.3.0-windows-UPDATE.zip",
                    "size": 105
                }
            ]
        })];
        let picked = pick_latest_windows_larp(&rels).unwrap();
        assert_eq!(picked.tag, "v1.3.0");
        assert_eq!(picked.version, "1.3.0");
        assert_eq!(picked.nvidia_asset.as_ref().unwrap().name, "larp-v1.3.0-windows-FULL.zip");
        assert_eq!(picked.amd_asset.as_ref().unwrap().name, "larp-v1.3.0-amd-windows-amd-FULL.zip");
    }

    #[test]
    fn merge_launch_ps1_preserves_fullscreen_vignette_env_and_args_idempotently() {
        let stock_new = concat!(
            "Get-ChildItem env:LARP_* | ForEach-Object { Remove-Item \"env:$($_.Name)\" }\r\n",
            "$env:LARP_CACHE_DIR = Join-Path $here 'cache'\r\n",
            "$env:LARP_DATA_DIR = Join-Path $here 'data'\r\n",
            "$env:LARP_FRAME_RATE = $opt['frame_rate']\r\n",
            "$env:LARP_DLSS_PATH = Join-Path $bin 'dlss'\r\n",
            "$env:LARP_FSR_PATH = Join-Path $bin 'fsr'\r\n",
            "$env:LARP_DS_TRIGGERS = '1'\r\n",
            "$env:LARP_PROMPTS = 'auto'\r\n",
            "$env:LARP_TRAINER = '1'\r\n",
            "# Optional: uncomment to enable MFGUnlocker or HDR10:\r\n",
            "# $env:LARP_MFG_UNLOCKER = '1'\r\n",
            "# $env:LARP_HDR = '1'\r\n",
            "$args_ = @('run', \"`\"$title`\"\", '--execute')\r\n",
            "if ($SeriesS) { $args_ += @('--console', 'series-s') }\r\n",
            "$args_ += '--'\r\n",
            "if (-not $Intro) { $args_ += '-skipToIIS' }\r\n",
        );

        // Unmodified stock script should stay byte-for-byte identical.
        assert_eq!(merge_launch_ps1(stock_new, stock_new), stock_new);

        // Customized player launch.ps1: fullscreen, stretch, no-vignette flag, HDR, preload threads,
        // overridden LARP_PROMPTS, commented-out LARP_TRAINER & env clear.
        let custom_old = concat!(
            "# Get-ChildItem env:LARP_* | ForEach-Object { Remove-Item \"env:$($_.Name)\" }\r\n",
            "$env:LARP_CACHE_DIR = \"$here\\cache\"\r\n",
            "$env:LARP_DATA_DIR = \"$here\\data\"\r\n",
            "$env:LARP_FRAME_RATE = $opt['frame_rate']\r\n",
            "$env:LARP_DS_TRIGGERS = '1'\r\n",
            "$env:LARP_PROMPTS = 'ps'\r\n",
            "# $env:LARP_TRAINER = '1'\r\n",
            "$env:LARP_HDR = '1'\r\n",
            "$env:LARP_DISPLAY_MODE = 'borderless'\r\n",
            "$env:LARP_STRETCH = '1'\r\n",
            "$env:LARP_PRELOAD_THREADS = 'max'\r\n",
            "$args_ = @('run', \"`\"$title`\"\", '--execute', '--fullscreen')\r\n",
            "$args_ += '--'\r\n",
            "if (-not $Intro) { $args_ += '-skipToIIS' }\r\n",
            "$args_ += '-noVignette'\r\n",
        );

        let merged = merge_launch_ps1(custom_old, stock_new);
        // Stock plumbing keeps the new Join-Path expression.
        assert!(merged.contains("$env:LARP_CACHE_DIR = Join-Path $here 'cache'"));
        assert!(!merged.contains("$env:LARP_CACHE_DIR = \"$here\\cache\""));
        // All user env customizations survive!
        assert!(merged.contains("$env:LARP_DISPLAY_MODE = 'borderless'"));
        assert!(merged.contains("$env:LARP_STRETCH = '1'"));
        assert!(merged.contains("$env:LARP_HDR = '1'"));
        assert!(merged.contains("$env:LARP_PRELOAD_THREADS = 'max'"));
        assert!(merged.contains("$env:LARP_PROMPTS = 'ps'"));
        // Commented-out stock lines stay commented out.
        assert!(merged.contains("# $env:LARP_TRAINER = '1' # preserved commented-out"));
        assert!(merged.contains("# Get-ChildItem env:LARP_*"));
        // Pre-'--' and post-'--' custom args stay in the right positions relative to '--'!
        let pos_fs = merged.find("$args_ += '--fullscreen'").expect("fullscreen flag preserved");
        let pos_sep = merged.find("$args_ += '--'").expect("separator present");
        let pos_vig = merged.find("$args_ += '-noVignette'").expect("noVignette flag preserved");
        assert!(pos_fs < pos_sep, "launcher flag must stay before '--'");
        assert!(pos_sep < pos_vig, "title flag must stay after '--'");
        // Merging a second time (next LARP update) must be completely idempotent!
        let merged2 = merge_launch_ps1(&merged, stock_new);
        assert_eq!(merged2, merged);
    }

    #[test]
    fn larp_update_preserves_custom_launch_scripts_and_merges_launch_ps1() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-settings-keep-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::write(dir.join("BUILD.txt"), "LARP v1.2.4 (FULL - Windows NVIDIA)\r\n").unwrap();
        fs::write(dir.join("bin").join("larp.exe"), b"STOCK_124").unwrap();
        fs::write(dir.join("options.ini"), "frame_rate = 60\nstream_budget = 4000\n").unwrap();
        fs::write(dir.join("series-x.cmd"), "@echo off\r\npowershell -File \"%~dp0bin\\launch.ps1\" -Intro %*\r\n").unwrap();
        fs::write(
            dir.join("bin").join("launch.ps1"),
            "$env:LARP_DISPLAY_MODE = 'borderless'\r\n$args_ = @('run', \"`\"$title`\"\", '--execute')\r\n$args_ += '--'\r\n$args_ += '-noVignette'\r\n",
        )
        .unwrap();

        let zp = dir.join("larp130.zip");
        let mut z = zip::ZipWriter::new(fs::File::create(&zp).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        z.start_file("Larp/BUILD.txt", o).unwrap();
        z.write_all(b"LarpCity v1.3.0 - Windows NVIDIA (FULL)\r\n").unwrap();
        z.start_file("Larp/bin/larp.exe", o).unwrap();
        z.write_all(b"STOCK_130").unwrap();
        z.start_file("Larp/options.ini", o).unwrap();
        z.write_all(b"frame_rate = 30\nstream_budget = default\n").unwrap();
        z.start_file("Larp/series-x.cmd", o).unwrap();
        z.write_all(b"@echo off\r\npowershell -File \"%~dp0bin\\launch.ps1\" %*\r\npause\r\n").unwrap();
        z.start_file("Larp/series-s.cmd", o).unwrap();
        z.write_all(b"@echo off\r\npowershell -File \"%~dp0bin\\launch.ps1\" -SeriesS %*\r\npause\r\n").unwrap();
        z.start_file("Larp/bin/launch.ps1", o).unwrap();
        z.write_all(
            b"$env:LARP_TRAINER = '1'\r\n# $env:LARP_HDR = '1'\r\n$args_ = @('run', \"`\"$title`\"\", '--execute')\r\n$args_ += '--'\r\nif (-not $Intro) { $args_ += '-skipToIIS' }\r\n",
        )
        .unwrap();
        z.finish().unwrap();

        let l = find_layout(&dir).unwrap();
        let none = |_: &str, _: u64, _: u64| {};
        apply_larp_update_zip(&none, &l, &zp).unwrap();

        // Existing options.ini and customized series-x.cmd are preserved; missing series-s.cmd is extracted.
        assert_eq!(fs::read_to_string(dir.join("options.ini")).unwrap(), "frame_rate = 60\nstream_budget = 4000\n");
        assert!(fs::read_to_string(dir.join("series-x.cmd")).unwrap().contains("-Intro"));
        assert!(dir.join("series-s.cmd").is_file());
        // launch.ps1 gets upstream updates AND keeps fullscreen + noVignette, plus backs up previous launch.ps1.
        let ps1 = fs::read_to_string(dir.join("bin").join("launch.ps1")).unwrap();
        assert!(ps1.contains("$env:LARP_TRAINER = '1'"));
        assert!(ps1.contains("$env:LARP_DISPLAY_MODE = 'borderless'"));
        assert!(ps1.contains("$args_ += '-noVignette'"));
        assert!(dir.join(BACKUP_DIR).join("launch.ps1.prev").is_file());

        // update-from-old-folder.cmd must not show up in start_scripts.
        fs::write(dir.join("update-from-old-folder.cmd"), "@echo off\n").unwrap();
        let scripts = start_scripts(&dir);
        assert!(scripts.contains(&"series-x.cmd".to_string()));
        assert!(!scripts.iter().any(|s| s.eq_ignore_ascii_case("update-from-old-folder.cmd")));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn mandy_game_dir_resolves_from_game_dir_txt_and_config() {
        let base = std::env::temp_dir().join(format!("bbc-mm-mandy-gd-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let larp_dir = base.join("Larp");
        let game_dir = base.join("the Xbox title");
        fs::create_dir_all(larp_dir.join("bin")).unwrap();
        fs::write(larp_dir.join("bin").join("larp.exe"), b"STOCK").unwrap();
        fs::create_dir_all(game_dir.join("data").join("ttdb").join("peds")).unwrap();
        fs::write(game_dir.join("data").join("ttdb").join("peds").join("ttdb_peds_1_3.ttpf"), b"DUMMY").unwrap();
        fs::write(larp_dir.join("game-dir.txt"), format!("# comment\r\n\"{}\"\r\n", game_dir.display())).unwrap();

        let layout = find_layout(&larp_dir).unwrap();
        assert_eq!(read_game_dir_txt(&layout), Some(game_dir.clone()));

        let cfg_empty = Config::default();
        assert_eq!(resolve_game_dir(&cfg_empty, Some(&layout)), Some(game_dir.clone()));

        let cfg_bad = Config { game_dir: Some(base.join("Missing")), ..Config::default() };
        assert_eq!(resolve_game_dir(&cfg_bad, Some(&layout)), Some(game_dir.clone()));

        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn detect_install_flags_missing_intimacy_packs() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-packs-check-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::write(dir.join("bin").join("larp.exe"), b"STOCK").unwrap();
        fs::write(dir.join("bin").join("xinput1_4.dll"), b"LOADER").unwrap();
        fs::write(dir.join("bin").join("bbc_mods.dll"), b"PAYLOAD").unwrap();
        let layout = find_layout(&dir).unwrap();
        let mut cat = built_in_catalog();
        cat.universal = Some(UniversalPackage {
            file: "bbc-mods-universal-0.7.9.zip".into(),
            sha256: "0".into(),
            size: 1,
            loader_sha256: sha256_file(&layout.loader_dll()).unwrap(),
            payload_sha256: sha256_file(&layout.payload_dll()).unwrap(),
            plugins: BTreeMap::new(),
            previous: vec![],
        });
        let app = App {
            config: Mutex::new(Config::default()),
            catalog: Mutex::new((cat.clone(), "test")),
            larp_release: Mutex::new(None),
            hashes: Mutex::new(HashMap::new()),
            compiled_mods: Mutex::new(HashMap::new()),
            mandy_patch: Mutex::new(None),
            pester_patch: Mutex::new(None),
            busy: Mutex::new(false),
        };

        // Missing packs -> NOT up to date!
        let (ver, mode, up) = detect_install(&app, &layout, &cat);
        assert_eq!(mode, Some("universal"));
        assert!(!up, "expected missing packs to mark install as not up-to-date");
        assert!(ver.unwrap_or_default().contains("missing animation packs"));

        // Present packs -> up to date!
        for pack in BUNDLED_INTIMACY_PACKS {
            let p = dir.join("mods").join("intimacy").join("packs").join(pack);
            fs::create_dir_all(&p).unwrap();
            fs::write(p.join("pack.json"), "{}").unwrap();
        }
        let (ver2, mode2, up2) = detect_install(&app, &layout, &cat);
        assert_eq!(mode2, Some("universal"));
        assert!(up2, "expected present packs to mark install as up-to-date");
        assert_eq!(ver2.as_deref(), Some(cat.version.as_str()));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vodka_flat_layout_detects_installs_switches_game_dir_and_restores_cleanly() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-vodka-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let game = dir.join("fake-game");
        fs::create_dir_all(game.join("data").join("ttdb").join("peds")).unwrap();
        fs::write(game.join("data").join("ttdb").join("peds").join("ttdb_peds_1_3.ttpf"), b"TTPF").unwrap();
        fs::create_dir_all(dir.join("shader-replace")).unwrap();
        fs::write(dir.join("vodka.exe"), b"VODKA_CORE").unwrap();
        // Make vodka-launcher.exe larger to verify launcher_exe_in explicitly prefers vodka.exe!
        fs::write(dir.join("vodka-launcher.exe"), vec![0u8; 4096]).unwrap();
        fs::write(dir.join("CHANGELOG.md"), "# Changelog\n\n## 0.6.3 - First menu input and reflections\n").unwrap();
        fs::write(
            dir.join("launcher-config.json"),
            serde_json::json!({ "gameDir": game.display().to_string() }).to_string(),
        )
        .unwrap();

        let l = find_layout(&dir).expect("vodka layout detected");
        assert_eq!(l.home, dir);
        assert_eq!(l.dir, dir);
        assert_eq!(l.exe, dir.join("vodka.exe"));
        assert!(is_vodka_layout(&l));
        assert_eq!(l.ini(), dir.join("mods.ini"), "flat layout mods.ini must stay inside vodka root");
        assert!(scripts_of(&l).iter().any(|s| s.eq_ignore_ascii_case("vodka-launcher.exe")));
        assert_eq!(resolve_game_dir(&Config::default(), Some(&l)), Some(game.clone()));

        let fake_rel = LarpRelease {
            tag: "v1.9.9".into(),
            version: "1.9.9".into(),
            html_url: "https://example.invalid".into(),
            nvidia_asset: None,
            amd_asset: None,
        };
        assert!(larp_update_for(&l, &fake_rel).is_none(), "never offer LARP updates on VODKA layout");

        let mut cat = built_in_catalog();
        cat.universal = Some(UniversalPackage {
            file: "bbc-mods-universal-0.7.10.zip".into(),
            sha256: "a".into(),
            size: 1,
            loader_sha256: "b".into(),
            payload_sha256: "c".into(),
            plugins: BTreeMap::new(),
            previous: vec![],
        });
        let c = check_launcher(&l, &cat);
        assert!(c.ok && c.universal && c.family == "VODKA" && c.version.as_deref() == Some("0.6.3"), "{c:?}");

        let none = |_: &str, _: u64, _: u64| {};
        install_zip(&none, &l, &cat, &make_universal_zip(&dir, "univ.zip", b"PAYLOAD_VODKA")).unwrap();
        assert_eq!(fs::read(dir.join("vodka.exe")).unwrap(), b"VODKA_CORE");
        assert_eq!(fs::read(dir.join("xinput1_4.dll")).unwrap(), b"LOADER");
        assert_eq!(fs::read(dir.join("bbc_mods.dll")).unwrap(), b"PAYLOAD_VODKA");
        assert_eq!(fs::read(dir.join("mods").join("custom_radio.dll")).unwrap(), b"CUSTOM_RADIO_PLUGIN");
        assert_eq!(fs::read(dir.join("mods").join("chainsaw.dll")).unwrap(), b"CHAINSAW_PLUGIN");
        assert_eq!(fs::read(dir.join("mods").join("car_wardrobe.dll")).unwrap(), b"CAR_WARDROBE_PLUGIN");
        assert_eq!(fs::read(dir.join("mods").join("lucia_emotes.dll")).unwrap(), b"LUCIA_EMOTES_PLUGIN");
        assert_eq!(fs::read(dir.join("mods").join("salon_plus.dll")).unwrap(), b"SALON_PLUS_PLUGIN");
        assert_eq!(fs::read(dir.join("mods").join("lucia_emotes").join("poses").join("01_tease_sway.panim")).unwrap(), b"PANM_STARTER");

        write_switch(&l.ini(), "Classic Mode", "classic_mode.free_combat", true).unwrap();
        assert_eq!(read_switches(&l.ini()).get("classic_mode.free_combat"), Some(&true));

        restore_backup(&l).unwrap();
        assert_eq!(fs::read(dir.join("vodka.exe")).unwrap(), b"VODKA_CORE");
        assert!(!dir.join("xinput1_4.dll").exists());
        assert!(!dir.join("bbc_mods.dll").exists());
        assert!(!dir.join("mods").join("custom_radio.dll").exists());
        assert!(!dir.join("mods").join("chainsaw.dll").exists());
        assert!(!dir.join("mods").join("car_wardrobe.dll").exists());
        assert!(!dir.join("mods").join("lucia_emotes.dll").exists());
        assert!(!dir.join("mods").join("salon_plus.dll").exists());
        assert!(dir.join("mods").join("lucia_emotes").join("poses").join("01_tease_sway.panim").is_file());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn discover_launchers_finds_both_larp_and_vodka_siblings() {
        let base = std::env::temp_dir().join(format!("bbc-mm-disc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        // Create 15 alphabetically-earlier LARP folders to prove LARP folders never starve VODKA!
        for i in 0..15 {
            let d = base.join(format!("aaa-larp-{i:02}")).join("Larp");
            fs::create_dir_all(d.join("bin")).unwrap();
            fs::write(d.join("bin").join("larp.exe"), b"LARP").unwrap();
            fs::write(d.join("BUILD.txt"), "LARP v1.3.0\n").unwrap();
        }
        let larp_dir = base.join("larp-130").join("Larp");
        let vodka_dir = base.join("vodka-063");
        fs::create_dir_all(larp_dir.join("bin")).unwrap();
        fs::write(larp_dir.join("bin").join("larp.exe"), b"LARP").unwrap();
        fs::write(larp_dir.join("BUILD.txt"), "LARP v1.3.0\n").unwrap();
        fs::create_dir_all(&vodka_dir).unwrap();
        fs::write(vodka_dir.join("vodka.exe"), b"VODKA").unwrap();
        fs::write(vodka_dir.join("vodka-launcher.exe"), b"VL").unwrap();
        fs::write(vodka_dir.join("CHANGELOG.md"), "# Changelog\n## 0.6.3\n").unwrap();

        let cfg = Config { root: Some(larp_dir.clone()), ..Config::default() };
        let found = discover_launchers(&cfg);
        assert!(
            found.iter().any(|d| d.family == "LARP" && Path::new(&d.path) == larp_dir && d.active),
            "expected LARP active: {found:?}"
        );
        assert!(
            found.iter().any(|d| d.family == "VODKA" && Path::new(&d.path) == vodka_dir && !d.active),
            "expected sibling VODKA discovered: {found:?}"
        );
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn visf_keybinds_preset_and_custom_roundtrip() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-visf-kb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("vodka.exe"), b"VODKA").unwrap();
        let layout = find_layout(&dir).expect("vodka layout");

        // Fresh VODKA layout defaults to vodka_safe (F5 modal, Backspace end, no F7/F10).
        let kb0 = read_visf_keybinds(&layout);
        assert_eq!(kb0.preset, "vodka_safe");
        assert_eq!(kb0.keys.get("open_modal").map(String::as_str), Some("F5"));
        assert_eq!(kb0.keys.get("end_scene").map(String::as_str), Some("Backspace"));
        assert!(!kb0.controller_swap_modifiers);

        // Apply vodka_tkl + swap controller modifiers and write.
        let mut kb1 = kb0.clone();
        kb1.keys = visf_preset_keys("vodka_tkl");
        kb1.pad = visf_pad_defaults(true);
        kb1.controller_swap_modifiers = true;
        write_visf_keybinds(&layout.intimacy_keys_ini(), &kb1).unwrap();
        let kb2 = read_visf_keybinds(&layout);
        assert_eq!(kb2.preset, "vodka_tkl");
        assert_eq!(kb2.pad_preset, "swapped");
        assert!(kb2.controller_swap_modifiers);
        assert_eq!(kb2.keys.get("nudge_forward").map(String::as_str), Some("Up"));
        assert_eq!(kb2.pad.get("pad_end_scene").map(String::as_str), Some("RB+B"));

        // Rebinding a single key + controller combo marks both presets custom.
        let mut kb3 = kb2.clone();
        kb3.keys.insert("quick_start".into(), "F4".into());
        kb3.keys.insert("next_pack".into(), "H".into());
        kb3.pad.insert("pad_spend_time".into(), "LB+Y".into());
        kb3.pad.insert("pad_send_home".into(), "LB+Back".into());
        write_visf_keybinds(&layout.intimacy_keys_ini(), &kb3).unwrap();
        let kb4 = read_visf_keybinds(&layout);
        assert_eq!(kb4.preset, "custom");
        assert_eq!(kb4.pad_preset, "custom");
        assert_eq!(kb4.keys.get("quick_start").map(String::as_str), Some("F4"));
        assert_eq!(kb4.keys.get("next_pack").map(String::as_str), Some("H"));
        assert_eq!(kb4.pad.get("pad_spend_time").map(String::as_str), Some("LB+Y"));
        assert_eq!(kb4.pad.get("pad_send_home").map(String::as_str), Some("LB+Back"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn radio_editor_files_and_powershell_resolution_work() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-radio-ed & (test)-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (cmd_path, ps1_path) = ensure_radio_editor_files(&dir).expect("write editor files");
        assert!(cmd_path.is_file(), "Edit-Radio-Stations.cmd written");
        assert!(ps1_path.is_file(), "tools/radio-editor.ps1 written");
        assert!(dir.join("custom-radios").join("HOW-TO-ADD-MUSIC.txt").is_file());

        // Embedded radio-editor.ps1 must keep its UTF-8 BOM so Windows PowerShell 5.1 parses UTF-8 cleanly.
        let ps1_bytes = fs::read(&ps1_path).unwrap();
        assert!(ps1_bytes.starts_with(&[0xEF, 0xBB, 0xBF]), "radio-editor.ps1 must have UTF-8 BOM");

        let ps_exe = resolve_powershell_exe();
        assert!(!ps_exe.as_os_str().is_empty());
        assert!(
            ps_exe.to_string_lossy().to_ascii_lowercase().ends_with("powershell.exe"),
            "unexpected powershell path: {}",
            ps_exe.display()
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn detect_install_flags_outdated_payload_or_missing_vi_body_for_auto_update() {
        let dir = std::env::temp_dir().join(format!("bbc-mm-detect-outdated-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("mods")).unwrap();
        fs::write(dir.join("vodka.exe"), b"VODKA").unwrap();
        fs::write(dir.join("xinput1_4.dll"), b"OLD_LOADER").unwrap();
        fs::write(dir.join("bbc_mods.dll"), b"OLD_PAYLOAD_0710").unwrap();
        fs::write(dir.join("mods").join("custom_radio.dll"), b"OLD_RADIO").unwrap();
        // Deliberately omit `mods/vi_body.dll` and `mods/chainsaw.dll` (matching an older v0.7.10 install).

        let layout = find_layout(&dir).unwrap();
        let mut cat = built_in_catalog();

        // 1) Even with built-in catalog (`universal = None`), missing `vi_body.dll` must NEVER claim up_to_date!
        let app = App {
            config: Mutex::new(Config::default()),
            catalog: Mutex::new((cat.clone(), "built-in")),
            larp_release: Mutex::new(None),
            hashes: Mutex::new(HashMap::new()),
            compiled_mods: Mutex::new(HashMap::new()),
            mandy_patch: Mutex::new(None),
            pester_patch: Mutex::new(None),
            busy: Mutex::new(false),
        };
        let (inst_bi, mode_bi, ok_bi) = detect_install(&app, &layout, &cat);
        assert_eq!(inst_bi.as_deref(), Some("outdated"));
        assert_eq!(mode_bi, Some("universal"));
        assert!(!ok_bi);

        // 2) With online `universal` catalog (where `previous` is empty), outdated DLLs must return
        //    `"outdated"` (not `"custom"`) with `up_to_date = false` so auto-update replaces them!
        let mut plugins = BTreeMap::new();
        plugins.insert("mods/custom_radio.dll".into(), "aaaa".into());
        plugins.insert("mods/chainsaw.dll".into(), "bbbb".into());
        plugins.insert("mods/vi_body.dll".into(), "cccc".into());
        plugins.insert("mods/car_wardrobe.dll".into(), "dddd".into());
        plugins.insert("mods/lucia_emotes.dll".into(), "eeee".into());
        plugins.insert("mods/salon_plus.dll".into(), "ffff".into());
        cat.universal = Some(UniversalPackage {
            file: "bbc-mods-universal-0.7.29.zip".into(),
            sha256: "0000".into(),
            size: 1234,
            loader_sha256: "1111".into(),
            payload_sha256: "2222".into(),
            plugins,
            previous: Vec::new(),
        });
        let (inst_on, mode_on, ok_on) = detect_install(&app, &layout, &cat);
        assert_eq!(inst_on.as_deref(), Some("outdated"));
        assert_eq!(mode_on, Some("universal"));
        assert!(!ok_on);

        let _ = fs::remove_dir_all(&dir);
    }
}
