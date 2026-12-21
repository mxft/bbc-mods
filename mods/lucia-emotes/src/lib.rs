//! Lucia Native Emote, Twerk & Seductive Pose Wheel (`mods\lucia_emotes.dll`).
//!
//! Universal VODKA + LARP plugin DLL exporting `bbc_mod_init(base, tls_index)`.
//! Works strictly for **Lucia & Female Character Swaps** (Mandy, Vicki, etc. — never Jason),
//! integrating natively into GTA 6's radial wheel (`SCRN_HudQuickSelect`), native `anim.rpf`
//! clip streaming (`TASK_SCRIPTED_ANIMATION`), custom solo `.panim` poses (`crSkeleton::Update` +
//! live breast/butt physics + VI CBBE scale preservation), native `FaceEngine` expressions,
//! native `CUiPrompt` bottom-right controls, and Pause Menu > Mod Settings > `Lucia Emotes`.

mod catalog;
mod config;
mod detour;
mod face;
mod icons;
mod math;
mod panim_driver;
mod prompt;
mod rva;
mod sdk;
mod tab_pill;
mod wheel;

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_A, VK_D, VK_S, VK_W};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use crate::catalog::{NativeClip, SlotKind, WHEEL_SLOTS};
use crate::face::FaceMood;
use crate::rva::{
    ENTRY_UNLOCK, RVA_NATIVES_LOCK, RVA_UNLOCK, base, clear_ped_tasks_immediately_real_locked,
    clear_ped_tasks_real_locked, does_anim_dict_exist_locked, entity_skeleton, entity_world_pos,
    entity_yaw, freeze_entity_locked, get_anim_clip_locked, has_anim_dict_loaded_locked,
    has_current_script_handler_locked, is_blocking_ui_open, is_ped_dead_or_dying, is_ped_live,
    is_playable_female_ped, local_player_ped, ped_current_vehicle, request_anim_dict_locked,
    stop_anim_task_locked, task_scripted_anim_locked,
};
use crate::sdk::CValuesPush;

static START_TIME: OnceLock<Instant> = OnceLock::new();
static INITIALIZED: AtomicBool = AtomicBool::new(false);
static ORIG_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static LAST_TICK_MS: AtomicU64 = AtomicU64::new(0);
static WAITING_FOR_HANDLER: AtomicBool = AtomicBool::new(false);
static LAST_CLOCK_MS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static IN_TICK: Cell<bool> = const { Cell::new(false) };
}

pub fn now_ms() -> u64 {
    START_TIME.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// ============================================================================
// Lightweight XInput Left-Stick Polling (for Controller Move-to-Cancel)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XInputGamepad {
    buttons: u16,
    left_trigger: u8,
    right_trigger: u8,
    thumb_lx: i16,
    thumb_ly: i16,
    thumb_rx: i16,
    thumb_ry: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XInputState {
    packet_number: u32,
    gamepad: XInputGamepad,
}

type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;
static XINPUT_FN: OnceLock<Option<XInputGetStateFn>> = OnceLock::new();

fn poll_left_stick_moved() -> bool {
    let f = *XINPUT_FN.get_or_init(|| {
        for dll in [b"xinput1_4.dll\0".as_slice(), b"xinput1_3.dll\0", b"xinput9_1_0.dll\0"] {
            unsafe {
                let h = LoadLibraryA(dll.as_ptr());
                if !h.is_null() {
                    if let Some(p) = GetProcAddress(h, b"XInputGetState\0".as_ptr()) {
                        return Some(std::mem::transmute(p));
                    }
                }
            }
        }
        None
    });
    let Some(f) = f else {
        return false;
    };
    for idx in 0..4u32 {
        let mut st = XInputState::default();
        if unsafe { f(idx, &mut st) } == 0 {
            let lx = st.gamepad.thumb_lx as i32;
            let ly = st.gamepad.thumb_ly as i32;
            if lx * lx + ly * ly > 15_000 * 15_000 {
                return true;
            }
            return false;
        }
    }
    false
}

fn is_game_foreground() -> bool {
    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_null() {
        return false;
    }
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    pid == unsafe { GetCurrentProcessId() }
}

fn poll_wasd_held() -> bool {
    if !is_game_foreground() {
        return false;
    }
    unsafe {
        (GetAsyncKeyState(VK_W as i32) as u16 & 0x8000) != 0
            || (GetAsyncKeyState(VK_A as i32) as u16 & 0x8000) != 0
            || (GetAsyncKeyState(VK_S as i32) as u16 & 0x8000) != 0
            || (GetAsyncKeyState(VK_D as i32) as u16 & 0x8000) != 0
    }
}

// ============================================================================
// Dual Emote Playback State Machine (Native `anim.rpf` + Custom `.panim`)
// ============================================================================

#[derive(Clone)]
struct PendingNativeReq {
    dict_hash: u32,
    clip_hash: u32,
    dict_name: &'static str,
    clip_name: &'static str,
    label: &'static str,
    looping: bool,
    requested_ms: u64,
    dict_requested: bool,
    attempts_left: usize,
}

enum ActiveEmote {
    None,
    Native {
        slot: usize,
        var_idx: usize,
        label: String,
        started_ms: u64,
        active_clip: Option<(u32, u32)>,
        pending: Option<PendingNativeReq>,
    },
    SoloPanim {
        slot: usize,
        var_idx: usize,
        label: String,
        started_ms: u64,
        ped: usize,
    },
}

static ACTIVE_EMOTE: Mutex<ActiveEmote> = Mutex::new(ActiveEmote::None);

pub fn is_slot_currently_playing(slot: usize) -> bool {
    let Ok(g) = ACTIVE_EMOTE.lock() else {
        return false;
    };
    match *g {
        ActiveEmote::Native { slot: s, .. } | ActiveEmote::SoloPanim { slot: s, .. } => s == slot,
        ActiveEmote::None => false,
    }
}

unsafe fn stop_active_emote_locked(ped: Option<usize>) {
    let prev = {
        let Ok(mut g) = ACTIVE_EMOTE.lock() else {
            return;
        };
        WAITING_FOR_HANDLER.store(false, Ordering::Release);
        std::mem::replace(&mut *g, ActiveEmote::None)
    };
    face::set_active(false, 0);
    match prev {
        ActiveEmote::None => {}
        ActiveEmote::Native { active_clip, label, .. } => {
            if let Some(p) = ped.filter(|&p| is_ped_live(p)) {
                if let Some((dh, ch)) = active_clip {
                    unsafe { stop_anim_task_locked(p, dh, ch, 0.30) };
                }
                unsafe { clear_ped_tasks_real_locked(p) };
            }
            sdk::log(&format!("lucia_emotes: stopped native emote '{label}'"));
        }
        ActiveEmote::SoloPanim { ped: locked_ped, label, .. } => {
            panim_driver::stop();
            let p = if is_ped_live(locked_ped) {
                Some(locked_ped)
            } else {
                ped.filter(|&p| is_ped_live(p))
            };
            if let Some(p) = p {
                unsafe {
                    freeze_entity_locked(p, false);
                    clear_ped_tasks_immediately_real_locked(p, true);
                }
            }
            sdk::log(&format!("lucia_emotes: stopped solo .panim pose '{label}'"));
        }
    }
}

unsafe fn start_pick_locked(ped: usize, slot: usize, var_idx: usize, now: u64) {
    let def = WHEEL_SLOTS[slot % 8];
    match def.kind {
        SlotKind::StopEmote => {
            unsafe { stop_active_emote_locked(Some(ped)) };
        }
        SlotKind::CycleMood => {
            let m = FaceMood::from_usize(var_idx);
            face::set_mood(m);
            config::DEFAULT_MOOD_IDX.store(m as usize, Ordering::Release);
            config::save();
            sdk::log(&format!("lucia_emotes: facial mood set to '{}'", m.label()));
        }
        SlotKind::Native(clips) => {
            if clips.is_empty() {
                return;
            }
            let idx = var_idx % clips.len();
            let clip = clips[idx];
            // Cleanly stop any solo `.panim` first (unfreezing Lucia!) before dispatching native clip.
            if panim_driver::is_active() {
                unsafe { stop_active_emote_locked(Some(ped)) };
            } else {
                // Stop previous native clip softly if different.
                if let Ok(g) = ACTIVE_EMOTE.lock() {
                    if let ActiveEmote::Native { active_clip: Some((dh, ch)), .. } = *g {
                        unsafe { stop_anim_task_locked(ped, dh, ch, 0.25) };
                    }
                }
            }
            if let Some(skel) = entity_skeleton(ped) {
                face::set_active(true, skel);
            }
            if let Ok(mut g) = ACTIVE_EMOTE.lock() {
                *g = ActiveEmote::Native {
                    slot,
                    var_idx: idx,
                    label: clip.label.to_string(),
                    started_ms: now,
                    active_clip: None,
                    pending: Some(PendingNativeReq {
                        dict_hash: clip.dict_hash(),
                        clip_hash: clip.clip_hash(),
                        dict_name: clip.dict,
                        clip_name: clip.clip,
                        label: clip.label,
                        looping: clip.looping,
                        requested_ms: now,
                        dict_requested: false,
                        attempts_left: clips.len(),
                    }),
                };
            }
            sdk::log(&format!(
                "lucia_emotes: queued native emote '{}' ({} / {})",
                clip.label, clip.dict, clip.clip
            ));
        }
        SlotKind::CustomPanim => {
            let n = catalog::custom_pose_count();
            if n == 0 {
                sdk::log("lucia_emotes: no custom .panim poses found in mods\\lucia_emotes\\poses\\");
                return;
            }
            let idx = var_idx % n;
            let Some(pose) = catalog::custom_pose_clone(idx) else {
                return;
            };
            let was_panim = panim_driver::is_active();
            if !was_panim {
                unsafe { stop_active_emote_locked(Some(ped)) };
                unsafe { clear_ped_tasks_immediately_real_locked(ped, true) };
            }
            let Some(pos) = entity_world_pos(ped) else {
                return;
            };
            let yaw = entity_yaw(ped);
            if !was_panim {
                unsafe { freeze_entity_locked(ped, true) };
            }
            if panim_driver::start_pose(ped, pos, yaw, &pose, was_panim) {
                if let Some(skel) = entity_skeleton(ped) {
                    face::set_active(true, skel);
                }
                if let Ok(mut g) = ACTIVE_EMOTE.lock() {
                    *g = ActiveEmote::SoloPanim {
                        slot,
                        var_idx: idx,
                        label: pose.label.clone(),
                        started_ms: now,
                        ped,
                    };
                }
                sdk::log(&format!(
                    "lucia_emotes: playing solo .panim pose '{}' ({}, {} frames @ {:.1} fps, anchor=({:.2}, {:.2}, {:.2}), yaw={:.2})",
                    pose.label, pose.file_name, pose.frame_count, pose.fps, pos.x, pos.y, pos.z, yaw
                ));
            } else {
                if !was_panim {
                    unsafe { freeze_entity_locked(ped, false) };
                }
                sdk::log(&format!("lucia_emotes: FAILED to start solo .panim '{}'", pose.label));
            }
        }
    }
}

unsafe fn pump_native_stream_locked(ped: usize, now: u64) {
    let mut skip_to: Option<(usize, usize, NativeClip, usize)> = None;
    {
        let Ok(mut g) = ACTIVE_EMOTE.lock() else {
            return;
        };
        let ActiveEmote::Native { slot, var_idx, active_clip, pending, .. } = &mut *g else {
            return;
        };
        let Some(req) = pending.as_mut() else {
            return;
        };
        if !unsafe { has_current_script_handler_locked() } {
            if now.saturating_sub(req.requested_ms) >= 2_500 {
                sdk::log(&format!("lucia_emotes: no script handler for '{}' - cancelled", req.label));
                *g = ActiveEmote::None;
                WAITING_FOR_HANDLER.store(false, Ordering::Release);
                face::set_active(false, 0);
            } else {
                WAITING_FOR_HANDLER.store(true, Ordering::Release);
            }
            return;
        }
        WAITING_FOR_HANDLER.store(false, Ordering::Release);
        let mut advance = false;
        let mut dispatched_ok = false;
        if !req.dict_requested {
            if !unsafe { does_anim_dict_exist_locked(req.dict_hash) } {
                sdk::log(&format!(
                    "lucia_emotes: anim dict '{}' ({:#010x}) not found — skipping",
                    req.dict_name, req.dict_hash
                ));
                advance = true;
            } else {
                unsafe { request_anim_dict_locked(req.dict_hash) };
                req.dict_requested = true;
                req.requested_ms = now;
                sdk::log(&format!("lucia_emotes: requested anim dict '{}'", req.dict_name));
            }
        } else if unsafe { has_anim_dict_loaded_locked(req.dict_hash) } {
            let clip_ptr = unsafe { get_anim_clip_locked(req.dict_hash, req.clip_hash) };
            if clip_ptr == 0 {
                sdk::log(&format!(
                    "lucia_emotes: clip '{}' missing inside '{}' — skipping",
                    req.clip_name, req.dict_name
                ));
                advance = true;
            } else {
                let flags1 = if req.looping { 1u64 } else { 0u64 };
                if unsafe {
                    task_scripted_anim_locked(ped, req.dict_hash, req.clip_hash, -1, flags1, 0, 0.25, 0.30)
                }
                .is_some()
                {
                    *active_clip = Some((req.dict_hash, req.clip_hash));
                    sdk::log(&format!(
                        "lucia_emotes: playing native clip '{}' ({} / {})",
                        req.label, req.dict_name, req.clip_name
                    ));
                    dispatched_ok = true;
                } else if now.saturating_sub(req.requested_ms) >= 2_500 {
                    sdk::log(&format!("lucia_emotes: failed to dispatch '{}' - skipping", req.label));
                    advance = true;
                }
            }
        } else if now.saturating_sub(req.requested_ms) >= 2_500 {
            sdk::log(&format!(
                "lucia_emotes: timed out streaming '{}' — skipping",
                req.dict_name
            ));
            advance = true;
        }

        let rem_next = req.attempts_left.saturating_sub(1);
        if dispatched_ok {
            *pending = None;
        } else if advance {
            if rem_next > 0 {
                if let SlotKind::Native(clips) = WHEEL_SLOTS[*slot % 8].kind {
                    if !clips.is_empty() {
                        let next_i = (*var_idx + 1) % clips.len();
                        skip_to = Some((*slot, next_i, clips[next_i], rem_next));
                    }
                }
            }
            *pending = None;
        }
    }

    if let Some((slot, next_i, clip, rem)) = skip_to {
        if let Ok(mut g) = ACTIVE_EMOTE.lock() {
            if let ActiveEmote::Native { var_idx, label, pending, .. } = &mut *g {
                *var_idx = next_i;
                *label = clip.label.to_string();
                *pending = Some(PendingNativeReq {
                    dict_hash: clip.dict_hash(),
                    clip_hash: clip.clip_hash(),
                    dict_name: clip.dict,
                    clip_name: clip.clip,
                    label: clip.label,
                    looping: clip.looping,
                    requested_ms: now,
                    dict_requested: false,
                    attempts_left: rem,
                });
            }
        }
        let _ = slot;
    }
}

#[test]
fn pending_native_retries_without_handler_until_cancel_or_timeout() {
    assert_eq!(base(), 0);
    unsafe {
        start_pick_locked(0, 1, 6, 100);
        pump_native_stream_locked(0, 101);
        assert!(WAITING_FOR_HANDLER.load(Ordering::Acquire));
        stop_active_emote_locked(None);
        assert!(!WAITING_FOR_HANDLER.load(Ordering::Acquire));

        start_pick_locked(0, 0, 1, 200);
        pump_native_stream_locked(0, 201);
        assert!(is_slot_currently_playing(0));
        pump_native_stream_locked(0, 2700);
        assert!(!WAITING_FOR_HANDLER.load(Ordering::Acquire));
        assert!(!is_slot_currently_playing(0));
    }
}

fn eligible_for_emote(p: usize) -> bool {
    config::enabled()
        && is_playable_female_ped(p)
        && !is_ped_dead_or_dying(p)
        && ped_current_vehicle(p).is_none()
        && !is_blocking_ui_open()
}

unsafe fn tick_script_thread_locked(now: u64) {
    // Always advance solo `.panim` animation clock smoothly.
    let prev_clock = LAST_CLOCK_MS.swap(now, Ordering::Relaxed);
    if prev_clock != 0 && panim_driver::is_active() {
        let dt = (now.saturating_sub(prev_clock) as f32) * 0.001;
        panim_driver::advance_clock(dt);
    }

    wheel::tick_safety_locked(now);

    let player = local_player_ped();
    let eligible_ped = player.filter(|&p| eligible_for_emote(p));

    wheel::set_can_open(eligible_ped.is_some());

    // Stop any active emote cleanly if player dies, enters a vehicle, switches to Jason, or disables mod.
    let is_emoting = !matches!(*ACTIVE_EMOTE.lock().unwrap_or_else(|e| e.into_inner()), ActiveEmote::None);
    if is_emoting && eligible_ped.is_none() {
        unsafe { stop_active_emote_locked(player) };
        unsafe { prompt::update_locked(false, "", false, "", false) };
        return;
    }

    let Some(ped) = eligible_ped else {
        unsafe { prompt::update_locked(false, "", false, "", false) };
        return;
    };

    // Consume any newly picked Emote Wheel slot!
    if let Some((slot, var_idx)) = wheel::take_pending_pick() {
        unsafe { start_pick_locked(ped, slot, var_idx, now) };
    }

    unsafe { pump_native_stream_locked(ped, now) };

    // Read current active emote metadata for native `CUiPrompt` HUD & move-to-cancel.
    let active_info: Option<(usize, usize, u64)> = {
        let Ok(g) = ACTIVE_EMOTE.lock() else {
            return;
        };
        match *g {
            ActiveEmote::Native { slot, var_idx, started_ms, .. }
            | ActiveEmote::SoloPanim { slot, var_idx, started_ms, .. } => {
                Some((slot, var_idx, started_ms))
            }
            ActiveEmote::None => None,
        }
    };

    if let Some((slot, _var_idx, started_ms)) = active_info {
        // Keep facial expression target skeleton synced in case of outfit/skeleton rebuild.
        if let Some(skel) = entity_skeleton(ped) {
            face::set_active(true, skel);
        }

        // Smooth movement cancel after 650 ms grace period (strictly while wheel isn't held open).
        if config::move_to_cancel()
            && !wheel::is_emote_wheel_active()
            && now.saturating_sub(started_ms) >= 650
            && (poll_wasd_held() || poll_left_stick_moved())
        {
            unsafe { stop_active_emote_locked(Some(ped)) };
            unsafe { prompt::update_locked(false, "", false, "", false) };
            return;
        }

        let n_vars = catalog::variant_count(slot);
        let show_hud = !wheel::is_emote_wheel_active();
        let next_lbl = format!(
            "Next {} ({}/{})",
            WHEEL_SLOTS[slot % 8].category,
            wheel::get_variant(slot) + 1,
            n_vars
        );
        let mood_lbl = format!("Mood: {}", face::mood().label());
        let ev = unsafe {
            prompt::update_locked(
                show_hud && n_vars > 1,
                &next_lbl,
                show_hud && config::expressions_enabled(),
                &mood_lbl,
                show_hud,
            )
        };
        if ev.stop_emote {
            unsafe { stop_active_emote_locked(Some(ped)) };
        } else if ev.next_variant && n_vars > 1 {
            let next_v = wheel::step_variant(slot, 1);
            unsafe { start_pick_locked(ped, slot, next_v, now) };
        } else if ev.cycle_mood {
            let m = face::cycle_mood();
            config::DEFAULT_MOOD_IDX.store(m as usize, Ordering::Release);
            config::save();
            sdk::log(&format!("lucia_emotes: cycled facial mood -> '{}'", m.label()));
        }
    } else {
        unsafe { prompt::update_locked(false, "", false, "", false) };
    }
}

// ============================================================================
// Script-Thread Unlock Hook (`RVA_UNLOCK` `0x04D9_DAB0`)
// ============================================================================

extern "win64" fn hook_unlock(lock_ptr: usize) {
    let b = base();
    if b != 0 && lock_ptr == b + RVA_NATIVES_LOCK {
        // Wheel redraws run immediately on the wheel script thread without 16ms throttling!
        wheel::redraw_if_needed_locked();

        let now = now_ms();
        let prev = LAST_TICK_MS.load(Ordering::Relaxed);
        let full_tick = now.saturating_sub(prev) >= 16
            && LAST_TICK_MS
                .compare_exchange(prev, now, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok();
        if full_tick || WAITING_FOR_HANDLER.load(Ordering::Acquire) {
            let entered = IN_TICK.with(|c| {
                if c.get() {
                    false
                } else {
                    c.set(true);
                    true
                }
            });
            if entered {
                if full_tick {
                    unsafe { tick_script_thread_locked(now) };
                } else if unsafe { has_current_script_handler_locked() } {
                    // The first unlock of a frame can lack a script handler. Retry only streaming.
                    if let Some(ped) = local_player_ped().filter(|&p| eligible_for_emote(p)) {
                        unsafe { pump_native_stream_locked(ped, now) };
                    } else {
                        WAITING_FOR_HANDLER.store(false, Ordering::Release);
                    }
                }
                IN_TICK.with(|c| c.set(false));
            }
        }
    }

    let orig = ORIG_UNLOCK.load(Ordering::Acquire);
    if orig != 0 {
        let f: extern "win64" fn(usize) = unsafe { std::mem::transmute(orig) };
        f(lock_ptr);
    }
}

// ============================================================================
// Pause Menu -> Mod Settings -> "Lucia Emotes" Registration
// ============================================================================

const GROUP: &str = "Lucia Emotes";

extern "C" fn cb_enabled_get() -> bool {
    config::enabled()
}
extern "C" fn cb_enabled_set(v: bool) {
    config::ENABLED.store(v, Ordering::Release);
    config::save();
}

extern "C" fn cb_mood_values(ctx: *mut c_void, push: CValuesPush) {
    for i in 0..5 {
        let s = FaceMood::from_usize(i).label();
        push(ctx, s.as_ptr(), s.len());
    }
}
extern "C" fn cb_mood_get() -> usize {
    face::mood() as usize
}
extern "C" fn cb_mood_set(v: usize) {
    let m = FaceMood::from_usize(v);
    face::set_mood(m);
    config::DEFAULT_MOOD_IDX.store(m as usize, Ordering::Release);
    config::save();
}

extern "C" fn cb_expr_get() -> bool {
    config::expressions_enabled()
}
extern "C" fn cb_expr_set(v: bool) {
    config::EXPRESSIONS_ENABLED.store(v, Ordering::Release);
    config::save();
}

extern "C" fn cb_move_cancel_get() -> bool {
    config::move_to_cancel()
}
extern "C" fn cb_move_cancel_set(v: bool) {
    config::MOVE_TO_CANCEL.store(v, Ordering::Release);
    config::save();
}

extern "C" fn cb_jiggle_get() -> i32 {
    config::panim_jiggle_strength()
}
extern "C" fn cb_jiggle_set(v: i32) {
    config::PANIM_JIGGLE_STRENGTH.store(
        v.clamp(config::PANIM_JIGGLE_MIN, config::PANIM_JIGGLE_MAX),
        Ordering::Release,
    );
    config::save();
}

extern "C" fn cb_reload_get() -> bool {
    false
}
extern "C" fn cb_reload_set(v: bool) {
    if v {
        let n = catalog::reload_custom_poses();
        sdk::log(&format!("lucia_emotes: hot-reloaded {n} custom .panim pose(s) from Mod Settings"));
    }
}

fn register_mod_settings() {
    if !sdk::has_mod_settings_sdk() {
        return;
    }
    sdk::register_switch(
        GROUP,
        "lucia_emotes.enabled",
        "Enable Lucia Emotes Tab",
        "Adds a native EMOTES tab to the loadout wheel (WEAPONS | ITEMS | EMOTES | CLOTHES via Q / RB) for Lucia and female character swaps.",
        cb_enabled_get,
        cb_enabled_set,
    );
    sdk::register_choice(
        GROUP,
        "lucia_emotes.default_mood",
        "Facial Expression Mood",
        "Native FaceEngine expression layered on Lucia during emotes and poses (also cycleable live with X).",
        cb_mood_values,
        cb_mood_get,
        cb_mood_set,
    );
    sdk::register_switch(
        GROUP,
        "lucia_emotes.expressions",
        "Enable Facial Expressions",
        "Layers seductive FaceEngine expressions (Flirty Smile, Lip Bite, Kissy Face, Sultry Gaze) while emoting.",
        cb_expr_get,
        cb_expr_set,
    );
    sdk::register_switch(
        GROUP,
        "lucia_emotes.move_to_cancel",
        "Move to Cancel Emote",
        "Automatically blends out of any active emote or pose when you press WASD or push the left stick.",
        cb_move_cancel_get,
        cb_move_cancel_set,
    );
    sdk::register_slider(
        GROUP,
        "lucia_emotes.panim_jiggle",
        "Custom .panim Jiggle Strength",
        "Live spring-damper breast and buttock physics strength during Custom .panim solo poses (0% = off, 100% = default, 200% = max).",
        config::PANIM_JIGGLE_MIN,
        config::PANIM_JIGGLE_MAX,
        config::PANIM_JIGGLE_STEP,
        "%",
        Some(config::PANIM_JIGGLE_DEFAULT),
        cb_jiggle_get,
        cb_jiggle_set,
    );
    sdk::register_switch(
        GROUP,
        "lucia_emotes.reload_poses",
        "Reload Custom .panim Poses",
        "Hot-reloads all solo .panim files from mods\\lucia_emotes\\poses\\ right away.",
        cb_reload_get,
        cb_reload_set,
    );
}

// ============================================================================
// Universal Plugin Entry Point (`bbc_mod_init`)
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn bbc_mod_init(base_addr: usize, tls_index: u32) {
    if INITIALIZED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = START_TIME.set(Instant::now());
    rva::BASE.store(base_addr, Ordering::Release);
    let has_sdk = sdk::init(tls_index);
    sdk::log(&format!(
        "lucia_emotes: v0.1.1 initializing (base={base_addr:#x}, tls_index={tls_index}, bbc_sdk={has_sdk}, data_dir={})",
        sdk::data_dir().display()
    ));

    let prologues_ok = rva::verify_prologues(base_addr);
    if !prologues_ok {
        sdk::log("lucia_emotes: one or more prologues mismatched — check game build 1.0.2.1");
    }

    config::load();
    let custom_n = catalog::reload_custom_poses();

    let mut placed = 0usize;
    match unsafe {
        detour::detour_or_chain(
            base_addr + RVA_UNLOCK,
            ENTRY_UNLOCK,
            &[],
            hook_unlock as *const () as usize,
            &ORIG_UNLOCK,
        )
    } {
        Ok(mode) => {
            placed += 1;
            sdk::log(&format!("lucia_emotes: hooked Unlock +{RVA_UNLOCK:#010x} ({mode})"));
        }
        Err(e) => sdk::log(&format!("lucia_emotes: FAILED Unlock: {e}")),
    }

    placed += wheel::install(base_addr);
    icons::install(base_addr);
    if face::install(base_addr) {
        placed += 1;
    }
    placed += panim_driver::install(base_addr);
    register_mod_settings();

    sdk::log(&format!(
        "lucia_emotes: ready ({placed} core hooks placed, {custom_n} custom solo .panim poses loaded, female-only mode ON)"
    ));
}
