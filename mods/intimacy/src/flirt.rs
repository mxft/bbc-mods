//! Native in-game Club & Street Flirting ("Rizz") System for Jason.
//!
//! 100% native in-game integration (Keyboard+Mouse & Controller):
//! - Detects nearby live adult female `CPed`s (`is_ped_female_human`) in Vice City clubs
//!   (`CInteriorProxy` archetype keys for Jack of Hearts, Delights Cabaret, NINE1NINE, The Vault,
//!   Doigt d'Or / VYB, Malibu Club, SS07 Strip Club, Shore Club & bars) and outdoors on the streets.
//! - Displays the game's native bottom-right `CUiPrompt` (`"Flirt"` / `"Flirt (Club)"`) via `prompt.rs`.
//! - Opens the game's native `FeedsRoot.ModalDialogFeed` 3-choice approach dialog (`native_ui.rs`):
//!   - **Smooth Line** (higher acceptance odds)
//!   - **Bold Invite Home** (riskier, harsher rejection if declined)
//!   - **Walk Away**
//! - Plays verified native in-game `anim.rpf` gestures (`gameplay@gestures@amb@jason@standing`,
//!   `gameplay@gestures@amb@female@common@standing`, `ambient@scenarios@stand@flirty@female_a@...`,
//!   `gameplay@gestures@amb@female@neutral@shouter@reacts@dismissive`) and verified `audio.rpf`
//!   `Schema 18` ambient speech (`GREET_FRIENDLY`, `GET_LOST`, `GENERIC_CURSE_HIGH`, `GENERIC_SHOCKED`).
//! - **On Acceptance**: hands the live woman's `CPed*` directly to `bootycall::request_adopt_live_companion`
//!   with despawn protection + auto-detected skin-tone `FemaleNudeProfile` (613-head lookup table),
//!   so she leaves the club / street with Jason, boards his car natively, GPS-routes to his nearest
//!   safehouse, and works with all VISF crib/furniture/car/wall intimacy scenes!
//! - **On Rejection**: plays native dismissive/shrug/middle-finger gesture + rejection speech line,
//!   records her `entity_handle` on a 3-minute cooldown so she cannot be spammed, and lets her walk off.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use crate::audio::{CTX_GENERIC_CURSE_HIGH, CTX_GENERIC_SHOCKED, CTX_GET_LOST, CTX_GREET_FRIENDLY};
use crate::math::{Vec3, joaat32};
use crate::native_ui::FlirtApproach;
use crate::rva::{
    DEFAULT_NAVMESH_FINAL_HEADING, clear_ped_tasks_real_locked, does_anim_dict_exist_locked, entity_handle,
    entity_world_pos, entity_yaw, for_each_live_ped, get_anim_clip_locked, get_interior_at_coords,
    has_anim_dict_loaded_locked, interior_proxy_info, is_cellphone_active, is_jason_ped, is_lucia_ped, is_mandy_ped,
    is_on_mission, is_ped_dead_or_dying, is_ped_female_human, is_ped_live, local_player_ped, ped_current_vehicle,
    request_anim_dict_locked, task_follow_nav_mesh_to_coord_locked, task_scripted_anim_locked,
    task_turn_ped_to_face_entity_locked, task_wander_standard_locked,
};

// ============================================================================
// Verified the Xbox title Club & Bar `CInteriorProxy` Archetype Keys (`levels.rpf` / `common.rpf`)
// ============================================================================

const CLUB_INTERIORS: &[(u64, &str)] = &[
    (0xA759_5277_6FFE_DEE3, "Jack of Hearts"),   // Jack of Hearts live CInteriorProxy arch_key
    (0xCE36_ABD4_777C_722A, "Jack of Hearts"),   // NM19_CLB_1_BESPOKE metadata hash
    (0xCB58_FA30_4711_DF48, "Delights Cabaret"), // TW10_04_STP_1_GFA_BESPOKE
    (0x86D1_0D9D_9B90_027C, "Delights Cabaret"), // live CInteriorProxy arch_key (PR #73)
    (0xB72C_8E35_42D5_07EE, "NINE1NINE"),        // DN03B_CLB_1_GFA_BESPOKE
    (0x502E_30B4_2CAB_728D, "NINE1NINE"),        // live CInteriorProxy arch_key (PR #73)
    (0x9121_A41E_2241_A178, "The Vault"),        // DN02B_CLB_1_GFA_BESPOKE
    (0xD808_06E8_9B85_D648, "Doigt d'Or"),       // SB01_CLB_1_GFA_BESPOKE (VYB)
    (0xED8C_B42A_1496_9AC2, "Doigt d'Or"),       // SB01_CLB_1_GFB_BESPOKE (VYB)
    (0x24F6_09C7_F42C_B049, "Malibu Club"),      // INT_CLB_1_GFA_BESPOKE
    (0x5A92_3C16_08FC_EFB5, "Vice Strip Club"),  // SS07_STP_1_GFA_BESPOKE
    (0xD201_E42A_94E5_651A, "The Rusty Anchor"), // KY27B_BAR_1_GFA_BESPOKE
    (0x6B62_551D_63C5_D931, "Thirty Wolf"),      // LO_LKL04_BAR_1_GFA_BESPOKE
    (0x55ED_5E7D_9440_DA6C, "Jacob's Tavern"),   // NB_NRB01_BAR_1_GFA_BESPOKE
];

/// Verified Shore Club exterior/interior proximity fallback (`common.rpf@132000`).
const SHORE_CLUB_CENTER: Vec3 = Vec3::new(-386.07, 1044.62, 3.30);
const SHORE_CLUB_RADIUS_M: f32 = 32.0;

/// Verified `anim.rpf` gesture dicts & clips (all checked `ok=true` via `sixng_core::anim`).
const DICT_JASON_GESTURES: &str = "gameplay@gestures@amb@jason@standing";
const JASON_SMOOTH_CLIPS: &[&str] = &[
    "j_pos_greet_fronthigh_r_001",
    "j_pos_openarms_sidemid_lr_001",
    "j_pos_punct_frontmid_r_003",
];
const JASON_BOLD_CLIPS: &[&str] = &[
    "j_pos_openarms_sidemid_lr_001",
    "j_pos_nod_002",
    "j_pos_wave_frontmid_r_001",
];

const DICT_FEMALE_GESTURES: &str = "gameplay@gestures@amb@female@common@standing";
const DICT_FEMALE_DISMISS: &str = "gameplay@gestures@amb@female@neutral@shouter@reacts@dismissive";
const DICT_FEMALE_FLIRT_IDLE: &str = "ambient@scenarios@stand@flirty@female_a@average@idles@idle_lo";

const FEMALE_ACCEPT_CLIPS: &[(&str, &str)] = &[
    (DICT_FEMALE_GESTURES, "f_pos_laugh_004"),
    (DICT_FEMALE_GESTURES, "f_pos_greet_frontmid_r_001"),
    (DICT_FEMALE_FLIRT_IDLE, "idle_b"),
    (DICT_FEMALE_GESTURES, "f_pos_laugh_frontmid_r_002"),
];
const FEMALE_SOFT_REJECT_CLIPS: &[(&str, &str)] = &[
    (DICT_FEMALE_DISMISS, "dismiss_02"),
    (DICT_FEMALE_GESTURES, "f_neg_shrug_frontmid_lr_001"),
    (DICT_FEMALE_DISMISS, "dismiss_03"),
    (DICT_FEMALE_GESTURES, "f_mock_wave_fronthigh_lr_001"),
];
const FEMALE_HARD_REJECT_CLIPS: &[(&str, &str)] = &[
    (DICT_FEMALE_GESTURES, "f_frust_midfing_fronthigh_r_001"),
    (DICT_FEMALE_DISMISS, "dismiss_02"),
    (DICT_FEMALE_GESTURES, "f_mock_wave_fronthigh_lr_001"),
];

const CLUB_ACCEPT_TOASTS: &[&str] = &[
    "She's into you — she's leaving the club with you! Take her back to your place.",
    "Smooth work! She's following you out of the club — head to your car or crib.",
    "You charmed her right off the floor — lead her outside and take her home.",
];
const STREET_ACCEPT_TOASTS: &[&str] = &[
    "Smooth rizz! She's coming with you — take her back to your place (or find a quiet car/wall).",
    "She's all yours — lead her to your car and head back to your crib.",
    "Clean pickup! She's following you now — GPS set to your nearest safehouse.",
];
const CLUB_REJECT_TOASTS: &[&str] = &[
    "\"Not tonight, honey. Save the lines for someone else.\"",
    "She rolls her eyes and waves you off across the club floor.",
    "\"Nice try, big guy. I'm not leaving the club with you.\"",
    "Rejected! She laughs you off and turns back to the music.",
];
const STREET_REJECT_TOASTS: &[&str] = &[
    "\"Keep walking, pal. Not interested.\"",
    "She scoffs, shakes her head, and brushes right past you.",
    "\"Seriously? Try that line on someone else.\"",
    "Curved! She waves you off and keeps moving down the block.",
];
const BOLD_REJECT_TOASTS: &[&str] = &[
    "\"In your dreams, creep! Get lost!\"",
    "She flips you off and walks straight away.",
    "\"Way too forward. Back off!\"",
];

const FLIRT_MAX_DIST_M: f32 = 3.2;
const FLIRT_MAX_DZ_M: f32 = 1.8;
const FLIRT_MIN_FACING_DOT: f32 = 0.25;
const FLIRT_ABORT_DIST_M: f32 = 6.5;
const REJECT_COOLDOWN_MS: u64 = 180_000; // 3 minutes per rejected ped handle
const REACTION_ACCEPT_DURATION_MS: u64 = 1_800;
const REACTION_REJECT_DURATION_MS: u64 = 2_400;
const SCAN_INTERVAL_MS: u64 = 180;
/// Rare woman-initiated club approach: ~1/1.5s chance -> mean ~2.5 min before cooldown.
const AMBIENT_CHECK_INTERVAL_MS: u64 = 1_500;
const AMBIENT_CHANCE_PCT: u32 = 1;
const AMBIENT_INITIAL_GRACE_MS: u64 = 8_000;
const AMBIENT_POST_EVENT_COOLDOWN_MS: u64 = 240_000;
const AMBIENT_APPROACH_MAX_DIST_M: f32 = 18.0;
const AMBIENT_APPROACH_MIN_DIST_M: f32 = 3.5;
const AMBIENT_APPROACH_ABORT_DIST_M: f32 = 25.0;
const AMBIENT_APPROACH_TIMEOUT_MS: u64 = 12_000;
const AMBIENT_ACCEPT_BONUS_PCT: u32 = 15;

// ============================================================================
// Settings & Difficulty Presets (Pause Menu)
// ============================================================================

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlirtDifficulty {
    /// ~40% average rejection in clubs, ~50% average rejection on streets.
    Normal = 0,
    /// ~20% average rejection in clubs, ~25% average rejection on streets.
    Easy = 1,
    /// ~60% average rejection in clubs, ~70% average rejection on streets.
    Hard = 2,
    /// 0% rejection everywhere (always accepts).
    AlwaysYes = 3,
}

impl FlirtDifficulty {
    pub fn from_idx(idx: usize) -> Self {
        match idx {
            1 => Self::Easy,
            2 => Self::Hard,
            3 => Self::AlwaysYes,
            _ => Self::Normal,
        }
    }

    pub const fn labels() -> &'static [&'static str] {
        &[
            "Normal (40% Club / 50% Street Reject)",
            "Easy (20% Club / 25% Street Reject)",
            "Hard (60% Club / 70% Street Reject)",
            "Always Yes (0% Rejection)",
        ]
    }
}

static FLIRT_ENABLED: AtomicBool = AtomicBool::new(true);
static FLIRT_DIFFICULTY: AtomicU8 = AtomicU8::new(FlirtDifficulty::Normal as u8);
static HAS_SCRIPT_WORK: AtomicBool = AtomicBool::new(false);
static LAST_PUMP_MS: AtomicU64 = AtomicU64::new(0);

pub fn is_enabled() -> bool {
    FLIRT_ENABLED.load(Ordering::Relaxed)
}

pub fn set_enabled(on: bool) {
    FLIRT_ENABLED.store(on, Ordering::Relaxed);
    if !on {
        request_abort("flirt toggle disabled");
    }
}

pub fn difficulty_idx() -> usize {
    FLIRT_DIFFICULTY.load(Ordering::Relaxed) as usize
}

pub fn set_difficulty_idx(idx: usize) {
    FLIRT_DIFFICULTY.store(FlirtDifficulty::from_idx(idx) as u8, Ordering::Relaxed);
}

#[inline]
pub fn has_script_work() -> bool {
    HAS_SCRIPT_WORK.load(Ordering::Acquire)
}

/// Pure helper returning the club/bar venue name if `arch_key` is a verified club/bar MLO.
pub fn club_name_for_arch_key(arch_key: u64) -> Option<&'static str> {
    if arch_key == 0 {
        return None;
    }
    CLUB_INTERIORS
        .iter()
        .find_map(|&(k, name)| (k == arch_key).then_some(name))
}

/// Live club context check: returns `Some(venue_name)` inside any verified club/bar interior
/// (or inside Shore Club proximity), or `None` on Vice City streets.
pub fn detect_club_context(pos: Vec3) -> Option<&'static str> {
    let h = get_interior_at_coords(pos);
    if h > 0 {
        if let Some((arch_key, _, _)) = interior_proxy_info(h) {
            if let Some(name) = club_name_for_arch_key(arch_key) {
                return Some(name);
            }
        }
    }
    if pos.dist_2d(SHORE_CLUB_CENTER) <= SHORE_CLUB_RADIUS_M && (pos.z - SHORE_CLUB_CENTER.z).abs() <= 10.0 {
        return Some("Shore Club");
    }
    None
}

/// Pure helper returning acceptance probability in `0..=100` for `(difficulty, is_club, approach)`.
pub fn acceptance_chance_pct(diff: FlirtDifficulty, is_club: bool, approach: FlirtApproach) -> u32 {
    if approach == FlirtApproach::WalkAway {
        return 0;
    }
    match (diff, is_club, approach) {
        (FlirtDifficulty::AlwaysYes, _, _) => 100,
        (FlirtDifficulty::Normal, true, FlirtApproach::Smooth) => 68,
        (FlirtDifficulty::Normal, true, FlirtApproach::Bold) => 52,
        (FlirtDifficulty::Normal, false, FlirtApproach::Smooth) => 56,
        (FlirtDifficulty::Normal, false, FlirtApproach::Bold) => 42,
        (FlirtDifficulty::Easy, true, FlirtApproach::Smooth) => 86,
        (FlirtDifficulty::Easy, true, FlirtApproach::Bold) => 74,
        (FlirtDifficulty::Easy, false, FlirtApproach::Smooth) => 80,
        (FlirtDifficulty::Easy, false, FlirtApproach::Bold) => 66,
        (FlirtDifficulty::Hard, true, FlirtApproach::Smooth) => 46,
        (FlirtDifficulty::Hard, true, FlirtApproach::Bold) => 32,
        (FlirtDifficulty::Hard, false, FlirtApproach::Smooth) => 36,
        (FlirtDifficulty::Hard, false, FlirtApproach::Bold) => 22,
        (_, _, FlirtApproach::WalkAway) => 0,
    }
}

/// Effective acceptance chance after the "she approached you" bonus (if applicable).
pub fn effective_acceptance_chance_pct(
    diff: FlirtDifficulty,
    is_club: bool,
    approach: FlirtApproach,
    initiated_by_her: bool,
) -> u32 {
    let base = acceptance_chance_pct(diff, is_club, approach);
    if initiated_by_her && approach != FlirtApproach::WalkAway {
        (base + AMBIENT_ACCEPT_BONUS_PCT).min(100)
    } else {
        base
    }
}

/// Pure deterministic mixer producing `0..100` from live session entropy (`now_ms`, `handle`, `salt`).
#[inline]
pub(crate) fn roll_0_99(now_ms: u64, handle: u32, salt: u64) -> u32 {
    let mut x = now_ms
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((handle as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(salt.wrapping_mul(0x94D0_49BB_1331_11EB));
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x % 100) as u32
}

/// Pure forward-cone target scorer: returns `Some(score)` (lower = better) iff `target_pos` is
/// within `FLIRT_MAX_DIST_M`, `FLIRT_MAX_DZ_M`, and Jason's forward facing cone.
pub fn score_flirt_candidate(player_pos: Vec3, player_yaw: f32, target_pos: Vec3) -> Option<f32> {
    let dz = (target_pos.z - player_pos.z).abs();
    if dz > FLIRT_MAX_DZ_M {
        return None;
    }
    let dx = target_pos.x - player_pos.x;
    let dy = target_pos.y - player_pos.y;
    let dist_sq = dx * dx + dy * dy;
    if dist_sq < 0.09 || dist_sq > FLIRT_MAX_DIST_M * FLIRT_MAX_DIST_M {
        return None;
    }
    let dist = dist_sq.sqrt();
    // the Xbox title / RAGE yaw convention: fwd = (-sin(yaw), cos(yaw))
    let (sy, cy) = player_yaw.sin_cos();
    let fx = -sy;
    let fy = cy;
    let dot = (dx * fx + dy * fy) / dist;
    if dot < FLIRT_MIN_FACING_DOT {
        return None;
    }
    // Prefer closest woman directly in front of Jason.
    Some(dist - dot * 0.65)
}

// ============================================================================
// Runtime State Machine
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct PendingAnim {
    ped: usize,
    dict: &'static str,
    clip: &'static str,
    dict_hash: u32,
    clip_hash: u32,
    requested: bool,
    dispatched: bool,
    attempts: u8,
}

impl PendingAnim {
    fn new(ped: usize, dict: &'static str, clip: &'static str) -> Self {
        Self {
            ped,
            dict,
            clip,
            dict_hash: joaat32(dict),
            clip_hash: joaat32(clip),
            requested: false,
            dispatched: false,
            attempts: 18,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlirtPhase {
    Idle,
    /// A woman in a club is walking over to approach Jason on her own initiative.
    Approaching {
        started_ms: u64,
    },
    /// Native 3-choice `ModalDialogFeed` is open while Jason & the woman face each other.
    Choosing {
        started_ms: u64,
    },
    /// Reaction animation + native speech playing; transitions to `bootycall` adoption or walk-away.
    Reacting {
        accepted: bool,
        started_ms: u64,
    },
}

struct CooldownList {
    entries: Vec<(u32, u64)>, // (entity_handle, expires_at_ms)
}

impl CooldownList {
    const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    fn is_cooled_down(&mut self, handle: u32, now_ms: u64) -> bool {
        self.entries.retain(|&(_, exp)| exp > now_ms);
        self.entries.iter().any(|&(h, _)| h == handle)
    }

    fn record(&mut self, handle: u32, now_ms: u64) {
        self.entries.retain(|&(h, exp)| h != handle && exp > now_ms);
        if self.entries.len() >= 32 {
            self.entries.remove(0);
        }
        self.entries.push((handle, now_ms.saturating_add(REJECT_COOLDOWN_MS)));
    }
}

struct FlirtState {
    phase: FlirtPhase,
    candidate_ped: usize,
    candidate_handle: u32,
    candidate_club: Option<&'static str>,
    target_ped: usize,
    target_handle: u32,
    target_club: Option<&'static str>,
    prompt_visible: bool,
    pending_start_flirt: bool,
    pending_approach: Option<FlirtApproach>,
    pending_abort: bool,
    last_scan_ms: u64,
    roll_counter: u64,
    jason_anim: Option<PendingAnim>,
    target_anim: Option<PendingAnim>,
    cooldowns: CooldownList,
    ambient_initiated: bool,
    ambient_walk_pos: Vec3,
    ambient_walk_yaw: f32,
    ambient_next_ms: u64,
    ambient_last_check_ms: u64,
    ambient_last_cmd_ms: u64,
    ambient_roll_counter: u64,
}

impl FlirtState {
    const fn new() -> Self {
        Self {
            phase: FlirtPhase::Idle,
            candidate_ped: 0,
            candidate_handle: 0,
            candidate_club: None,
            target_ped: 0,
            target_handle: 0,
            target_club: None,
            prompt_visible: false,
            pending_start_flirt: false,
            pending_approach: None,
            pending_abort: false,
            last_scan_ms: 0,
            roll_counter: 0,
            jason_anim: None,
            target_anim: None,
            cooldowns: CooldownList::new(),
            ambient_initiated: false,
            ambient_walk_pos: Vec3::ZERO,
            ambient_walk_yaw: 0.0,
            ambient_next_ms: 0,
            ambient_last_check_ms: 0,
            ambient_last_cmd_ms: 0,
            ambient_roll_counter: 0,
        }
    }
}

static STATE: Mutex<FlirtState> = Mutex::new(FlirtState::new());

pub fn request_abort(reason: &str) {
    if let Ok(mut st) = STATE.lock() {
        let busy = st.phase != FlirtPhase::Idle || st.prompt_visible || st.pending_start_flirt;
        if busy {
            st.pending_abort = true;
            st.pending_start_flirt = false;
            st.pending_approach = None;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
            tracing::info!("intimacy/flirt: abort requested ({reason})");
        }
    }
}

/// Frame-tick entry (called from `lib.rs::tick_frame` on every camera frame).
/// Scans for nearby eligible women in clubs/streets, polls the native `CUiPrompt`, and consumes
/// the player's choice from the game's native `ModalDialogFeed`.
pub fn tick_frame(foreground: bool, game_paused: bool, scene_active: bool) {
    let now = crate::now_ms();
    if !crate::is_enabled() || !is_enabled() {
        if HAS_SCRIPT_WORK.load(Ordering::Acquire) {
            request_abort("mod or flirt disabled");
        }
        return;
    }

    let patron_private_dance_busy = crate::strip_club::patron_private_dance_active();
    let Ok(mut st) = STATE.try_lock() else { return };

    // Always consume any pending native flirt modal choice first so it never lingers.
    if matches!(st.phase, FlirtPhase::Choosing { .. }) {
        if let Some(approach) = crate::native_ui::take_flirt_choice() {
            st.pending_approach = Some(approach);
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
            tracing::info!("intimacy/flirt: player chose approach {approach:?}");
        }
    }

    if !foreground || game_paused || scene_active {
        if st.prompt_visible {
            st.candidate_ped = 0;
            st.candidate_handle = 0;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
        }
        crate::prompt::reset_flirt_latch();
        return;
    }

    let Some(player) = local_player_ped().filter(|&p| is_ped_live(p)) else {
        if st.phase != FlirtPhase::Idle || st.prompt_visible {
            st.pending_abort = true;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
        }
        return;
    };

    // Jason-only free-roam on-foot feature when no companion is already active.
    let companion_busy = crate::bootycall::active_companion_ped().is_some();
    let eligible_now = is_jason_ped(player)
        && !is_on_mission()
        && !is_ped_dead_or_dying(player)
        && ped_current_vehicle(player).is_none()
        && !is_cellphone_active()
        && !companion_busy
        && !patron_private_dance_busy;

    if !eligible_now {
        if st.phase != FlirtPhase::Idle || st.prompt_visible {
            st.pending_abort = true;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
        }
        crate::prompt::reset_flirt_latch();
        return;
    }

    if st.phase != FlirtPhase::Idle {
        // Active Approaching / Choosing / Reacting phases run on script thread.
        let max_abort_dist = if matches!(st.phase, FlirtPhase::Approaching { .. }) {
            AMBIENT_APPROACH_ABORT_DIST_M
        } else {
            FLIRT_ABORT_DIST_M
        };
        if let (Some(ppos), Some(tpos)) = (entity_world_pos(player), entity_world_pos(st.target_ped)) {
            if ppos.dist(tpos) > max_abort_dist || !is_ped_live(st.target_ped) || is_ped_dead_or_dying(st.target_ped) {
                st.pending_abort = true;
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
            }
        } else {
            st.pending_abort = true;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
        }
        return;
    }

    // Idle: poll native `CUiPrompt` trigger if prompt is visible.
    if st.prompt_visible && !crate::native_ui::is_modal_open() && crate::prompt::poll_flirt_triggered() {
        if st.candidate_ped != 0 && is_ped_live(st.candidate_ped) {
            st.target_ped = st.candidate_ped;
            st.target_handle = st.candidate_handle;
            st.target_club = st.candidate_club;
            st.pending_start_flirt = true;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
            return;
        }
    }

    // Throttle live `CPedPool` scan to ~5.5 Hz.
    if now.saturating_sub(st.last_scan_ms) < SCAN_INTERVAL_MS {
        return;
    }
    st.last_scan_ms = now;

    if crate::native_ui::is_modal_open() {
        if st.prompt_visible {
            st.candidate_ped = 0;
            st.candidate_handle = 0;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
        }
        return;
    }

    let Some(ppos) = entity_world_pos(player) else { return };
    let pyaw = entity_yaw(player);
    let club = detect_club_context(ppos);

    let mut best: Option<(f32, usize, u32)> = None;
    for_each_live_ped(player, |ped, tpos, _| {
        if is_ped_dead_or_dying(ped) || ped_current_vehicle(ped).is_some() {
            return;
        }
        if !is_ped_female_human(ped) || is_lucia_ped(ped) || is_mandy_ped(ped) {
            return;
        }
        let Some(handle) = entity_handle(ped) else { return };
        if st.cooldowns.is_cooled_down(handle, now) || crate::bootycall::is_dismissing_ped(ped, handle) {
            return;
        }
        let Some(score) = score_flirt_candidate(ppos, pyaw, tpos) else { return };
        if best.map_or(true, |(bs, _, _)| score < bs) {
            best = Some((score, ped, handle));
        }
    });

    let (new_ped, new_handle) = best.map_or((0, 0), |(_, p, h)| (p, h));
    if new_ped != st.candidate_ped || new_handle != st.candidate_handle || club != st.candidate_club {
        st.candidate_ped = new_ped;
        st.candidate_handle = new_handle;
        st.candidate_club = club;
        HAS_SCRIPT_WORK.store(true, Ordering::Release);
    }

    // Rare woman-initiated approach in clubs: she walks up to Jason herself. Gated by the
    // Ambient NPC Propositions switch, with a long global cooldown so it feels incidental.
    if club.is_some()
        && !st.ambient_initiated
        && crate::ambient_propositions_enabled()
    {
        let fast = crate::ambient_fast_mode();
        if st.ambient_next_ms == 0 {
            st.ambient_next_ms = now.saturating_add(if fast { 1_000 } else { AMBIENT_INITIAL_GRACE_MS });
        }
        let check_interval = if fast { 500 } else { AMBIENT_CHECK_INTERVAL_MS };
        if now >= st.ambient_next_ms && now.saturating_sub(st.ambient_last_check_ms) >= check_interval {
            st.ambient_last_check_ms = now;
            let interior = get_interior_at_coords(ppos);
            if let Some((ped, handle, tpos)) =
                find_ambient_flirt_candidate(player, ppos, interior, &mut st.cooldowns, now)
            {
                st.ambient_roll_counter = st.ambient_roll_counter.wrapping_add(1);
                let roll = roll_0_99(now, handle, st.ambient_roll_counter);
                let chance = if fast { 100 } else { AMBIENT_CHANCE_PCT };
                if roll < chance {
                    if st.prompt_visible {
                        crate::prompt::set_flirt_prompt(None);
                        st.prompt_visible = false;
                    }
                    st.candidate_ped = 0;
                    st.candidate_handle = 0;
                    st.candidate_club = None;
                    st.target_ped = ped;
                    st.target_handle = handle;
                    st.target_club = club;
                    st.ambient_initiated = true;
                    st.ambient_next_ms = now.saturating_add(if fast {
                        3_000
                    } else {
                        AMBIENT_POST_EVENT_COOLDOWN_MS
                    });
                    let (wpos, wyaw) = crate::escort::compute_client_walk_approach(ppos, tpos);
                    st.ambient_walk_pos = wpos;
                    st.ambient_walk_yaw = wyaw;
                    st.ambient_last_cmd_ms = 0;
                    crate::undress::set_protected_companion_ped(ped);
                    st.phase = FlirtPhase::Approaching { started_ms: now };
                    HAS_SCRIPT_WORK.store(true, Ordering::Release);
                    crate::undress::request_toast(
                        "SHE'S INTERESTED",
                        "A woman is walking over to you...",
                        3.0,
                    );
                    tracing::info!(
                        "intimacy/flirt: ambient woman ped={ped:#x} handle={handle:#x} club={club:?} roll={roll} < {chance}% -> walking over"
                    );
                }
            }
        }
    }
}

fn find_ambient_flirt_candidate(
    player: usize,
    ppos: Vec3,
    player_interior: i32,
    cooldowns: &mut CooldownList,
    now: u64,
) -> Option<(usize, u32, Vec3)> {
    let mut best: Option<(f32, usize, u32, Vec3)> = None;
    for_each_live_ped(player, |ped, tpos, _| {
        if is_ped_dead_or_dying(ped) || ped_current_vehicle(ped).is_some() {
            return;
        }
        if !is_ped_female_human(ped) || is_lucia_ped(ped) || is_mandy_ped(ped) {
            return;
        }
        let Some(handle) = entity_handle(ped) else { return };
        if cooldowns.is_cooled_down(handle, now) || crate::bootycall::is_dismissing_ped(ped, handle) {
            return;
        }
        let dz = (tpos.z - ppos.z).abs();
        if dz > 2.0 {
            return;
        }
        let d2 = ppos.dist_2d(tpos);
        if !(AMBIENT_APPROACH_MIN_DIST_M..=AMBIENT_APPROACH_MAX_DIST_M).contains(&d2) {
            return;
        }
        if player_interior != 0 && get_interior_at_coords(tpos) != player_interior {
            return;
        }
        let score = (d2 - 9.0).abs();
        if best.map_or(true, |(bs, _, _, _)| score < bs) {
            best = Some((score, ped, handle, tpos));
        }
    });
    best.map(|(_, ped, handle, pos)| (ped, handle, pos))
}

unsafe fn pump_anim_req_locked(req_opt: &mut Option<PendingAnim>) {
    let Some(req) = req_opt.as_mut() else { return };
    if req.dispatched {
        return;
    }
    if !is_ped_live(req.ped) || req.attempts == 0 {
        *req_opt = None;
        return;
    }
    req.attempts -= 1;
    unsafe {
        if !does_anim_dict_exist_locked(req.dict_hash) {
            tracing::warn!("intimacy/flirt: anim dict '{}' ({:#x}) not found", req.dict, req.dict_hash);
            *req_opt = None;
            return;
        }
        if !req.requested {
            request_anim_dict_locked(req.dict_hash);
            req.requested = true;
        }
        if !has_anim_dict_loaded_locked(req.dict_hash) {
            return;
        }
        let clip_ptr = get_anim_clip_locked(req.dict_hash, req.clip_hash);
        if clip_ptr == 0 {
            tracing::warn!(
                "intimacy/flirt: anim clip '{}' ({:#x}) not found in '{}'",
                req.clip,
                req.clip_hash,
                req.dict
            );
            *req_opt = None;
            return;
        }
        // Full-clip (`-1`), non-looping (`flags1 = 0`), primary standing (`flags2 = 0`), smooth 0.25 s blend.
        let task_ptr = task_scripted_anim_locked(req.ped, req.dict_hash, req.clip_hash, -1, 0, 0, 0.25, 0.25);
        tracing::info!(
            "intimacy/flirt: dispatched native anim '{}:{}' on ped={:#x} (ok={})",
            req.dict,
            req.clip,
            req.ped,
            task_ptr.is_some()
        );
        req.dispatched = true;
    }
}

fn finish_cleanup_locked(st: &mut FlirtState, clear_protection: bool) {
    crate::prompt::set_flirt_prompt(None);
    st.prompt_visible = false;
    if clear_protection {
        crate::undress::set_protected_companion_ped(0);
    }
    if matches!(st.phase, FlirtPhase::Choosing { .. }) {
        crate::native_ui::dismiss_kitchen_choice_modal();
    }
    st.phase = FlirtPhase::Idle;
    st.target_ped = 0;
    st.target_handle = 0;
    st.target_club = None;
    st.pending_start_flirt = false;
    st.pending_approach = None;
    st.pending_abort = false;
    st.jason_anim = None;
    st.target_anim = None;
    st.ambient_initiated = false;
    st.ambient_last_cmd_ms = 0;
}

/// Script-thread pump called from `undress::hook_unlock` under `RVA_NATIVES_LOCK`.
pub unsafe fn pump_script_thread_locked(now_ms: u64) {
    let Ok(mut st) = STATE.try_lock() else { return };

    // Atomically pull any native modal choice directly on the script thread too so a choice
    // dispatched between `tick_frame` calls can never be lost as an "external modal dismiss".
    if matches!(st.phase, FlirtPhase::Choosing { .. }) && st.pending_approach.is_none() {
        if let Some(approach) = crate::native_ui::take_flirt_choice() {
            st.pending_approach = Some(approach);
            tracing::info!("intimacy/flirt: player chose approach {approach:?} (script-thread)");
        }
    }

    let immediate = st.pending_abort || st.pending_start_flirt || st.pending_approach.is_some();
    if !immediate && now_ms.saturating_sub(LAST_PUMP_MS.load(Ordering::Relaxed)) < 80 {
        return;
    }
    LAST_PUMP_MS.store(now_ms, Ordering::Relaxed);

    // 0. Abort / disable cleanup
    if st.pending_abort || !crate::is_enabled() || !is_enabled() {
        let should_clear_prot = crate::bootycall::active_companion_ped().is_none();
        finish_cleanup_locked(&mut st, should_clear_prot);
        st.candidate_ped = 0;
        st.candidate_handle = 0;
        HAS_SCRIPT_WORK.store(false, Ordering::Release);
        return;
    }

    // 1. Start Flirt -> turn face-to-face, protect target ped, open native 3-choice modal
    if st.pending_start_flirt {
        st.pending_start_flirt = false;
        let player = match local_player_ped().filter(|&p| is_ped_live(p)) {
            Some(p) => p,
            None => {
                finish_cleanup_locked(&mut st, true);
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
                return;
            }
        };
        let target = st.target_ped;
        st.ambient_initiated = false;
        if !is_ped_live(target) || is_ped_dead_or_dying(target) || entity_handle(target) != Some(st.target_handle) {
            finish_cleanup_locked(&mut st, true);
            HAS_SCRIPT_WORK.store(false, Ordering::Release);
            return;
        }
        crate::prompt::set_flirt_prompt(None);
        st.prompt_visible = false;
        crate::undress::set_protected_companion_ped(target);
        unsafe {
            clear_ped_tasks_real_locked(target);
            let _ = task_turn_ped_to_face_entity_locked(player, target, 2500);
            let _ = task_turn_ped_to_face_entity_locked(target, player, 4000);
        }
        let is_club = st.target_club.is_some();
        crate::native_ui::open_flirt_choice_modal(is_club, st.target_club);
        st.phase = FlirtPhase::Choosing { started_ms: now_ms };
        tracing::info!(
            "intimacy/flirt: started interaction with ped={target:#x} (handle={:#x}, club={:?})",
            st.target_handle,
            st.target_club
        );
        return;
    }

    // 2. Process chosen approach from native `ModalDialogFeed`
    if let Some(approach) = st.pending_approach.take() {
        let player = match local_player_ped().filter(|&p| is_ped_live(p)) {
            Some(p) => p,
            None => {
                finish_cleanup_locked(&mut st, true);
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
                return;
            }
        };
        let target = st.target_ped;
        if approach == FlirtApproach::WalkAway
            || !is_ped_live(target)
            || is_ped_dead_or_dying(target)
            || entity_handle(target) != Some(st.target_handle)
        {
            if st.ambient_initiated && is_ped_live(target) {
                let th = st.target_handle;
                st.cooldowns.record(th, now_ms);
            }
            if is_ped_live(target) {
                unsafe {
                    let _ = task_wander_standard_locked(target, DEFAULT_NAVMESH_FINAL_HEADING, 0);
                }
            }
            finish_cleanup_locked(&mut st, true);
            HAS_SCRIPT_WORK.store(false, Ordering::Release);
            return;
        }

        let is_club = st.target_club.is_some();
        let diff = FlirtDifficulty::from_idx(difficulty_idx());
        let chance = effective_acceptance_chance_pct(
            diff,
            is_club,
            approach,
            st.ambient_initiated,
        );
        st.roll_counter = st.roll_counter.wrapping_add(1);
        let roll = roll_0_99(now_ms, st.target_handle, st.roll_counter);
        let accepted = roll < chance;

        // Jason opener gesture + native greet speech
        let j_clips = match approach {
            FlirtApproach::Bold => JASON_BOLD_CLIPS,
            _ => JASON_SMOOTH_CLIPS,
        };
        let j_clip = j_clips[(roll as usize) % j_clips.len()];
        st.jason_anim = Some(PendingAnim::new(player, DICT_JASON_GESTURES, j_clip));
        crate::audio::request_ambient_speech(player, &[CTX_GREET_FRIENDLY]);

        if accepted {
            let (f_dict, f_clip) = FEMALE_ACCEPT_CLIPS[(roll as usize) % FEMALE_ACCEPT_CLIPS.len()];
            st.target_anim = Some(PendingAnim::new(target, f_dict, f_clip));
            crate::audio::request_ambient_speech(target, &[CTX_GREET_FRIENDLY]);
            let pool = if is_club { CLUB_ACCEPT_TOASTS } else { STREET_ACCEPT_TOASTS };
            let msg = pool[(roll as usize) % pool.len()];
            let title = st.target_club.unwrap_or("VICE CITY FLIRT");
            crate::undress::request_toast(&title.to_uppercase(), msg, 5.5);
        } else {
            let r_clips = match approach {
                FlirtApproach::Bold => FEMALE_HARD_REJECT_CLIPS,
                _ => FEMALE_SOFT_REJECT_CLIPS,
            };
            let (f_dict, f_clip) = r_clips[(roll as usize) % r_clips.len()];
            st.target_anim = Some(PendingAnim::new(target, f_dict, f_clip));
            match approach {
                FlirtApproach::Bold => {
                    crate::audio::request_ambient_speech(target, &[CTX_GENERIC_CURSE_HIGH, CTX_GET_LOST, CTX_GENERIC_SHOCKED]);
                }
                _ => {
                    crate::audio::request_ambient_speech(target, &[CTX_GET_LOST, CTX_GENERIC_CURSE_HIGH, CTX_GENERIC_SHOCKED]);
                }
            }
            let pool = if approach == FlirtApproach::Bold {
                BOLD_REJECT_TOASTS
            } else if is_club {
                CLUB_REJECT_TOASTS
            } else {
                STREET_REJECT_TOASTS
            };
            let msg = pool[(roll as usize) % pool.len()];
            let title = if is_club { "REJECTED AT THE CLUB" } else { "REJECTED" };
            crate::undress::request_toast(title, msg, 4.5);
            let th = st.target_handle;
            st.cooldowns.record(th, now_ms);
        }

        tracing::info!(
            "intimacy/flirt: roll={roll} vs chance={chance}% ({diff:?}, is_club={is_club}, approach={approach:?}, initiated_by_her={}) -> accepted={accepted} (ped={target:#x})",
            st.ambient_initiated
        );
        st.phase = FlirtPhase::Reacting { accepted, started_ms: now_ms };
        return;
    }

    // 3. Advance active phase
    match st.phase {
        FlirtPhase::Idle => {
            if st.candidate_ped != 0 && is_ped_live(st.candidate_ped) {
                let lbl = match st.candidate_club {
                    Some(club) => format!("Flirt ({club})"),
                    None => "Flirt".to_string(),
                };
                crate::prompt::set_flirt_prompt(Some(&lbl));
                st.prompt_visible = true;
            } else if st.prompt_visible {
                crate::prompt::set_flirt_prompt(None);
                st.prompt_visible = false;
            }
            if !st.prompt_visible {
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
            }
        }
        FlirtPhase::Approaching { started_ms } => {
            let player = match local_player_ped().filter(|&p| is_ped_live(p)) {
                Some(p) => p,
                None => {
                    finish_cleanup_locked(&mut st, true);
                    HAS_SCRIPT_WORK.store(false, Ordering::Release);
                    return;
                }
            };
            let target = st.target_ped;
            if !is_ped_live(target)
                || is_ped_dead_or_dying(target)
                || entity_handle(target) != Some(st.target_handle)
            {
                finish_cleanup_locked(&mut st, true);
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
                return;
            }
            let (Some(ppos), Some(tpos)) = (entity_world_pos(player), entity_world_pos(target)) else {
                finish_cleanup_locked(&mut st, true);
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
                return;
            };
            let dist = ppos.dist_2d(tpos);
            let elapsed = now_ms.saturating_sub(started_ms);
            if dist > AMBIENT_APPROACH_ABORT_DIST_M || (elapsed >= AMBIENT_APPROACH_TIMEOUT_MS && dist > 3.6) {
                unsafe {
                    clear_ped_tasks_real_locked(target);
                    let _ = task_wander_standard_locked(target, DEFAULT_NAVMESH_FINAL_HEADING, 0);
                }
                tracing::info!(
                    "intimacy/flirt: ambient woman approach timed out/aborted (dist={dist:.1}m, elapsed={elapsed}ms)"
                );
                finish_cleanup_locked(&mut st, true);
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
                return;
            }
            if dist <= 3.6 {
                crate::prompt::set_flirt_prompt(None);
                st.prompt_visible = false;
                unsafe {
                    clear_ped_tasks_real_locked(target);
                    let _ = task_turn_ped_to_face_entity_locked(player, target, 2500);
                    let _ = task_turn_ped_to_face_entity_locked(target, player, 4000);
                }
                crate::native_ui::open_ambient_flirt_choice_modal(st.target_club);
                st.phase = FlirtPhase::Choosing { started_ms: now_ms };
                tracing::info!(
                    "intimacy/flirt: ambient woman reached Jason (ped={target:#x}, handle={:#x}, club={:?}) -> modal",
                    st.target_handle,
                    st.target_club
                );
                return;
            }
            if st.ambient_last_cmd_ms == 0 || now_ms.saturating_sub(st.ambient_last_cmd_ms) >= 1_200 {
                let (wpos, wyaw) = crate::escort::compute_client_walk_approach(ppos, tpos);
                st.ambient_walk_pos = wpos;
                st.ambient_walk_yaw = wyaw;
                st.ambient_last_cmd_ms = now_ms;
                let ok = unsafe {
                    task_follow_nav_mesh_to_coord_locked(target, wpos, 1.25, -1, 1.5, wyaw)
                };
                tracing::info!(
                    "intimacy/flirt: ambient woman walking toward Jason (dist={dist:.1}m) target=({:.1},{:.1},{:.1}) ok={ok}",
                    wpos.x,
                    wpos.y,
                    wpos.z
                );
            }
        }
        FlirtPhase::Choosing { started_ms } => {
            // Allow 600 ms grace for `post_modal_dialog_locked` to open before checking external dismiss.
            if now_ms.saturating_sub(started_ms) >= 600
                && !crate::native_ui::is_modal_open()
                && st.pending_approach.is_none()
            {
                finish_cleanup_locked(&mut st, true);
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
            }
        }
        FlirtPhase::Reacting { accepted, started_ms } => {
            unsafe {
                pump_anim_req_locked(&mut st.jason_anim);
                pump_anim_req_locked(&mut st.target_anim);
            }
            let dur = if accepted { REACTION_ACCEPT_DURATION_MS } else { REACTION_REJECT_DURATION_MS };
            if now_ms.saturating_sub(started_ms) >= dur {
                let target = st.target_ped;
                let handle = st.target_handle;
                let club = st.target_club;
                if accepted && is_ped_live(target) && entity_handle(target) == Some(handle) {
                    let display_name = match club {
                        Some(_) => "Club Date",
                        None => "Vice City Date",
                    };
                    // Keep protection active across handoff to `bootycall::request_adopt_live_companion`!
                    finish_cleanup_locked(&mut st, false);
                    crate::bootycall::request_adopt_live_companion(target, display_name, club.is_some());
                    tracing::info!(
                        "intimacy/flirt: reaction complete -> handed ped={target:#x} to bootycall as '{display_name}'"
                    );
                } else {
                    if is_ped_live(target) && entity_handle(target) == Some(handle) {
                        unsafe {
                            clear_ped_tasks_real_locked(target);
                            let _ = task_wander_standard_locked(target, DEFAULT_NAVMESH_FINAL_HEADING, 0);
                        }
                    }
                    finish_cleanup_locked(&mut st, true);
                }
                HAS_SCRIPT_WORK.store(false, Ordering::Release);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn club_arch_keys_match_verified_interiors() {
        assert_eq!(club_name_for_arch_key(0xA759_5277_6FFE_DEE3), Some("Jack of Hearts"));
        assert_eq!(club_name_for_arch_key(0xCE36_ABD4_777C_722A), Some("Jack of Hearts"));
        assert_eq!(club_name_for_arch_key(0xCB58_FA30_4711_DF48), Some("Delights Cabaret"));
        assert_eq!(club_name_for_arch_key(0x86D1_0D9D_9B90_027C), Some("Delights Cabaret"));
        assert_eq!(club_name_for_arch_key(0x502E_30B4_2CAB_728D), Some("NINE1NINE"));
        assert_eq!(club_name_for_arch_key(0xB72C_8E35_42D5_07EE), Some("NINE1NINE"));
        assert_eq!(club_name_for_arch_key(0x9121_A41E_2241_A178), Some("The Vault"));
        assert_eq!(club_name_for_arch_key(0xD808_06E8_9B85_D648), Some("Doigt d'Or"));
        assert_eq!(club_name_for_arch_key(0x5A92_3C16_08FC_EFB5), Some("Vice Strip Club"));
        assert_eq!(club_name_for_arch_key(0), None);
        assert_eq!(club_name_for_arch_key(0x1234_5678), None);
    }

    #[test]
    fn acceptance_curve_favors_clubs_and_smooth_approach() {
        for diff in [FlirtDifficulty::Normal, FlirtDifficulty::Easy, FlirtDifficulty::Hard] {
            let cs = acceptance_chance_pct(diff, true, FlirtApproach::Smooth);
            let cb = acceptance_chance_pct(diff, true, FlirtApproach::Bold);
            let ss = acceptance_chance_pct(diff, false, FlirtApproach::Smooth);
            let sb = acceptance_chance_pct(diff, false, FlirtApproach::Bold);
            assert!(cs > cb, "club smooth ({cs}) > club bold ({cb})");
            assert!(ss > sb, "street smooth ({ss}) > street bold ({sb})");
            assert!(cs > ss, "club ({cs}) > street ({ss})");
            assert!(cb > sb, "club bold ({cb}) > street bold ({sb})");
        }
        assert_eq!(acceptance_chance_pct(FlirtDifficulty::AlwaysYes, false, FlirtApproach::Bold), 100);
        assert_eq!(acceptance_chance_pct(FlirtDifficulty::AlwaysYes, true, FlirtApproach::WalkAway), 0);
    }

    #[test]
    fn ambient_initiated_bonus_increases_acceptance_capped_at_100() {
        let base = acceptance_chance_pct(FlirtDifficulty::Normal, true, FlirtApproach::Smooth);
        assert_eq!(
            effective_acceptance_chance_pct(FlirtDifficulty::Normal, true, FlirtApproach::Smooth, false),
            base
        );
        let boosted = effective_acceptance_chance_pct(FlirtDifficulty::Normal, true, FlirtApproach::Smooth, true);
        assert!(boosted > base && boosted <= 100);
        assert_eq!(
            effective_acceptance_chance_pct(FlirtDifficulty::AlwaysYes, true, FlirtApproach::Bold, true),
            100
        );
        assert_eq!(
            effective_acceptance_chance_pct(FlirtDifficulty::Normal, true, FlirtApproach::WalkAway, true),
            0
        );
    }

    #[test]
    fn cooldown_blocks_immediate_retry_and_expires() {
        let mut cd = CooldownList::new();
        assert!(!cd.is_cooled_down(0x1111, 1000));
        cd.record(0x1111, 1000);
        assert!(cd.is_cooled_down(0x1111, 1000 + REJECT_COOLDOWN_MS - 1));
        assert!(!cd.is_cooled_down(0x1111, 1000 + REJECT_COOLDOWN_MS + 1));
    }

    #[test]
    fn forward_cone_filters_behind_and_distant_peds() {
        // Yaw = 0 => forward is +Y (0, 1)
        let p = Vec3::new(0.0, 0.0, 5.0);
        assert!(score_flirt_candidate(p, 0.0, Vec3::new(0.0, 2.0, 5.0)).is_some());
        assert!(score_flirt_candidate(p, 0.0, Vec3::new(0.0, -2.0, 5.0)).is_none()); // behind
        assert!(score_flirt_candidate(p, 0.0, Vec3::new(0.0, 4.5, 5.0)).is_none()); // too far
        assert!(score_flirt_candidate(p, 0.0, Vec3::new(0.0, 2.0, 8.0)).is_none()); // wrong floor
    }
}
