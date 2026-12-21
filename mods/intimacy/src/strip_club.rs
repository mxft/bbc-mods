//! Native Strip Club Job System for Lucia (and Character-Swapped Mandy / Vicki).
//!
//! Launches first at **The Jack of Hearts** (`NM19_CLB_1_BESPOKE`, `CInteriorProxy` `arch_key =
//! 0xA759_5277_6FFE_DEE3`) using a data-driven `ClubVenue` table so additional venues plug in cleanly.
//!
//! ## Core Loop (100% Native In-Game UI, Clips, MLO Props, 3D Flying Cash PTFX & Real Wallet Cash)
//! 1. **Clock In & Shift Outfit:** Entering The Jack of Hearts as Lucia/Mandy/Vicki surfaces a
//!    native `CUiPrompt` (`[Y/E]` or `[X/G]` near a pole) opening `FeedsRoot.ModalDialogFeed`
//!    (`Clock In (Stage Lingerie)` / `Clock In (Keep Current Outfit)` / `Not Now`).
//! 2. **Stage Pole Shift, Live Club Patrons & Real Flying Dollar Bills (`anm_paper` PTFX):**
//!    Performing on any stage pole draws up to 4 real live male patrons inside the club (zero fake
//!    spawned stand-ins) to the stage edge playing `ambient@scenarios@lite@stand@joh@makeitrain`,
//!    throws real 3D dollar bills from each watching patron's `SKEL_R_Hand` bone toward Lucia via
//!    the verified `anm_paper` (`0x2F7E_8980`) PTFX asset (`anm_paper_cash_thrown`,
//!    `anm_paper_cash_make_it_rain`, `anm_paper_cash_falling`), and pays real persisted Green
//!    Wallet cash tips (`CInventory::AddItemAutoResolve` + `HUD_REFRESH_ALL_CASH`).
//! 3. **Floor Mingling & Fade-to-Black Private VIP Booth Teleport:** Walking up to any real live male
//!    patron while on shift shows `[Y/E] Offer Private Dance` -> native modal (`Standard Lap Dance -
//!    $150` / `VIP Happy Ending - $400` / `Never Mind`). When accepted, Lucia's exact main-floor
//!    position & heading are saved, the screen smoothly fades to solid black (`camInterface::FadeOut`),
//!    both actors teleport directly into a verified 2nd-floor Jack of Hearts private VIP booth
//!    (`NM19_CLB_1_BESPOKE` `nm_19_jack_of_hearts_vip_purchase_antigrief`, `JACK_OF_HEARTS_VIP_BOOTHS`,
//!    `furniture::build_verified_club_booth_target`), and the screen fades back in
//!    (`camInterface::FadeIn`) right on the private session.
//! 4. **Native Paired `1m_1f` VIP Lap Dance, VISF Happy Ending & Leave Private Booth:**
//!    - Standard Lap Dance locks both Lucia (`ped_00`) and customer (`ped_01`) onto the private VIP
//!      chair and streams real paired `1m_1f` clips (`dancer_private_dance` Front/Rear/Top +
//!      `vip@hangout@handsy`), with `[Y/E] Next Lap Move`, `[X/G] VIP Happy Ending (+$250)` upsell /
//!      strip modal, and `[B] Finish Dance (+$150)`.
//!    - Choosing VIP Happy Ending (`$400` upfront OR `+$250` mid-dance upsell) hands off seamlessly
//!      into VISF right on that private VIP chair (`actor0 = customer`, `actor1 = Lucia`, skin-tone-
//!      matched `MaleNudeProfile`, VI CBBE + breast/butt jiggle, `lucia_01`/`lucia_02` VOFX audio)
//!      and pays real Wallet cash on exit.
//!    - Once done in the private booth, `[Y/E] Leave Private Booth` fades to black, teleports Lucia
//!      right back to her saved main-floor position & heading, dismisses the customer, and fades back
//!      in cleanly to the club floor.

use std::f32::consts::PI;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::furniture::{self, FurnitureTarget};
use crate::math::{Vec3, joaat32};
use crate::native_ui::KitchenChoice;
use crate::pack::StripLevel;
use crate::rva::{
    DEFAULT_NAVMESH_FINAL_HEADING, LiveCashSnapshot, SavedPlayerTrespass,
    TASK_ID_CONTROL_MOVEMENT, TASK_ID_TURN_TO_FACE_ENTITY, WORLD_PROBE_FLAGS_MAP,
    WORLD_PROBE_FLAGS_MAP_AND_PROPS, add_player_cash_locked,
    add_scenario_blocking_area_native, cam_fade_in_locked, cam_fade_out_locked,
    cam_is_faded_out_locked, clear_cz_group_alert_native, clear_native_objective_text,
    clear_ped_tasks_primary_locked, clear_ped_tasks_real_locked,
    clear_player_jump_climb_ped_flags, configure_escort_client_ped_locked,
    disable_player_shift_authorization, dismiss_ambient_ped_native, does_anim_dict_exist_locked,
    enable_player_shift_authorization, entity_bone_world_pos, entity_handle, entity_world_pos, entity_yaw,
    for_each_live_ped, get_anim_clip_locked, get_interior_at_coords, has_anim_dict_loaded_locked,
    has_current_script_handler_locked, has_named_ptfx_asset_loaded_locked, interior_proxy_info,
    is_local_player_entity_id, is_lucia_ped, is_ped_dead_or_dying, is_ped_live,
    is_cellphone_active, is_jason_ped, is_mandy_ped, is_ped_female_human, is_ped_male_human,
    is_ped_task_active, is_script_task_active_locked, local_player_ped, ped_current_vehicle,
    ped_cz_staff_roster_hash_native, play_text_alert_sound, probe_floor_stand_pos, probe_world_ray, rd,
    refresh_native_hud_cash_locked, remove_ped_from_group_locked, remove_player_cash_locked,
    remove_scenario_blocking_area_native, request_anim_dict_locked,
    request_named_ptfx_asset_locked, set_entity_coords_locked, set_native_objective_text,
    snapshot_player_cash_locked, spawn_ptfx_at_coord_locked, stop_anim_task_locked,
    task_follow_nav_mesh_to_coord_locked, task_scripted_anim_locked,
    task_turn_ped_to_face_entity_locked, task_wander_standard_locked,
};
use crate::undress::{self, MaleNudeProfile};

// ============================================================================
// Data-Driven Strip Club Venue Catalog
// ============================================================================

/// Verified raised stage zone inside a strip club MLO (`levels.rpf` `stage_blocking` polygons
/// + live stage dancer coordinates). Ensures stage dancers clear reliably across stepped 1st-floor
/// levels regardless of where Lucia clocks in, and provides each stage's exact surrounding lower-floor
/// standing height for off-stage tipping patrons.
#[derive(Clone, Copy, Debug)]
pub struct ClubStageZone {
    #[allow(dead_code)]
    pub label: &'static str,
    pub min: Vec3,
    pub max: Vec3,
    /// Standing ped-center Z (`physical_floor + 0.965 m`) of the lower patron floor directly
    /// surrounding this stage.
    pub surrounding_floor_ped_z: f32,
}

impl ClubStageZone {
    #[inline]
    pub fn contains_ped(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }

    #[inline]
    pub fn contains_xy_padded(&self, p: Vec3, pad: f32) -> bool {
        p.x >= self.min.x - pad
            && p.x <= self.max.x + pad
            && p.y >= self.min.y - pad
            && p.y <= self.max.y + pad
    }
}

/// Verified MLO private VIP booth banquette seat extracted from `levels.rpf` (`CScenarioPoint` +
/// VIP purchase zone polygon).
#[derive(Clone, Copy, Debug)]
pub struct ClubVipBoothSpec {
    pub label: &'static str,
    /// Seated banquette cushion XY + cushion top Z (`CScenarioPoint` world coordinate).
    pub seat_pos: Vec3,
    /// Physical 2nd-floor VIP booth floor surface Z (validated live via `WorldProbe`).
    pub floor_z: f32,
    /// Banquette cushion top surface Z (validated live via `WorldProbe`).
    pub surface_z: f32,
    /// Outward RAGE scenario heading in radians (`forward = (-sin(h), cos(h))` into booth center).
    pub heading_rad: f32,
}

/// Data-driven club definition so The Jack of Hearts launches first and additional strip clubs
/// plug into the exact same state machine cleanly.
#[derive(Clone, Copy, Debug)]
pub struct ClubVenue {
    #[allow(dead_code)]
    pub id: &'static str,
    pub name: &'static str,
    /// Exact `CInteriorProxy[+0x00]` 64-bit `mm3_64` MLO archetype key from `levels.rpf`.
    pub arch_key: u64,
    /// Exterior world reference coordinate for this venue.
    #[allow(dead_code)]
    pub exterior_pos: Vec3,
    #[allow(dead_code)]
    pub interior_radius_m: f32,
    pub lap_dance_usd: u32,
    pub vip_happy_ending_usd: u32,
    pub upsell_bonus_usd: u32,
    /// Verified baseline main-floor ped-center Z (`Some(3.38)` for Jack of Hearts) so clocking in
    /// on a raised entry step or side landing can never poison `club_floor_z`.
    pub main_floor_ped_z: Option<f32>,
    /// Verified raised stage zones for dancer clearing & local off-stage patron floor heights.
    pub stage_zones: &'static [ClubStageZone],
    /// Verified native stage pole deck positions extracted from `levels.rpf` (`@0xfbabd7000 #76`
    /// + `story000_script.rpf@0x3127000 #727`) stored at standing ped Z (`deck_z + 0.965`).
    pub stage_poles: &'static [Vec3],
    /// Verified MLO private VIP booth seats. When non-empty, private dances strictly use these
    /// verified VIP booths (never falling back to random ground-floor or backstage couches).
    pub vip_booths: &'static [ClubVipBoothSpec],
}

/// Live-verified `CInteriorProxy[+0x00]` 64-bit `arch_key` of The Jack of Hearts (`proxy_idx=1103`).
pub const JACK_OF_HEARTS_ARCH_KEY: u64 = 0xA759_5277_6FFE_DEE3;

// Live-verified through ViceHook Custom LUA Script
pub const DELIGHTS_ARCH_KEY: u64 = 0x86D1_0D9D_9B90_027C;
pub const NINE_ONE_NINE_ARCH_KEY: u64 = 0x502E_30B4_2CAB_728D;


/// Verified Jack of Hearts raised stages (`levels.rpf@0xf8648000` `nm_19_jack_of_hearts_stage_blocking`
/// `row=571` + live stage dancer sweeps across both stepped 1st-floor levels).
pub const JACK_OF_HEARTS_STAGE_ZONES: &[ClubStageZone] = &[
    ClubStageZone {
        label: "Main Stage",
        min: Vec3::new(-686.5, 1212.5, 3.65),
        max: Vec3::new(-676.0, 1222.5, 4.65),
        surrounding_floor_ped_z: 3.38,
    },
    ClubStageZone {
        label: "West Stage",
        min: Vec3::new(-703.0, 1202.0, 3.84),
        max: Vec3::new(-697.5, 1210.5, 4.65),
        surrounding_floor_ped_z: 3.56,
    },
];

pub const NINE_ONE_NINE_STAGE_ZONES: &[ClubStageZone] = &[
    ClubStageZone {
        label: "Main Stage",
        min: Vec3::new(-679.38, 497.18, 5.74),
        max: Vec3::new(-670.38, 506.18, 6.54),
        surrounding_floor_ped_z: 5.46,
    },
];

/// Verified Jack of Hearts Main Stage brass pole positions (`levels.rpf@0xfbabd7000 #76`,
/// `deck_z = 3.087`, cross-verified against `story000_script.rpf@0x3127000 #727` scene origins).
/// Stored at standing ped center Z (`3.087 + 0.965 = 4.052`) so `escort::scan_nearby_stripper_pole`
/// can refine each onto its exact physical brass cylinder immediately upon clock-in.
pub const JACK_OF_HEARTS_STAGE_POLES: &[Vec3] = &[
    Vec3::new(-684.627, 1218.644, 4.052),
    Vec3::new(-682.212, 1219.638, 4.052),
    Vec3::new(-683.259, 1218.784, 4.052),
];

/// Verified Jack of Hearts 2nd-floor U-shaped private VIP booths (`levels.rpf`
/// `nm_19_jack_of_hearts_vip_purchase_antigrief` z=`5.50..8.62` + seated `CScenarioPoint`s):
/// - Booth #1 (East 2F VIP booth): back banquette center `(-678.21, 1228.64, 6.12)` facing SSW
///   (`+2.79 rad`, `outward = (-0.344, -0.939)`) directly into open booth center `(-678.6, 1226.5)`.
/// - Booth #2 (West 2F VIP booth): back banquette center `(-684.06, 1231.40, 6.08)` facing SSW
///   (`+2.74 rad`, `outward = (-0.391, -0.920)`) directly into open booth center `(-684.0, 1229.3)`.
pub const JACK_OF_HEARTS_VIP_BOOTHS: &[ClubVipBoothSpec] = &[
    ClubVipBoothSpec {
        label: "2F VIP Booth #1",
        seat_pos: Vec3::new(-678.21, 1228.64, 6.12),
        floor_z: 5.62,
        surface_z: 6.12,
        heading_rad: 2.79,
    },
    ClubVipBoothSpec {
        label: "2F VIP Booth #2",
        seat_pos: Vec3::new(-684.06, 1231.40, 6.08),
        floor_z: 5.62,
        surface_z: 6.08,
        heading_rad: 2.74,
    },
];

/// seat position should be correct according to where the player sits in the vip. the rest like floor_z, surface_z and heading_rad are estimates
pub const DELIGHTS_CABARET_VIP_BOOTHS: &[ClubVipBoothSpec] = &[
    ClubVipBoothSpec {
        label: "Private VIP Room",
        seat_pos: Vec3::new(-6380.75, 3557.48, 7.62),
        floor_z: 7.12,
        surface_z: 7.62,
        heading_rad: 0.0,
    },
];

/// seat position should be correct according to where the player sits in the vip. the rest like floor_z, surface_z and heading_rad are estimates
pub const NINE_ONE_NINE_VIP_BOOTHS: &[ClubVipBoothSpec] = &[
    ClubVipBoothSpec {
        label: "VIP Booth",
        seat_pos: Vec3::new(-671.88, 506.68, 7.56),
        floor_z: 7.06,
        surface_z: 7.56,
        heading_rad: 0.0,
    },
];


pub const CLUB_VENUES: &[ClubVenue] = &[
    ClubVenue {
        id: "jack_of_hearts",
        name: "The Jack of Hearts",
        arch_key: JACK_OF_HEARTS_ARCH_KEY,
        exterior_pos: Vec3::new(-676.60, 1231.90, 2.80),
        interior_radius_m: 48.0,
        lap_dance_usd: 150,
        vip_happy_ending_usd: 400,
        upsell_bonus_usd: 250,
        main_floor_ped_z: Some(3.38),
        stage_zones: JACK_OF_HEARTS_STAGE_ZONES,
        stage_poles: JACK_OF_HEARTS_STAGE_POLES,
        vip_booths: JACK_OF_HEARTS_VIP_BOOTHS,
    },
    ClubVenue {
        id: "delights_cabaret",
        name: "Delights Cabaret",
        arch_key: DELIGHTS_ARCH_KEY,

        // Currently unused by strict arch-key venue detection.
        // Populate when the exterior reference is mapped.
        exterior_pos: Vec3::new(0.0, 0.0, 0.0),
        interior_radius_m: 48.0,

        // Temporary test values copied from Jack of Hearts.
        lap_dance_usd: 50,
        vip_happy_ending_usd: 275,
        upsell_bonus_usd: 150,

        // Let the existing code estimate the main floor from live patrons.
        main_floor_ped_z: None,

        // Initial automatic stage-dancer detection.
        stage_zones: &[],

        // Populate from live stage dancers during clock-in.
        stage_poles: &[],

        // Leave booth selection to the existing generic furniture scanner.
        vip_booths: DELIGHTS_CABARET_VIP_BOOTHS,
    },
    ClubVenue {
        id: "nine1nine",
        name: "NINE1NINE",
        arch_key: NINE_ONE_NINE_ARCH_KEY,

        // Currently unused by strict arch-key venue detection.
        // Populate when the exterior reference is mapped.
        exterior_pos: Vec3::new(0.0, 0.0, 0.0),
        interior_radius_m: 48.0,

        // Temporary test values copied from Jack of Hearts.
        lap_dance_usd: 300,
        vip_happy_ending_usd: 800,
        upsell_bonus_usd: 500,

        // Let the existing code estimate the main floor from live patrons.
        main_floor_ped_z: None,

        // Initial automatic stage-dancer detection.
        stage_zones: NINE_ONE_NINE_STAGE_ZONES,

        // Populate from live stage dancers during clock-in.
        stage_poles: &[],

        // Leave booth selection to the existing generic furniture scanner.
        vip_booths: NINE_ONE_NINE_VIP_BOOTHS,
    },
];

const PED_STANDING_HALF_HEIGHT: f32 = 0.965;

// ============================================================================
// Jason — Native Strip Club Patron Happy Ending Overlay
// ============================================================================

const PATRON_HAPPY_ENDING_FREE_LABEL: &str = "Accept FREE Happy Ending";
const PATRON_TIPS_FOR_OFFER: u32 = 4;
const PATRON_TIP_MAX_USD: i64 = 500;
const PATRON_WALLET_POLL_MS: u64 = 120;
const PATRON_SESSION_LOST_GRACE_MS: u64 = 1_500;
const PATRON_BOOTH_ZONE_RADIUS_M: f32 = 3.40;
const PATRON_DANCER_RANGE_M: f32 = 2.80;
const PATRON_DANCER_CLOSE_RANGE_M: f32 = 1.90;
const PATRON_DANCER_MAX_DZ_M: f32 = 1.70;
const PATRON_SCAN_INTERVAL_MS: u64 = 150;
const PATRON_POST_SCENE_COOLDOWN_MS: u64 = 20_000;
const PATRON_ENCORE_PROMPT_KEYWORDS: &[&str] = &["encore"];

#[derive(Clone, Copy)]
struct PatronLaunchTarget {
    target: furniture::FurnitureTarget,
    label: &'static str,
}

#[derive(Default)]
pub struct PatronInput {
    pub accept_pressed: bool,
    pub accept_held: bool,
}

struct ClubPatronState {
    dancer_ped: usize,
    launch_target: Option<PatronLaunchTarget>,
    session_active: bool,
    tip_count: u32,
    last_wallet_cash: Option<i64>,
    last_wallet_check_ms: u64,
    last_candidate_seen_ms: u64,
    dance_started_ms: u64,
    offer_window_open: bool,
    accept_started_ms: Option<u64>,
    vip_cash: Option<crate::vip_cash::Watcher>,
    offer_free: bool,
    last_status_log_ms: u64,
    last_visible_prompts: String,
    last_prompt_log_ms: u64,
    prompt_wanted: bool,
    pending_purchase: bool,
    pending_launch: bool,
    scene_active: bool,
    cooldown_until_ms: u64,
    last_scan_ms: u64,
    last_diag_ped: usize,
    last_diag_cz: u32,
    last_diag_club: &'static str,
    last_diag_ms: u64,
    in_strip_club: bool,
    venue_idx: Option<usize>,
}

impl ClubPatronState {
    fn at_jack_of_hearts(&self) -> bool {
        self.venue_idx.is_some_and(|i| CLUB_VENUES[i].arch_key == JACK_OF_HEARTS_ARCH_KEY)
    }

    fn joh_accept(&mut self, input: &PatronInput, now: u64) -> bool {
        if !self.at_jack_of_hearts() || !self.prompt_wanted || !input.accept_held {
            self.accept_started_ms = None;
        } else if input.accept_pressed {
            self.accept_started_ms = Some(now);
        } else if self.accept_started_ms.is_some_and(|start| now.saturating_sub(start) >= 650) {
            self.accept_started_ms = None;
            return true;
        }
        false
    }

    fn update_offer(&mut self, encore: bool, now: u64) -> bool {
        if !self.at_jack_of_hearts() {
            return encore;
        }
        if self.offer_window_open {
            return true;
        }
        if now.saturating_sub(self.dance_started_ms) < 500 {
            return false;
        }
        self.vip_cash.get_or_insert_with(crate::vip_cash::Watcher::start).eligible()
    }

    const fn new() -> Self {
        Self {
            dancer_ped: 0,
            launch_target: None,
            session_active: false,
            tip_count: 0,
            last_wallet_cash: None,
            last_wallet_check_ms: 0,
            last_candidate_seen_ms: 0,
            dance_started_ms: 0,
            offer_window_open: false,
            accept_started_ms: None,
            vip_cash: None,
            offer_free: false,
            last_status_log_ms: 0,
            last_visible_prompts: String::new(),
            last_prompt_log_ms: 0,
            prompt_wanted: false,
            pending_purchase: false,
            pending_launch: false,
            scene_active: false,
            cooldown_until_ms: 0,
            last_scan_ms: 0,
            last_diag_ped: 0,
            last_diag_cz: 0,
            last_diag_club: "",
            last_diag_ms: 0,
            in_strip_club: false,
            venue_idx: None,
        }
    }
}

static PATRON_STATE: Mutex<ClubPatronState> = Mutex::new(ClubPatronState::new());
static PATRON_ENABLED: AtomicBool = AtomicBool::new(true);
static PATRON_PROMPT_OWNED: AtomicBool = AtomicBool::new(false);
static PATRON_PROMPT_SHOWN: AtomicBool = AtomicBool::new(false);
static PATRON_WORK: AtomicBool = AtomicBool::new(false);
static PATRON_ENCORE_PROMPT_VISIBLE: AtomicBool = AtomicBool::new(false);
static PATRON_VISIBLE_PROMPT_TEXTS: Mutex<String> = Mutex::new(String::new());

pub fn patron_enabled() -> bool {
    PATRON_ENABLED.load(Ordering::Relaxed)
}

pub fn set_patron_enabled(on: bool) {
    PATRON_ENABLED.store(on, Ordering::Relaxed);
    if !on {
        patron_clear_prompt("patron switch off");
    }
}

fn patron_is_strip_club_name(name: Option<&str>) -> bool {
    matches!(name, Some("Jack of Hearts" | "Delights Cabaret" | "NINE1NINE" | "Vice Strip Club"))
}

fn patron_venue_index(name: Option<&str>) -> Option<usize> {
    let name = name?;
    CLUB_VENUES.iter().position(|v| v.name.trim_start_matches("The ") == name)
}

/// True while a strip-club private dance / encore offer / Happy Ending overlay is active.
pub fn patron_private_dance_active() -> bool {
    PATRON_STATE
        .lock()
        .map(|ps| {
            ps.in_strip_club
                && (ps.session_active
                    || ps.offer_window_open
                    || ps.prompt_wanted
                    || ps.pending_purchase
                    || ps.pending_launch
                    || ps.scene_active)
        })
        .unwrap_or(false)
}

fn patron_booth_center(spec: &ClubVipBoothSpec) -> Vec3 {
    let outward = Vec3::new(-spec.heading_rad.sin(), spec.heading_rad.cos(), 0.0);
    Vec3::new(
        spec.seat_pos.x + outward.x * 1.40,
        spec.seat_pos.y + outward.y * 1.40,
        spec.floor_z + PED_STANDING_HALF_HEIGHT,
    )
}

fn patron_player_in_booth(spec: &ClubVipBoothSpec, ppos: Vec3) -> bool {
    let center = patron_booth_center(spec);
    let dz = ppos.z - center.z;
    ppos.dist_2d(center) <= PATRON_BOOTH_ZONE_RADIUS_M && (-1.15..=1.85).contains(&dz)
}

fn patron_in_joh_vip(ppos: Vec3) -> bool {
    JACK_OF_HEARTS_VIP_BOOTHS.iter().any(|spec| patron_player_in_booth(spec, ppos))
}

fn patron_is_encore_prompt_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    PATRON_ENCORE_PROMPT_KEYWORDS.iter().any(|k| lower.contains(*k))
}

/// Picks the seat/target for the VISF Happy Ending scene: verified Jack of Hearts booths when
/// applicable, otherwise the closest club VIP seat around the player, with a floor fallback.
fn patron_select_launch_target(ppos: Vec3, player: usize, venue: Option<&ClubVenue>) -> Option<PatronLaunchTarget> {
    let booth = venue.and_then(|v| {
        v.vip_booths.iter()
            .filter(|spec| patron_player_in_booth(spec, ppos))
            .min_by(|a, b| {
                ppos.dist_2d(patron_booth_center(a)).total_cmp(&ppos.dist_2d(patron_booth_center(b)))
            })
    });
    // Only the upstairs Jack of Hearts seats have calibrated heights and headings.
    if booth.is_none() || !venue.is_some_and(|v| v.arch_key == JACK_OF_HEARTS_ARCH_KEY) {
        if let Some(target) = furniture::scan_club_vip_seats(ppos, PATRON_BOOTH_ZONE_RADIUS_M, ppos.z)
            .into_iter()
            .filter(|seat| (seat.surface_z - ppos.z).abs() <= PATRON_DANCER_MAX_DZ_M)
            .min_by(|a, b| a.dist_to_player.total_cmp(&b.dist_to_player))
        {
            return Some(PatronLaunchTarget { target, label: "Scanned Club Seat" });
        }
    }
    if let Some(spec) = booth {
        let target = furniture::build_verified_club_booth_target(
            spec.seat_pos, spec.floor_z, spec.surface_z, spec.heading_rad, ppos,
        );
        return Some(PatronLaunchTarget { target, label: spec.label });
    }
    let floor_z = ppos.z - PED_STANDING_HALF_HEIGHT;
    let seat_pos = Vec3::new(ppos.x, ppos.y, floor_z + 0.46);
    let target = furniture::build_verified_club_booth_target(
        seat_pos,
        floor_z,
        floor_z + 0.46,
        entity_yaw(player),
        ppos,
    );
    Some(PatronLaunchTarget { target, label: "Club Floor Fallback" })
}

fn patron_dancer_score(distance_m: f32, cz_hash: Option<u32>, joh_vip: bool) -> Option<f32> {
    if !(0.25..=PATRON_DANCER_RANGE_M).contains(&distance_m) {
        return None;
    }
    if !joh_vip && cz_hash.is_none() && distance_m > PATRON_DANCER_CLOSE_RANGE_M {
        return None;
    }
    Some(distance_m - if cz_hash.is_some() { 0.25 } else { 0.0 })
}

fn patron_tip_counts_as_tip(drop_usd: i64) -> bool {
    (1..=PATRON_TIP_MAX_USD).contains(&drop_usd)
}

fn patron_offer_price_usd(tip_count: u32, venue: &ClubVenue) -> u32 {
    if tip_count >= PATRON_TIPS_FOR_OFFER { 0 } else { venue.upsell_bonus_usd }
}

fn patron_offer_label(tip_count: u32, venue: &ClubVenue) -> String {
    if tip_count >= PATRON_TIPS_FOR_OFFER {
        PATRON_HAPPY_ENDING_FREE_LABEL.to_owned()
    } else {
        format!("Accept Happy Ending (+${})", venue.upsell_bonus_usd)
    }
}

fn patron_reset_session(ps: &mut ClubPatronState) {
    ps.session_active = false;
    ps.tip_count = 0;
    ps.dancer_ped = 0;
    ps.last_candidate_seen_ms = 0;
    ps.last_wallet_cash = None;
    ps.last_wallet_check_ms = 0;
    ps.dance_started_ms = 0;
    ps.offer_window_open = false;
    ps.vip_cash = None;
    ps.accept_started_ms = None;
    ps.offer_free = false;
    ps.last_status_log_ms = 0;
    ps.prompt_wanted = false;
    ps.launch_target = None;
}

fn patron_clear_prompt(_reason: &str) {
    let had_prompt = if let Ok(mut ps) = PATRON_STATE.lock() {
        let had = ps.prompt_wanted || ps.pending_purchase || ps.pending_launch || ps.session_active;
        ps.pending_purchase = false;
        ps.pending_launch = false;
        patron_reset_session(&mut ps);
        had
    } else {
        false
    };
    if had_prompt || PATRON_PROMPT_SHOWN.load(Ordering::Acquire) || PATRON_PROMPT_OWNED.load(Ordering::Acquire) {
        PATRON_WORK.store(true, Ordering::Release);
    }
}

fn patron_sync_work_flag() {
    let busy_state = PATRON_STATE
        .lock()
        .map(|ps| {
            if ps.at_jack_of_hearts() {
                ps.pending_purchase || (ps.offer_window_open && ps.launch_target.is_none())
            } else {
                ps.session_active || ps.prompt_wanted || ps.pending_purchase || ps.pending_launch
            }
        })
        .unwrap_or(false);
    let shown = PATRON_PROMPT_SHOWN.load(Ordering::Acquire) || PATRON_PROMPT_OWNED.load(Ordering::Acquire);
    let work = busy_state || shown;
    if !work {
        PATRON_ENCORE_PROMPT_VISIBLE.store(false, Ordering::Release);
        if let Ok(mut texts) = PATRON_VISIBLE_PROMPT_TEXTS.lock() {
            texts.clear();
        }
    }
    PATRON_WORK.store(work, Ordering::Release);
}

fn patron_on_scene_stopped(user_exit: bool) {
    let now = crate::now_ms();
    let was_scene = if let Ok(mut ps) = PATRON_STATE.lock() {
        let was = ps.scene_active;
        ps.scene_active = false;
        ps.pending_purchase = false;
        ps.pending_launch = false;
        patron_reset_session(&mut ps);
        ps.cooldown_until_ms = now.saturating_add(PATRON_POST_SCENE_COOLDOWN_MS);
        was
    } else {
        false
    };
    if was_scene {
        undress::clear_protected_escort_entities();
        crate::prompt::reset_escort_latches();
        tracing::info!(
            "intimacy[club-patron]: VIP Happy Ending scene stopped (user_exit={user_exit}) -> patron cooldown {}ms",
            PATRON_POST_SCENE_COOLDOWN_MS
        );
    }
}

/// Monitors Wallet cash drops during the native private dance to count tips.
fn patron_monitor_tips(now_ms: u64) {
    let mut tip_event: Option<(i64, i64, u32)> = None;
    {
        let Ok(mut ps) = PATRON_STATE.lock() else { return };
        if !ps.session_active || ps.scene_active || ps.pending_purchase || ps.pending_launch {
            return;
        }
        // Jack of Hearts debits a whole cash stack, independent of individual throws.
        if ps.at_jack_of_hearts() {
            return;
        }
        if now_ms.saturating_sub(ps.last_wallet_check_ms) < PATRON_WALLET_POLL_MS {
            return;
        }
        ps.last_wallet_check_ms = now_ms;
        let Some(snap) = (unsafe { snapshot_player_cash_locked() }) else {
            return;
        };
        let cur = snap.sp_96f2;
        if let Some(prev) = ps.last_wallet_cash {
            if cur < prev {
                let drop = prev - cur;
                if patron_tip_counts_as_tip(drop) {
                    ps.tip_count = ps.tip_count.saturating_add(1);
                    tip_event = Some((drop, cur, ps.tip_count));
                }
            }
        }
        ps.last_wallet_cash = Some(cur);
    }
    if let Some((drop, cur, count)) = tip_event {
        tracing::info!(
            "intimacy[club-patron]: tip detected (-${drop}, wallet=${cur}, tips={count}/{PATRON_TIPS_FOR_OFFER})"
        );
        if count == PATRON_TIPS_FOR_OFFER {
            tracing::info!(
                "intimacy[club-patron]: {} tips reached -> finish the dance for a FREE Happy Ending offer",
                PATRON_TIPS_FOR_OFFER
            );
            undress::request_toast(
                "SHE'S IMPRESSED",
                "She's impressed - finish the dance for a special offer.",
                3.5,
            );
        }
    }
}

/// Runs on the script thread under RVA_NATIVES_LOCK: syncs the patron prompt and handles cash payment.
unsafe fn patron_pump_script_thread_locked(now_ms: u64) {
    let visible_prompts = crate::prompt::visible_prompt_texts();
    PATRON_ENCORE_PROMPT_VISIBLE.store(
        visible_prompts.iter().any(|t| patron_is_encore_prompt_text(t)),
        Ordering::Release,
    );
    if let Ok(mut texts) = PATRON_VISIBLE_PROMPT_TEXTS.lock() {
        *texts = visible_prompts.join(" | ");
    }
    patron_monitor_tips(now_ms);
    // Resolve the scene seat target once on the script thread (furniture scans must not run on
    // the render/frame thread: they can block on the native lock and TDR the GPU).
    let need_target = PATRON_STATE
        .lock()
        .map(|ps| {
            ps.offer_window_open
                && ps.launch_target.is_none()
                && !ps.pending_purchase
                && !ps.pending_launch
                && !ps.scene_active
        })
        .unwrap_or(false);
    if need_target {
        if let Some(player) = local_player_ped() {
            if let Some(ppos) = entity_world_pos(player) {
                let venue = PATRON_STATE.lock().ok()
                    .and_then(|ps| ps.venue_idx)
                    .and_then(|idx| CLUB_VENUES.get(idx));
                let resolved = patron_select_launch_target(ppos, player, venue);
                if let Ok(mut ps) = PATRON_STATE.lock() {
                    if ps.offer_window_open
                        && !ps.pending_purchase
                        && !ps.pending_launch
                        && !ps.scene_active
                    {
                        ps.launch_target = resolved;
                        if let Some(lt) = resolved {
                            tracing::info!(
                                "intimacy[club-patron]: resolved Happy Ending seat target '{}' anchor=({:.2},{:.2},{:.2})",
                                lt.label,
                                lt.target.anchor_pos.x,
                                lt.target.anchor_pos.y,
                                lt.target.anchor_pos.z
                            );
                        } else {
                            tracing::warn!(
                                "intimacy[club-patron]: no seat target resolved for player=({:.2},{:.2},{:.2})",
                                ppos.x,
                                ppos.y,
                                ppos.z
                            );
                        }
                    }
                }
            }
        }
    }
    let (want_prompt, pending_purchase, offer_free, tip_count, venue) = {
        let Ok(ps) = PATRON_STATE.lock() else { return };
        let venue = ps.venue_idx.and_then(|i| CLUB_VENUES.get(i)).unwrap_or(&CLUB_VENUES[0]);
        (
            ps.prompt_wanted && !ps.at_jack_of_hearts(),
            ps.pending_purchase,
            ps.offer_free,
            ps.tip_count,
            venue,
        )
    };

    if want_prompt {
        if !PATRON_PROMPT_SHOWN.load(Ordering::Acquire) {
            let offer_label = patron_offer_label(tip_count, venue);
            if crate::prompt::set_escort_prompts(None, Some(offer_label.as_str()), None) {
                PATRON_PROMPT_OWNED.store(true, Ordering::Release);
                PATRON_PROMPT_SHOWN.store(true, Ordering::Release);
                PROMPT_CLEAR_PENDING.store(false, Ordering::Release);
            } else {
                PATRON_WORK.store(true, Ordering::Release);
            }
        }
    } else if PATRON_PROMPT_SHOWN.load(Ordering::Acquire) || PATRON_PROMPT_OWNED.load(Ordering::Acquire) {
        if crate::prompt::set_escort_prompts(None, None, None) {
            PATRON_PROMPT_OWNED.store(false, Ordering::Release);
            PATRON_PROMPT_SHOWN.store(false, Ordering::Release);
        } else {
            PATRON_WORK.store(true, Ordering::Release);
        }
    }

    if !pending_purchase {
        patron_sync_work_flag();
        return;
    }

    let (dancer_ped, launch_target) = {
        let Ok(mut ps) = PATRON_STATE.lock() else { return };
        if !ps.pending_purchase {
            return;
        }
        ps.pending_purchase = false;
        (ps.dancer_ped, ps.launch_target)
    };
    if dancer_ped == 0
        || !is_ped_live(dancer_ped)
        || is_ped_dead_or_dying(dancer_ped)
        || launch_target.is_none()
    {
        tracing::warn!(
            "intimacy[club-patron]: happy ending purchase cancelled - dancer/seat no longer valid (dancer={dancer_ped:#x})"
        );
        if let Ok(mut ps) = PATRON_STATE.lock() {
            ps.launch_target = None;
        }
        patron_sync_work_flag();
        return;
    }
    if offer_free {
        if let Ok(mut ps) = PATRON_STATE.lock() {
            ps.prompt_wanted = false;
            patron_reset_session(&mut ps);
            ps.dancer_ped = dancer_ped;
            ps.launch_target = launch_target;
            ps.pending_launch = true;
            ps.cooldown_until_ms = now_ms.saturating_add(PATRON_POST_SCENE_COOLDOWN_MS);
        }
        tracing::info!(
            "intimacy[club-patron]: free VIP Happy Ending claimed -> queued VISF scene (dancer={dancer_ped:#x}, seat='{}')",
            launch_target.map(|t| t.label).unwrap_or("")
        );
        patron_sync_work_flag();
        return;
    }
    let price = patron_offer_price_usd(tip_count, venue);
    let wallet = unsafe { snapshot_player_cash_locked() };
    let enough = wallet.is_some_and(|s| s.sp_96f2 >= price as i64);
    if !enough {
        tracing::info!(
            "intimacy[club-patron]: happy ending needs ${price} Wallet cash (wallet={:?}) -> declined",
            wallet.map(|s| s.sp_96f2)
        );
        undress::request_toast(
            "VIP HAPPY ENDING",
            &format!("You need ${price} cash for a Happy Ending."),
            3.5,
        );
        if let Ok(mut ps) = PATRON_STATE.lock() {
            if ps.dancer_ped == dancer_ped && is_ped_live(dancer_ped) && !is_ped_dead_or_dying(dancer_ped) {
                ps.prompt_wanted = true;
            }
        }
        patron_sync_work_flag();
        return;
    }
    let paid = unsafe { remove_player_cash_locked(price) }.map(|r| r.deducted_usd).unwrap_or(0);
    if paid > 0 {
        if let Ok(mut ps) = PATRON_STATE.lock() {
            ps.prompt_wanted = false;
            patron_reset_session(&mut ps);
            ps.dancer_ped = dancer_ped;
            ps.launch_target = launch_target;
            ps.pending_launch = true;
            ps.cooldown_until_ms = now_ms.saturating_add(PATRON_POST_SCENE_COOLDOWN_MS);
        }
        tracing::info!(
            "intimacy[club-patron]: paid ${paid} for VIP Happy Ending -> queued VISF scene (dancer={dancer_ped:#x}, seat='{}')",
            launch_target.map(|t| t.label).unwrap_or("")
        );
    } else {
        tracing::warn!("intimacy[club-patron]: remove_player_cash_locked(${price}) failed");
        undress::request_toast("VIP HAPPY ENDING", "Payment failed - try again.", 3.0);
        if let Ok(mut ps) = PATRON_STATE.lock() {
            ps.prompt_wanted = true;
        }
    }
    patron_sync_work_flag();
}

fn tick_jason_patron_frame(
    player: usize,
    ppos: Vec3,
    in_veh: Option<usize>,
    game_foreground: bool,
    game_paused: bool,
    now: u64,
    input: PatronInput,
) {
    let launch = {
        let Ok(mut ps) = PATRON_STATE.lock() else { return };
        if ps.pending_launch {
            ps.pending_launch = false;
            Some((ps.dancer_ped, ps.launch_target, ps.at_jack_of_hearts()))
        } else {
            None
        }
    };
    if let Some((dancer_ped, launch_target, joh)) = launch {
        let dancer_live = dancer_ped != 0
            && is_ped_live(dancer_ped)
            && !is_ped_dead_or_dying(dancer_ped);
        let still_in_vip = !joh || (dancer_live && patron_in_joh_vip(ppos)
            && entity_world_pos(dancer_ped).is_some_and(|pos| {
                pos.dist_2d(ppos) <= PATRON_DANCER_RANGE_M
                    && (pos.z - ppos.z).abs() <= PATRON_DANCER_MAX_DZ_M
            }));
        match (dancer_live && still_in_vip, launch_target) {
            (true, Some(lt)) => {
                undress::set_protected_escort_entities(dancer_ped, 0);
                let profile = undress::detect_female_profile_for_ped(dancer_ped);
                undress::register_ped_nude_profile(dancer_ped, profile);
                if crate::start_escort_scene(dancer_ped, 0, true, Some(lt.target)) {
                    if let Ok(mut ps) = PATRON_STATE.lock() {
                        ps.scene_active = true;
                        ps.dancer_ped = dancer_ped;
                        ps.launch_target = None;
                        ps.prompt_wanted = false;
                    }
                    tracing::info!(
                        "intimacy[club-patron]: launched VISF Happy Ending on {} (player=Jason, dancer={dancer_ped:#x}, anchor=({:.2},{:.2},{:.2}), ppos=({:.2},{:.2},{:.2}))",
                        lt.label,
                        lt.target.anchor_pos.x,
                        lt.target.anchor_pos.y,
                        lt.target.anchor_pos.z,
                        ppos.x,
                        ppos.y,
                        ppos.z
                    );
                } else {
                    undress::clear_protected_escort_entities();
                    if let Ok(mut ps) = PATRON_STATE.lock() {
                        ps.launch_target = None;
                    }
                    tracing::warn!(
                        "intimacy[club-patron]: start_escort_scene failed for dancer={dancer_ped:#x} on {}",
                        lt.label
                    );
                    undress::request_toast("VIP HAPPY ENDING", "Could not start scene - try again.", 3.0);
                }
            }
            _ => {
                if let Ok(mut ps) = PATRON_STATE.lock() {
                    ps.launch_target = None;
                }
                tracing::warn!(
                    "intimacy[club-patron]: launch cancelled - dancer={dancer_ped:#x} or seat target invalid"
                );
            }
        }
        patron_sync_work_flag();
        return;
    }

    let in_scene = PATRON_STATE.lock().map(|ps| ps.scene_active).unwrap_or(false);
    if in_scene {
        if let Ok(mut ps) = PATRON_STATE.lock() {
            ps.prompt_wanted = false;
            ps.pending_purchase = false;
        }
        patron_sync_work_flag();
        return;
    }

    let gating_ok = game_foreground
        && !game_paused
        && in_veh.is_none()
        && !is_cellphone_active()
        && !crate::native_ui::is_modal_open()
        && crate::bootycall::active_companion_ped().is_none();
    if !gating_ok {
        if let Ok(mut ps) = PATRON_STATE.lock() {
            if ps.session_active || ps.prompt_wanted || ps.dancer_ped != 0 {
                patron_reset_session(&mut ps);
            }
        }
        patron_sync_work_flag();
        return;
    }

    let scan_due = PATRON_STATE
        .lock()
        .map(|ps| now.saturating_sub(ps.last_scan_ms) >= PATRON_SCAN_INTERVAL_MS)
        .unwrap_or(false);
    let mut offer_toast = None;
    if scan_due {
        let encore_visible = PATRON_ENCORE_PROMPT_VISIBLE.load(Ordering::Acquire);
        let prompts_joined = PATRON_VISIBLE_PROMPT_TEXTS
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default();
        let club_name = crate::flirt::detect_club_context(ppos);
        let venue_idx = patron_venue_index(club_name);
        let joh = club_name == Some("Jack of Hearts");
        let joh_vip = joh && patron_in_joh_vip(ppos);
        if let Ok(mut ps) = PATRON_STATE.lock() {
            ps.last_scan_ms = now;
            ps.in_strip_club = patron_is_strip_club_name(club_name);
            if ps.session_active && ps.venue_idx != venue_idx && !ps.pending_purchase {
                patron_reset_session(&mut ps);
            }
            if !ps.offer_window_open && !ps.pending_purchase {
                ps.venue_idx = venue_idx;
            }
            if (club_name.is_some() || encore_visible)
                && prompts_joined != ps.last_visible_prompts
                && now.saturating_sub(ps.last_prompt_log_ms) >= 500
            {
                ps.last_visible_prompts = prompts_joined.clone();
                ps.last_prompt_log_ms = now;
                tracing::info!(
                    "intimacy[club-patron]: visible prompts club={:?} encore={} [{}]",
                    club_name,
                    encore_visible,
                    prompts_joined
                );
            }
            if now < ps.cooldown_until_ms || (joh && !joh_vip) {
                if ps.session_active
                    || ps.prompt_wanted
                    || ps.dancer_ped != 0
                    || ps.launch_target.is_some()
                {
                    patron_reset_session(&mut ps);
                }
            } else if club_name.is_some() || encore_visible {
                let mut best_dancer: Option<(usize, u32, f32, Option<u32>, f32)> = None;
                let mut closest_diag: Option<(usize, u32, f32, f32, u32)> = None;
                for_each_live_ped(player, |ped, pos, _| {
                    if is_ped_dead_or_dying(ped) || ped_current_vehicle(ped).is_some() {
                        return;
                    }
                    if !is_ped_female_human(ped) || is_lucia_ped(ped) || is_mandy_ped(ped) {
                        return;
                    }
                    let dz = (pos.z - ppos.z).abs();
                    if dz > PATRON_DANCER_MAX_DZ_M {
                        return;
                    }
                    let d = ppos.dist_2d(pos);
                    if d > PATRON_DANCER_RANGE_M + 0.8 {
                        return;
                    }
                    let cz = ped_cz_staff_roster_hash_native(ped);
                    let cz_val = cz.unwrap_or(0);
                    if closest_diag.is_none_or(|(_, _, cd, _, _)| d < cd) {
                        closest_diag = Some((ped, entity_handle(ped).unwrap_or(0), d, dz, cz_val));
                    }
                    if let Some(score) = patron_dancer_score(d, cz, joh_vip) {
                        if joh_vip && ps.vip_cash.is_some() && ped != ps.dancer_ped {
                            return;
                        }
                        if best_dancer.is_none_or(|(_, _, bd, _, _)| d < bd) {
                            best_dancer = Some((ped, entity_handle(ped).unwrap_or(0), d, cz, score));
                        }
                    }
                });
                if let Some((ped, _handle, d, cz, _score)) = best_dancer {
                    let is_new_session = !ps.session_active || ps.dancer_ped != ped;
                    if is_new_session {
                        let old_tips = ps.tip_count;
                        patron_reset_session(&mut ps);
                        ps.session_active = true;
                        ps.dancer_ped = ped;
                        ps.last_candidate_seen_ms = now;
                        ps.dance_started_ms = now;
                        ps.last_wallet_cash = None;
                        ps.last_wallet_check_ms = 0;
                        ps.tip_count = 0;
                        tracing::info!(
                            "intimacy[club-patron]: private dance session started club={:?} dancer={ped:#x} dist={d:.2}m cz={:#x} (tips 0/{PATRON_TIPS_FOR_OFFER}, prev_tips={old_tips})",
                            club_name,
                            cz.unwrap_or(0)
                        );
                    } else {
                        ps.last_candidate_seen_ms = now;
                    }
                    let open = ps.update_offer(encore_visible, now);
                    let free = joh_vip || ps.tip_count >= PATRON_TIPS_FOR_OFFER;
                    if open && (!ps.offer_window_open || ps.offer_free != free) {
                        let venue = &CLUB_VENUES[ps.venue_idx.unwrap_or(0)];
                        let price = if free { 0 } else { venue.upsell_bonus_usd };
                        offer_toast = Some((price, ps.tip_count, joh_vip));
                        PATRON_PROMPT_SHOWN.store(false, Ordering::Release);
                        tracing::info!(
                            "intimacy[club-patron]: offer club={club_name:?} dancer={ped:#x} tips={} price={price} encore={encore_visible}",
                            ps.tip_count
                        );
                    }
                    ps.offer_free = free;
                    ps.offer_window_open = open;
                    ps.prompt_wanted = open && !ps.pending_purchase && !ps.pending_launch;
                    if now.saturating_sub(ps.last_status_log_ms) >= 5_000 {
                        ps.last_status_log_ms = now;
                        tracing::info!(
                            "intimacy[club-patron]: session club={:?} dancer={ped:#x} tips={}/{} encore_visible={} window_open={}",
                            club_name,
                            ps.tip_count,
                            PATRON_TIPS_FOR_OFFER,
                            encore_visible,
                            ps.offer_window_open
                        );
                    }
                } else {
                    if ps.session_active
                        && now.saturating_sub(ps.last_candidate_seen_ms) <= PATRON_SESSION_LOST_GRACE_MS
                    {
                        // Keep the tip count through brief detection flickers while she is still near.
                    } else if ps.session_active || ps.prompt_wanted || ps.dancer_ped != 0 {
                        let had_tips = ps.tip_count;
                        patron_reset_session(&mut ps);
                        if had_tips > 0 {
                            tracing::info!(
                                "intimacy[club-patron]: private dance session ended/lost with {had_tips} tip(s) -> reset"
                            );
                        }
                    }
                    if let Some((ped, handle, d, dz, cz_val)) = closest_diag {
                        let club_id = club_name.unwrap_or("");
                        let changed = ps.last_diag_ped != ped
                            || ps.last_diag_cz != cz_val
                            || ps.last_diag_club != club_id
                            || now.saturating_sub(ps.last_diag_ms) >= 5_000;
                        if changed {
                            ps.last_diag_ped = ped;
                            ps.last_diag_cz = cz_val;
                            ps.last_diag_club = club_id;
                            ps.last_diag_ms = now;
                            tracing::info!(
                                "intimacy[club-patron]: diag club={:?} player=({:.2},{:.2},{:.2}) closest_female ped={ped:#x} handle={handle:#x} dist={d:.2}m dz={dz:.2}m cz={cz_val:#x} accepted=false",
                                club_name,
                                ppos.x,
                                ppos.y,
                                ppos.z
                            );
                        }
                    }
                }
            } else if ps.session_active
                || ps.prompt_wanted
                || ps.dancer_ped != 0
                || ps.launch_target.is_some()
            {
                patron_reset_session(&mut ps);
            }
        }
    }
    if let Some((price, tip_count, joh)) = offer_toast {
        let offer_free = price == 0;
        if joh {
            undress::request_toast("FREE VIP HAPPY ENDING", "Hold X (Xbox) or G (keyboard) to accept.", 5.0);
        } else if offer_free {
            undress::request_toast(
                "SHE'S OFFERING",
                "She's offering you a FREE VIP Happy Ending after those tips!",
                4.0,
            );
        } else {
            undress::request_toast(
                "VIP HAPPY ENDING",
                &format!("She's offering you a VIP Happy Ending (+${price})."),
                4.0,
            );
        }
        tracing::info!(
            "intimacy[club-patron]: dancer offers Happy Ending (free={offer_free}, tips={tip_count}/{PATRON_TIPS_FOR_OFFER})"
        );
    }

    let (direct, should_poll) = {
        let Ok(mut ps) = PATRON_STATE.lock() else { return };
        let direct = ps.joh_accept(&input, now) && patron_in_joh_vip(ppos)
            && now.saturating_sub(ps.last_candidate_seen_ms) <= PATRON_SCAN_INTERVAL_MS * 2;
        (direct, !ps.at_jack_of_hearts() && ps.prompt_wanted && !ps.pending_purchase)
    };
    let encore_accept = should_poll && PATRON_PROMPT_SHOWN.load(Ordering::Acquire)
        && crate::prompt::poll_escort_triggered().1;
    if direct || encore_accept {
        if let Ok(mut ps) = PATRON_STATE.lock() {
            if ps.prompt_wanted
                && !ps.pending_purchase
                && (!direct || ps.launch_target.is_some())
                && ps.dancer_ped != 0
                && is_ped_live(ps.dancer_ped)
                && !is_ped_dead_or_dying(ps.dancer_ped)
            {
                ps.pending_purchase = true;
                ps.prompt_wanted = false;
                tracing::info!(
                    "intimacy[club-patron]: player requested VIP Happy Ending (direct={direct}, dancer={:#x}, seat='{}')",
                    ps.dancer_ped,
                    ps.launch_target.map(|t| t.label).unwrap_or("none")
                );
            }
        }
    }
    patron_sync_work_flag();
}
const PATRON_OFFER_RANGE_M: f32 = 2.85;
const VIP_BOOTH_SCAN_RADIUS_M: f32 = 45.0;
const STAGE_CROWD_SCAN_RADIUS_M: f32 = 26.0;
const MAX_STAGE_CROWD: usize = 4;
const LEAVE_CLUB_GRACE_MS: u64 = 6_500;

/// Native fade-to-black timings for immersive private VIP booth entry & return transitions.
const BOOTH_FADE_OUT_MS: u32 = 500;
const BOOTH_FADE_IN_MS: u32 = 600;
const BOOTH_FADE_MIN_WAIT_MS: u64 = 350;
const BOOTH_FADE_OUT_TIMEOUT_MS: u64 = 950;
const BOOTH_HOLD_LAP_MIN_MS: u64 = 280;
const BOOTH_HOLD_LAP_MAX_MS: u64 = 900;
const BOOTH_HOLD_VISF_MIN_MS: u64 = 380;
const BOOTH_HOLD_VISF_MAX_MS: u64 = 1_100;
const BOOTH_HOLD_RETURN_MS: u64 = 240;
const BOOTH_FADE_FAILSAFE_MS: u64 = 3_500;

//NINEONENINE Stage Dance Position Coords, vectors are based on one of the dancers.
const NINE1NINE_STAGE_DANCE_POS: Vec3 =
    Vec3::new(-679.38, 497.18, 5.74);
const NINE1NINE_STAGE_DANCE_YAW_RAD: f32 = -0.79761547;
const NINE1NINE_STAGE_PROMPT_RADIUS_M: f32 = 1.95;

/// Verified `anm_paper` (`data.rpf@0xb07000`, `fxlists.rpf` row 30) 3D flying dollar-bill PTFX!
/// Uses the game's real 3D cash-bill debris meshes (`ptfx_model_debris_paper_cash_01..04`).
pub const PTFX_ASSET_ANM_PAPER: u32 = 0x2F7E_8980; // joaat("anm_paper")
pub const FX_CASH_THROWN: u32 = 0xE5F4_3F86; // joaat("anm_paper_cash_thrown")
pub const FX_CASH_FALLING: u32 = 0x90BC_B53C; // joaat("anm_paper_cash_falling")
pub const FX_CASH_RAIN_VARIANTS: [u32; 3] = [
    0x154F_21C6, // joaat("anm_paper_cash_make_it_rain")
    0xD463_39FA, // joaat("anm_paper_cash_make_it_rain_v2")
    0xC0B0_1294, // joaat("anm_paper_cash_make_it_rain_v3")
];

// ============================================================================
// Verified Native Paired Lap Dance & Make-It-Rain Clip Catalogs
// ============================================================================

/// Paired native `1m_1f` VIP lap dance move (`ped_00` = Lucia, `ped_01` = Seated Customer),
/// with exact synchronized-scene relative mover transforms (`movertranslation` `0x7e58c0a0` &
/// `moverrotation` `0x103ca38a`) decoded directly from `anim.rpf` in `ped_01`'s local frame
/// (`+X = right`, `+Y = fwd`, `+Z = up`, `dyaw = CCW rad around +Z`).
/// Required because `TASK_SCRIPTED_ANIMATION` plays each clip at the ped's own world transform
/// without applying the synchronized-scene initial mover offset & rotation.
#[derive(Clone, Copy)]
pub(crate) struct PairedLapMove {
    label: &'static str,
    dict: &'static str,
    clip_female: &'static str,
    clip_male: &'static str,
    female_right: f32,
    female_fwd: f32,
    female_dz: f32,
    female_dyaw_deg: f32,
}

const LAP_DANCE_MOVES: &[PairedLapMove] = &[
    PairedLapMove {
        label: "Front Lap Dance",
        dict: "scripted@non_interactive_events@club@delights@private_dance@dancer_private_dance",
        clip_female: "loop_front_1m_1f_ped_00",
        clip_male: "loop_front_1m_1f_ped_01",
        female_right: -0.019,
        female_fwd: 0.680,
        female_dz: -0.001,
        female_dyaw_deg: 179.3,
    },
    PairedLapMove {
        label: "Front Tease Flourish",
        dict: "scripted@non_interactive_events@club@delights@private_dance@dancer_private_dance",
        clip_female: "flourish_front_1_1m_1f_ped_00",
        clip_male: "flourish_front_1_1m_1f_ped_01",
        female_right: -0.020,
        female_fwd: 0.570,
        female_dz: -0.001,
        female_dyaw_deg: 179.3,
    },
    PairedLapMove {
        label: "Rear Lap Grind",
        dict: "scripted@non_interactive_events@club@delights@private_dance@dancer_private_dance",
        clip_female: "loop_rear_1m_1f_ped_00",
        clip_male: "loop_rear_1m_1f_ped_01",
        female_right: -0.012,
        female_fwd: 0.601,
        female_dz: -0.001,
        female_dyaw_deg: 4.8,
    },
    PairedLapMove {
        label: "Rear Twerk Flourish",
        dict: "scripted@non_interactive_events@club@delights@private_dance@dancer_private_dance",
        clip_female: "flourish_rear_1_1m_1f_ped_00",
        clip_male: "flourish_rear_1_1m_1f_ped_01",
        female_right: -0.012,
        female_fwd: 0.601,
        female_dz: -0.001,
        female_dyaw_deg: 4.8,
    },
    PairedLapMove {
        label: "On-Top Straddle",
        dict: "scripted@non_interactive_events@club@delights@private_dance@dancer_private_dance",
        clip_female: "loop_top_1m_1f_ped_00",
        clip_male: "loop_top_1m_1f_ped_01",
        female_right: -0.236,
        female_fwd: 0.231,
        female_dz: -0.001,
        female_dyaw_deg: -127.7,
    },
    PairedLapMove {
        label: "On-Top Flourish",
        dict: "scripted@non_interactive_events@club@delights@private_dance@dancer_private_dance",
        clip_female: "flourish_top_1_1m_1f_ped_00",
        clip_male: "flourish_top_1_1m_1f_ped_01",
        female_right: -0.236,
        female_fwd: 0.231,
        female_dz: -0.001,
        female_dyaw_deg: -127.7,
    },
    PairedLapMove {
        label: "VIP Hands-On Tease",
        dict: "scripted@non_interactive_events@club@vip@hangout@handsy",
        clip_female: "handsy_sitting_loop_ped_00",
        clip_male: "handsy_sitting_loop_ped_01",
        female_right: 0.235,
        female_fwd: 0.218,
        female_dz: -0.035,
        female_dyaw_deg: 92.9,
    },
];

/// Verified Jack of Hearts standing patron "Make It Rain" & cheering clips (`anim.rpf`).
#[derive(Clone, Copy)]
struct CrowdRainClip {
    dict: &'static str,
    clip: &'static str,
}

const CROWD_RAIN_CLIPS: &[CrowdRainClip] = &[
    CrowdRainClip {
        dict: "ambient@scenarios@lite@stand@joh@makeitrain@near@male_a@average@idles@idle_prop",
        clip: "idle_g",
    },
    CrowdRainClip {
        dict: "ambient@scenarios@lite@stand@joh@makeitrain@near@male_a@average@base",
        clip: "base",
    },
    CrowdRainClip {
        dict: "ambient@scenarios@lite@stand@joh@makeitrain@near@male_a@average@idles@idle_prop",
        clip: "idle_h",
    },
    CrowdRainClip {
        dict: "ambient@scenarios@lite@stand@joh@makeitrain@near@male_a@average@idles@idle_med",
        clip: "idle_e",
    },
    CrowdRainClip {
        dict: "ambient@scenarios@lite@stand@joh@makeitrain@near@male_b@average@base",
        clip: "base",
    },
];

// ============================================================================
// State Machine Types
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftOutfit {
    KeepCurrent,
    StageLingerie,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClubPhase {
    OffShift,
    ClockInModal,
    OnShiftFloor,
    OfferModal,
    EnteringVipBooth,
    LapDancing,
    UpsellModal,
    InVisfVipScene,
    InVipBoothIdle,
    LeavingVipBooth,
    // NINE1NINE
    EnteringNine1NineStage,
    OnNine1NineStage,
    LeavingNine1NineStage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoothFadeStage {
    Done,
    NeedFadeOut,
    WaitingBlack,
    HoldingBlackBeforeFadeIn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LapStripStage {
    ShiftOutfit,
    TopOff,
    FullNude,
}

#[derive(Clone, Copy)]
struct CrowdPatron {
    ped: usize,
    slot_pos: Vec3,
    clip_idx: usize,
    configured: bool,
    arrived: bool,
    arrived_at_ms: u64,
    anim_dict_requested: bool,
    anim_playing: bool,
    last_cmd_ms: u64,
    next_clip_swap_ms: u64,
    next_bill_throw_ms: u64,
}

#[derive(Clone, Copy)]
struct CashPtfxBurst {
    effect_hash: u32,
    pos: Vec3,
    rot_deg: Vec3,
    scale: f32,
}

#[derive(Clone, Copy)]
struct PairedAnimReq {
    dict_hash: u32,
    clip_f_hash: u32,
    clip_m_hash: u32,
    label: &'static str,
    dict_name: &'static str,
    requested_ms: u64,
    dict_requested: bool,
    dispatched: bool,
    attempts_remaining: usize,
}

#[derive(Clone, Copy)]
struct PendingCashPayout {
    amount_usd: u32,
    toast_title: &'static str,
    is_tip: bool,
}

#[derive(Clone, Copy)]
struct PendingCashVerify {
    before: LiveCashSnapshot,
    added_usd: u32,
    op_id: u32,
    verify_at_ms: u64,
}

struct StripClubState {
    phase: ClubPhase,
    venue_idx: Option<usize>,
    shift_outfit: ShiftOutfit,
    outside_since_ms: u64,
    last_venue_scan_ms: u64,
    last_patron_scan_ms: u64,

    // Shift stats (shown on clock-out summary)
    shift_tips_usd: u32,
    shift_dances_usd: u32,
    shift_dances_count: u32,
    shift_vip_count: u32,

    // Stage pole crowd (real live club patrons only — zero fake spawns) & native `anm_paper` PTFX
    was_pole_dancing: bool,
    pole_started_ms: u64,
    last_pole_move_idx: usize,
    last_pole_outfit_stage: u8,
    stage_hype: u32,
    next_tip_ms: u64,
    rain_variant_counter: usize,
    ptfx_requested: bool,
    ptfx_loaded: bool,
    pending_ptfx: Vec<CashPtfxBurst>,
    crowd: Vec<CrowdPatron>,
    last_crowd_log_count: usize,
    pending_stop_crowd: Vec<(usize, u32, u32)>,

    // Nearby floor patron & active VIP customer
    nearby_patron: Option<(usize, Vec3, f32)>,
    client_ped: usize,
    client_configured: bool,
    client_agreed_vip_upfront: bool,
    client_entered_phase_ms: u64,
    last_client_cmd_ms: u64,
    pending_dismiss_clients: Vec<usize>,
    declined_patrons: Vec<(usize, u64)>,

    // VIP booth seats, fade-to-black transition, saved floor return spot & active lap dance state
    active_vip_seat: Option<FurnitureTarget>,
    active_vip_booth_label: &'static str,
    pre_booth_return: Option<(Vec3, f32)>,
    pre_stage_return: Option<(Vec3, f32)>, // Save LuciaPlayer original position in nineonenine club for dancing
    booth_fade_stage: BoothFadeStage,
    booth_fade_stage_ms: u64,
    screen_faded_by_us: bool,
    screen_faded_since_ms: u64,
    pending_force_fade_in: bool,
    lap_move_idx: usize,
    lap_strip: LapStripStage,
    lap_started_ms: u64,
    lap_nudge_pos: Vec3,
    lap_nudge_yaw: f32,
    lap_anim_req: Option<PairedAnimReq>,
    lap_active_anim: Option<(u32, u32, u32)>,
    pending_stop_lap_anim: Option<(usize, usize, u32, u32, u32)>,
    pending_launch_visf: Option<(usize, FurnitureTarget)>,
    pending_reapply_shift_outfit_at_ms: u64,

    // Native prompts, objective bar & real cash queue
    prompt_primary: Option<&'static str>,
    prompt_secondary: Option<&'static str>,
    prompt_cancel: Option<&'static str>,
    prompts_dirty: bool,
    desired_objective: Option<String>,
    last_objective_sent: String,
    last_objective_ms: u64,
    pending_payouts: Vec<PendingCashPayout>,
    pending_cash_verify: Option<PendingCashVerify>,

    // Native stage-stripper clearing, per-stage-cluster scenario blocking & trespass authorization
    // (ALL native entity/scenario/trespass mutations run strictly on the script thread inside
    // `pump_script_thread_locked` under `RVA_NATIVES_LOCK`!)
    saved_trespass: SavedPlayerTrespass,
    scenario_block_areas: Vec<(i32, Vec3, Vec3)>,
    pending_remove_block_handles: Vec<i32>,
    dismissed_peds: Vec<(usize, u64)>,
    pending_stage_sweep: bool,
    pending_stage_sweep_initial: bool,
    pending_enable_trespass: bool,
    pending_disable_trespass: bool,
    club_floor_z: f32,
    active_stage_floor_z: f32,
    active_crowd_floor_z: f32,
    logged_first_ptfx: bool,
    last_stage_sweep_ms: u64,
    last_trespass_refresh_ms: u64,
}

impl StripClubState {
    const fn new() -> Self {
        Self {
            phase: ClubPhase::OffShift,
            venue_idx: None,
            shift_outfit: ShiftOutfit::KeepCurrent,
            outside_since_ms: 0,
            last_venue_scan_ms: 0,
            last_patron_scan_ms: 0,
            shift_tips_usd: 0,
            shift_dances_usd: 0,
            shift_dances_count: 0,
            shift_vip_count: 0,
            was_pole_dancing: false,
            pole_started_ms: 0,
            last_pole_move_idx: 0,
            last_pole_outfit_stage: 0,
            stage_hype: 20,
            next_tip_ms: 0,
            rain_variant_counter: 0,
            ptfx_requested: false,
            ptfx_loaded: false,
            pending_ptfx: Vec::new(),
            crowd: Vec::new(),
            last_crowd_log_count: usize::MAX,
            pending_stop_crowd: Vec::new(),
            nearby_patron: None,
            client_ped: 0,
            client_configured: false,
            client_agreed_vip_upfront: false,
            client_entered_phase_ms: 0,
            last_client_cmd_ms: 0,
            pending_dismiss_clients: Vec::new(),
            declined_patrons: Vec::new(),
            active_vip_seat: None,
            active_vip_booth_label: "",
            pre_booth_return: None,
            pre_stage_return: None, //nineonenine return
            booth_fade_stage: BoothFadeStage::Done,
            booth_fade_stage_ms: 0,
            screen_faded_by_us: false,
            screen_faded_since_ms: 0,
            pending_force_fade_in: false,
            lap_move_idx: 0,
            lap_strip: LapStripStage::ShiftOutfit,
            lap_started_ms: 0,
            lap_nudge_pos: Vec3::ZERO,
            lap_nudge_yaw: 0.0,
            lap_anim_req: None,
            lap_active_anim: None,
            pending_stop_lap_anim: None,
            pending_launch_visf: None,
            pending_reapply_shift_outfit_at_ms: 0,
            prompt_primary: None,
            prompt_secondary: None,
            prompt_cancel: None,
            prompts_dirty: false,
            desired_objective: None,
            last_objective_sent: String::new(),
            last_objective_ms: 0,
            pending_payouts: Vec::new(),
            pending_cash_verify: None,
            saved_trespass: SavedPlayerTrespass {
                active: false,
                law_cfg: 0,
                orig_mask_18: 0,
                orig_mask_1c: 0,
            },
            scenario_block_areas: Vec::new(),
            pending_remove_block_handles: Vec::new(),
            dismissed_peds: Vec::new(),
            pending_stage_sweep: false,
            pending_stage_sweep_initial: false,
            pending_enable_trespass: false,
            pending_disable_trespass: false,
            club_floor_z: 0.0,
            active_stage_floor_z: f32::NAN,
            active_crowd_floor_z: 0.0,
            logged_first_ptfx: false,
            last_stage_sweep_ms: 0,
            last_trespass_refresh_ms: 0,
        }
    }
}

static ENABLED: AtomicBool = AtomicBool::new(true);
static HAS_SCRIPT_WORK: AtomicBool = AtomicBool::new(false);
static OWNS_PROMPTS: AtomicBool = AtomicBool::new(false);
static PROMPT_CLEAR_PENDING: AtomicBool = AtomicBool::new(false);
static ON_SHIFT_FLAG: AtomicBool = AtomicBool::new(false);

fn set_owns_prompts(want: bool) {
    let prev = OWNS_PROMPTS.swap(want, Ordering::AcqRel);
    if prev && !want {
        PROMPT_CLEAR_PENDING.store(true, Ordering::Release);
        HAS_SCRIPT_WORK.store(true, Ordering::Release);
    } else if want {
        PROMPT_CLEAR_PENDING.store(false, Ordering::Release);
    }
}
static STATE: Mutex<StripClubState> = Mutex::new(StripClubState::new());
/// Leaf-lock storage for real live stage-pole positions recorded from active stage dancers right
/// before clearing them on clock-in (zero lock-order overlap with `STATE` or `escort::STATE`).
static CAPTURED_STAGE_POLES: Mutex<Vec<Vec3>> = Mutex::new(Vec::new());

// ============================================================================
// Native Stage Jump/Climb Unlock Detours (Scoped Strictly to Local Player On Shift)
// ============================================================================

pub static ORIG_IS_JUMP_OR_CLIMB_BLOCKED: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_IS_POS_IN_RESTRICTED_CLIMB_ZONE: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_PROCESS_PED_BLOCKING_PUSH_OUT: AtomicUsize = AtomicUsize::new(0);
static LOGGED_CLIMB_UNLOCK: AtomicBool = AtomicBool::new(false);
static LOGGED_LEDGE_UNLOCK: AtomicBool = AtomicBool::new(false);
static LOGGED_PUSHOUT_UNLOCK: AtomicBool = AtomicBool::new(false);

/// Detour for `IsJumpOrClimbBlocked(climb_detector)` (`0x009F_5140`).
/// Lifts the interior SafeZone/CalmZone climb block (`[CPlayerInfo + 0x10C0]`) and
/// `JumpClimbVolumeLockMask` ONLY for the local player while clocked into a club shift.
pub unsafe extern "win64" fn hook_is_jump_or_climb_blocked(climb_detector: usize) -> u8 {
    if bbc_mods::club_stage_unlock_active() && climb_detector != 0 {
        if let Some(ped) = unsafe { rd::<usize>(climb_detector + 0x450) } {
            if local_player_ped() == Some(ped) {
                if !LOGGED_CLIMB_UNLOCK.swap(true, Ordering::Relaxed) {
                    tracing::info!("intimacy[club]: IsJumpOrClimbBlocked lifted for local player on shift");
                }
                return 0;
            }
        }
    }
    let orig: unsafe extern "win64" fn(usize) -> u8 =
        unsafe { std::mem::transmute(ORIG_IS_JUMP_OR_CLIMB_BLOCKED.load(Ordering::Acquire)) };
    unsafe { orig(climb_detector) }
}

/// Detour for `IsPosInRestrictedClimbZone(entity_id, pos, flag)` (`0x0541_4F10`).
/// Called inside `CanClimbHandHold` (`0x040D_F589`, `0x040D_F707`) on stage ledge & stand-up
/// coordinates; returns `0` ONLY for the local player while clocked into a club shift.
pub unsafe extern "win64" fn hook_is_pos_in_restricted_climb_zone(
    entity_id: u32,
    pos: usize,
    flag: u8,
) -> u8 {
    if bbc_mods::club_stage_unlock_active() && is_local_player_entity_id(entity_id) {
        if !LOGGED_LEDGE_UNLOCK.swap(true, Ordering::Relaxed) {
            tracing::info!("intimacy[club]: IsPosInRestrictedClimbZone lifted for local player on shift");
        }
        return 0;
    }
    let orig: unsafe extern "win64" fn(u32, usize, u8) -> u8 =
        unsafe { std::mem::transmute(ORIG_IS_POS_IN_RESTRICTED_CLIMB_ZONE.load(Ordering::Acquire)) };
    unsafe { orig(entity_id, pos, flag) }
}

/// Detour for `ProcessPedBlockingVolumePushOut(ped, a2, a3, a4)` (`0x00BF_8E50`).
/// Prevents stage blocking polygons (`[CPlayerInfo + 0x1068]`, e.g. `nm_19_jack_of_hearts_stage_blocking`)
/// from sliding/pushing the local player off the stage or re-setting `[CPlayerInfo+0x1080]+0x101 |= 0x80`
/// and `[CPedIntelligence+0x16D] |= 4` while clocked into a club shift.
pub unsafe extern "win64" fn hook_process_ped_blocking_push_out(
    ped: usize,
    a2: u32,
    a3: u8,
    a4: u8,
) {
    if bbc_mods::club_stage_unlock_active() && ped != 0 && local_player_ped() == Some(ped) {
        if !LOGGED_PUSHOUT_UNLOCK.swap(true, Ordering::Relaxed) {
            tracing::info!("intimacy[club]: ProcessPedBlockingVolumePushOut lifted for local player on shift");
        }
        return;
    }
    let orig: unsafe extern "win64" fn(usize, u32, u8, u8) =
        unsafe { std::mem::transmute(ORIG_PROCESS_PED_BLOCKING_PUSH_OUT.load(Ordering::Acquire)) };
    unsafe { orig(ped, a2, a3, a4) }
}

/// Returns real stage-pole world positions captured from live stage dancers on clock-in
/// (empty when off shift). Used by `escort::scan_nearby_stripper_pole` only when a club's
/// stage poles are baked into the stage shell rather than separate `CObject`/`CBuilding` props.
pub fn captured_stage_poles() -> Vec<Vec3> {
    if !ON_SHIFT_FLAG.load(Ordering::Acquire) {
        return Vec::new();
    }
    CAPTURED_STAGE_POLES.lock().map(|g| g.clone()).unwrap_or_default()
}

/// Computes the true main club floor ped-center Z using the MEDIAN of nearby standing male
/// patrons so a single stairwell or backstage outlier never drags `club_floor_z` down and causes
/// main-floor NPCs to be misclassified as stage dancers or blocks lower-floor patrons from tipping.
pub(crate) fn compute_club_floor_z(player_z: f32, nearby_male_z: &[f32]) -> f32 {
    if nearby_male_z.len() < 3 {
        return player_z;
    }
    let mut sorted = nearby_male_z.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted[sorted.len() / 2]
}

/// Pure elevation check: returns `true` when `ped_z` sits on the elevated club stage deck
/// (above main floor `club_floor_z` by `+0.36..+1.75m`, strictly excluding main-floor patrons/steps
/// at `<= +0.25m` and 2nd-floor rooms at `+2.80m+`).
#[inline]
fn is_elevated_stage_z(ped_z: f32, club_floor_z: f32) -> bool {
    let dz = ped_z - club_floor_z;
    (0.36..=1.75).contains(&dz)
}

/// Returns `true` when a female indoor ped at `pos` (with optional `CControlledZone` staff hash
/// `cz_hash`) stands on a raised club stage — matching either a verified `ClubStageZone` (immune
/// to stepped floor heights and entryway clock-in) or the generic `club_floor_z` elevation band.
#[inline]
pub(crate) fn is_stage_dancer_pos(
    venue: &ClubVenue,
    pos: Vec3,
    club_floor_z: f32,
    cz_hash: u32,
) -> bool {
    if venue.stage_zones.iter().any(|z| z.contains_ped(pos)) {
        return true;
    }
    if is_elevated_stage_z(pos.z, club_floor_z) {
        return true;
    }
    cz_hash != 0 && (pos.z - club_floor_z) >= 0.32 && (pos.z - club_floor_z) <= 1.75
}

/// Resolves the exact surrounding lower-floor ped-center Z for a stage spot (`pole_pos` or stage
/// cluster) using `venue.stage_zones` first so stepped 1st-floor rooms (e.g. `3.38 m` East Main
/// Stage vs `3.56 m` West Stage at The Jack of Hearts) never use the wrong floor reference.
#[inline]
pub(crate) fn surrounding_floor_z_for_stage_spot(
    venue: &ClubVenue,
    spot: Vec3,
    fallback_club_floor_z: f32,
) -> f32 {
    venue
        .stage_zones
        .iter()
        .find(|z| z.contains_xy_padded(spot, 1.5))
        .map_or(fallback_club_floor_z, |z| z.surrounding_floor_ped_z)
}

/// Returns `true` when a watching male patron's ped-center `ped_z` is standing on the lower main
/// club floor (strictly OFF the active raised stage deck and not on the 2nd floor).
#[inline]
fn is_patron_on_lower_floor(ped_z: f32, active_stage_floor_z: f32, club_floor_z: f32) -> bool {
    let stage_ped_cutoff = if active_stage_floor_z.is_finite() && active_stage_floor_z > -100.0 {
        active_stage_floor_z + PED_STANDING_HALF_HEIGHT - 0.22
    } else {
        club_floor_z + 0.30
    };
    ped_z <= stage_ped_cutoff && (ped_z - club_floor_z).abs() <= 0.70
}

/// Builds a tight stage-only `CScenarioBlockingAreas` AABB from cleared stage dancer/pole spots
/// so ambient stage dancers stop respawning while main-floor male patrons (`z ≈ club_floor_z`)
/// remain strictly outside the blocking volume.
fn compute_stage_block_aabb(spots: &[Vec3], club_floor_z: f32) -> Option<(Vec3, Vec3)> {
    if spots.is_empty() {
        return None;
    }
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut min_z = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    let mut max_z = f32::MIN;
    for &p in spots {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        min_z = min_z.min(p.z);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
        max_z = max_z.max(p.z);
    }
    let lo_z = (min_z - 0.50).max(club_floor_z + 0.15);
    let hi_z = (max_z + 2.40).max(lo_z + 1.50);
    Some((
        Vec3::new(min_x - 2.40, min_y - 2.40, lo_z),
        Vec3::new(max_x + 2.40, max_y + 2.40, hi_z),
    ))
}

/// Returns `true` when `pt` is already covered by any active stage scenario-blocking AABB.
#[inline]
fn point_in_any_block_area(areas: &[(i32, Vec3, Vec3)], pt: Vec3) -> bool {
    areas.iter().any(|&(_, bmin, bmax)| {
        pt.x >= bmin.x && pt.x <= bmax.x && pt.y >= bmin.y && pt.y <= bmax.y && pt.z >= bmin.z && pt.z <= bmax.z
    })
}

/// Returns `true` when `surface_z` lies on the lower main club floor (strictly OFF the raised
/// stage deck, and not up on the 2nd-floor balcony/VIP rooms).
#[inline]
fn is_off_stage_floor_z(surface_z: f32, stage_floor_z: f32, main_floor_surface_z: f32) -> bool {
    let stage_drop_cutoff = (stage_floor_z - 0.22).min(main_floor_surface_z + 0.30);
    surface_z <= stage_drop_cutoff && (surface_z - main_floor_surface_z).abs() <= 0.45
}

/// Cleanly dismisses female stage strippers inside the active club (`StopCurrentPlayingSpeech` +
/// `SafeDestroyPed_Core`), records their unshifted stage spots (running average per pole), and
/// registers tight per-stage-cluster `CScenarioBlockingAreas` AABBs (up to 4) so main-stage
/// dancers never respawn mid-shift.
///
/// MUST ONLY be called from `pump_script_thread_locked` (`tid == 0` under `RVA_NATIVES_LOCK`) so
/// `SafeDestroyPed_Core` never races with the entity teardown queue, and deduplicates dismissed
/// ped pointers for 20 s so `SafeDestroyPed_Core` is NEVER called twice on the same ped!
unsafe fn clear_stage_strippers_and_block_locked(
    st: &mut StripClubState,
    player: usize,
    ppos: Vec3,
    now: u64,
    initial_clock_in: bool,
) {
    let club_int = get_interior_at_coords(ppos);
    let Some(venue) = st.venue_idx.and_then(|i| CLUB_VENUES.get(i)) else {
        return;
    };
    if club_int == 0 {
        return;
    }
    st.last_stage_sweep_ms = now;
    st.dismissed_peds.retain(|&(_, until)| now < until);
    let companion = crate::bootycall::active_companion_ped().unwrap_or(0);
    let mut targets: Vec<(usize, Vec3, u32, f32)> = Vec::new();
    for_each_live_ped(player, |ped, pos, _| {
        if ped == st.client_ped
            || ped == companion
            || is_ped_dead_or_dying(ped)
            || ped_current_vehicle(ped).is_some()
            || is_lucia_ped(ped)
            || is_ped_male_human(ped)
            || st.dismissed_peds.iter().any(|&(p, _)| p == ped)
        {
            return;
        }
        let dist = pos.dist_2d(ppos);
        // 44 m covers the full interior from the front door (-698, 1194) to the far main stage (-676, 1222).
        if dist > 44.0 || get_interior_at_coords(pos) != club_int {
            return;
        }
        let cz_hash = ped_cz_staff_roster_hash_native(ped).unwrap_or(0);
        if is_stage_dancer_pos(venue, pos, st.club_floor_z, cz_hash) {
            targets.push((ped, pos, cz_hash, dist));
        }
    });
    // Sort closest first and cap dismissals to at most 8 stage dancers per sweep so we can never
    // accidentally mass-clear normal club NPCs.
    targets.sort_by(|a, b| a.3.total_cmp(&b.3));
    targets.truncate(8);

    let mut unblocked_spots: Vec<Vec3> = Vec::new();
    if !targets.is_empty() {
        let mut poles_guard = CAPTURED_STAGE_POLES.lock().ok();
        for &(ped, pos, cz_hash, _) in &targets {
            if let Some(ref mut poles) = poles_guard {
                let near_verified = venue.stage_poles.iter().any(|p| p.dist_2d(pos) < 1.25);
                if !near_verified {
                    if let Some(existing) = poles.iter_mut().find(|p| p.dist_2d(pos) < 1.25) {
                        *existing = Vec3::new(
                            0.5 * (existing.x + pos.x),
                            0.5 * (existing.y + pos.y),
                            0.5 * (existing.z + pos.z),
                        );
                    } else if poles.len() < 12 {
                        poles.push(pos);
                    }
                }
            }
            if !point_in_any_block_area(&st.scenario_block_areas, pos) {
                unblocked_spots.push(pos);
            }
            if cz_hash != 0 {
                clear_cz_group_alert_native(cz_hash);
            }
            // Record dedup cooldown BEFORE calling SafeDestroyPed_Core so the same ped pointer
            // can never be passed to SafeDestroyPed_Core twice while awaiting queue drain.
            st.dismissed_peds.push((ped, now.saturating_add(20_000)));
            let ok = dismiss_ambient_ped_native(ped);
            tracing::info!(
                "intimacy[club]: cleared stage stripper ped={ped:#x} pos=({:.2},{:.2},{:.2}) dz={:+.2} cz={cz_hash:#x} ok={ok}",
                pos.x, pos.y, pos.z, pos.z - st.club_floor_z
            );
        }
    } else if initial_clock_in {
        let mut seen_f = 0usize;
        for_each_live_ped(player, |ped, pos, _| {
            if seen_f >= 8
                || is_ped_dead_or_dying(ped)
                || ped_current_vehicle(ped).is_some()
                || is_lucia_ped(ped)
                || is_ped_male_human(ped)
                || pos.dist_2d(ppos) > 34.0
                || get_interior_at_coords(pos) != club_int
            {
                return;
            }
            seen_f += 1;
            let cz = ped_cz_staff_roster_hash_native(ped).unwrap_or(0);
            tracing::info!(
                "intimacy[club]: diag female in club ped={ped:#x} pos=({:.2},{:.2},{:.2}) dz={:+.2} dist={:.1}m cz={cz:#x}",
                pos.x, pos.y, pos.z, pos.z - st.club_floor_z, pos.dist_2d(ppos)
            );
        });
        tracing::info!(
            "intimacy[club]: clock-in stage sweep found 0 elevated female stage dancers near floor_z={:.2} (logged {seen_f} indoor female peds; will re-sweep periodically)",
            st.club_floor_z
        );
    }

    // Register a tight stage-only scenario blocking AABB for each uncovered stage cluster (cap 4)
    // so main-stage dancers that stream in after clock-in stop respawning immediately while leaving
    // the lower patron floor between stages 100% open.
    while !unblocked_spots.is_empty() && st.scenario_block_areas.len() < 4 {
        let seed = unblocked_spots.remove(0);
        let mut cluster = vec![seed];
        let mut i = 0;
        while i < unblocked_spots.len() {
            if unblocked_spots[i].dist_2d(seed) <= 7.5 {
                cluster.push(unblocked_spots.remove(i));
            } else {
                i += 1;
            }
        }
        let local_floor_z = surrounding_floor_z_for_stage_spot(venue, seed, st.club_floor_z);
        if let Some((bmin, bmax)) = compute_stage_block_aabb(&cluster, local_floor_z) {
            let handle = add_scenario_blocking_area_native(bmin, bmax);
            if handle >= 0 {
                st.scenario_block_areas.push((handle, bmin, bmax));
                tracing::info!(
                    "intimacy[club]: registered stage-only scenario blocking AABB #{} handle={handle} min=({:.2},{:.2},{:.2}) max=({:.2},{:.2},{:.2}) ({} dancers)",
                    st.scenario_block_areas.len(),
                    bmin.x, bmin.y, bmin.z, bmax.x, bmax.y, bmax.z, cluster.len()
                );
            }
        }
    }
}

// ============================================================================
// Public Controls & Queries
// ============================================================================

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    if !on {
        request_abort("switch off");
    }
}

pub fn has_script_work() -> bool {
    HAS_SCRIPT_WORK.load(Ordering::Acquire) || PATRON_WORK.load(Ordering::Acquire)
}

/// True when `strip_club` currently owns native `CUiPrompt` slots `[6..9]` (inside a supported
/// club while `escort.rs` is not running a pole dance, street twerk, or street escort).
pub fn owns_escort_prompts() -> bool {
    OWNS_PROMPTS.load(Ordering::Acquire)
}

/// True while Lucia is clocked in for an active strip club shift.
pub fn is_on_shift() -> bool {
    ON_SHIFT_FLAG.load(Ordering::Acquire)
}

/// Re-applies Lucia's chosen shift outfit (used when returning from Full Nude on a club pole
/// or mid-dance tease): restores stripped underwear/heels first, then re-strips outerwear cleanly.
pub fn reapply_shift_outfit(player: usize) {
    let now = crate::now_ms();
    let Ok(mut st) = STATE.lock() else { return };
    match st.shift_outfit {
        ShiftOutfit::StageLingerie => {
            undress::request_restore_ped(player);
            st.pending_reapply_shift_outfit_at_ms = now.saturating_add(500);
        }
        ShiftOutfit::KeepCurrent => {
            undress::request_restore_ped(player);
        }
    }
}

// ============================================================================
// Pure Geometry, Venue, PTFX Aim & Economy Helpers (Unit-Tested)
// ============================================================================

/// Resolves which supported strip club `ppos` is currently inside using live `CInteriorProxy`
/// `arch_key` strictly (no 48m coordinate fallback that can bleed into nearby interiors).
pub(crate) fn match_venue_by_arch_or_pos(
    interior_handle: i32,
    arch_key: Option<u64>,
    _ppos: Vec3,
) -> Option<usize> {
    if interior_handle == 0 {
        return None;
    }
    let ak = arch_key?;
    CLUB_VENUES.iter().position(|v| v.arch_key == ak)
}

fn detect_current_club_venue(ppos: Vec3) -> Option<usize> {
    let handle = get_interior_at_coords(ppos);
    if handle == 0 {
        return None;
    }
    let arch_key = interior_proxy_info(handle).map(|(k, _, _)| k);
    match_venue_by_arch_or_pos(handle, arch_key, ppos)
}

/// Computes stage tip amount (`$15..$75`) from current hype (`0..100`), live watching crowd count
/// (`1..4`), and Lucia's strip stage (`0` = shift/clothed, `1` = topless, `2` = full nude).
pub(crate) fn compute_stage_tip_usd(hype: u32, crowd_watching: usize, strip_stage: u8) -> u32 {
    let crowd = (crowd_watching as u32).clamp(1, MAX_STAGE_CROWD as u32);
    let base = 15 + (hype.min(100) * 35) / 100;
    let crowd_bonus = crowd.saturating_sub(1) * 6;
    let strip_bonus = match strip_stage {
        0 => 0,
        1 => 10,
        _ => 18,
    };
    (base + crowd_bonus + strip_bonus).clamp(15, 75)
}

/// Computes Euler rotation in degrees `(pitch_deg, 0.0, yaw_deg)` aiming a non-looped PTFX cash
/// throw from `from_pos` (patron's right hand) toward `to_pos` (Lucia on the stage pole).
pub(crate) fn compute_cash_throw_rot_deg(from_pos: Vec3, to_pos: Vec3) -> Vec3 {
    let dx = to_pos.x - from_pos.x;
    let dy = to_pos.y - from_pos.y;
    let yaw_deg = (-dx).atan2(dy).to_degrees();
    Vec3::new(12.0, 0.0, yaw_deg)
}

#[inline]
fn wrap_pi(mut a: f32) -> f32 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

/// Computes the shared world `(anchor_pos, lap_yaw)` for native `1m_1f` paired lap-dance clips
/// (`dancer_private_dance` & `vip@hangout@handsy`) on a real `FurnitureTarget` chair/sofa.
///
/// `furniture.rs` orients `Chair`/`Couch` `anchor_yaw` with `local -Y = outward` (for VISF `.panim`),
/// while native `dancer_private_dance` sits `ped_01` at `root.y = -0.157` facing `+Y` with `ped_00`
/// dancing in front of his knees (`+Y`). Adding `PI` flips `local +Y = outward` so the customer sits
/// cleanly against the backrest facing out into the VIP booth.
pub(crate) fn compute_native_lap_dance_anchor(seat: &FurnitureTarget) -> (Vec3, f32) {
    let lap_yaw = wrap_pi(seat.anchor_yaw + PI);
    let anchor = Vec3::new(
        seat.anchor_pos.x,
        seat.anchor_pos.y,
        seat.floor_z + PED_STANDING_HALF_HEIGHT,
    );
    (anchor, lap_yaw)
}

/// Computes Lucia's (`ped_00`) exact world `(pos, yaw)` relative to the seated male customer
/// (`ped_01`) at `(male_pos, male_yaw)` for `mv` using the verified `anim.rpf` synchronized-scene
/// mover transform (`fwd = (-sin(yaw), cos(yaw))`, `right = (cos(yaw), sin(yaw))`).
pub(crate) fn compute_lap_female_transform(
    male_pos: Vec3,
    male_yaw: f32,
    mv: &PairedLapMove,
) -> (Vec3, f32) {
    let (sy, cy) = male_yaw.sin_cos();
    let right = Vec3::new(cy, sy, 0.0);
    let fwd = Vec3::new(-sy, cy, 0.0);
    let pos = Vec3::new(
        male_pos.x + right.x * mv.female_right + fwd.x * mv.female_fwd,
        male_pos.y + right.y * mv.female_right + fwd.y * mv.female_fwd,
        male_pos.z + mv.female_dz,
    );
    let yaw = wrap_pi(male_yaw + mv.female_dyaw_deg.to_radians());
    (pos, yaw)
}

/// Computes `((male_pos, male_yaw), (female_pos, female_yaw))` for the active VIP booth seat,
/// move index, and any live user position/rotation nudge offset.
fn compute_lap_pair_transforms(
    seat: &FurnitureTarget,
    move_idx: usize,
    nudge_pos: Vec3,
    nudge_yaw: f32,
) -> ((Vec3, f32), (Vec3, f32)) {
    let (base_anchor, base_yaw) = compute_native_lap_dance_anchor(seat);
    let male_pos = base_anchor.add(nudge_pos);
    let male_yaw = wrap_pi(base_yaw + nudge_yaw);
    let mv = &LAP_DANCE_MOVES[move_idx % LAP_DANCE_MOVES.len()];
    let (female_pos, female_yaw) = compute_lap_female_transform(male_pos, male_yaw, mv);
    ((male_pos, male_yaw), (female_pos, female_yaw))
}

/// Live gamepad/KB positioning nudge for an active Private VIP Lap Dance (`RB + Sticks/D-Pad`,
/// `RB + L3` to reset). Returns `true` while a lap dance is active and accepted the nudge.
pub fn nudge_active_lap_dance(dxyz_world: Vec3, dyaw: f32, reset: bool) -> bool {
    let Ok(mut st) = STATE.lock() else {
        return false;
    };
    if st.phase != ClubPhase::LapDancing {
        return false;
    }
    let Some(seat) = st.active_vip_seat else {
        return false;
    };
    let Some(player) = local_player_ped() else {
        return false;
    };
    let cped = st.client_ped;
    if cped == 0 || !is_ped_live(cped) {
        return false;
    }
    if reset {
        st.lap_nudge_pos = Vec3::ZERO;
        st.lap_nudge_yaw = 0.0;
    } else {
        st.lap_nudge_pos = Vec3::new(
            (st.lap_nudge_pos.x + dxyz_world.x).clamp(-1.5, 1.5),
            (st.lap_nudge_pos.y + dxyz_world.y).clamp(-1.5, 1.5),
            (st.lap_nudge_pos.z + dxyz_world.z).clamp(-0.85, 0.85),
        );
        st.lap_nudge_yaw = wrap_pi(st.lap_nudge_yaw + dyaw);
    }
    let ((m_pos, m_yaw), (f_pos, f_yaw)) =
        compute_lap_pair_transforms(&seat, st.lap_move_idx, st.lap_nudge_pos, st.lap_nudge_yaw);
    undress::request_pole_move(cped, m_pos, m_yaw);
    undress::request_pole_move(player, f_pos, f_yaw);
    true
}

/// True while Lucia is actively performing a native Private VIP Lap Dance (used for gamepad move).
pub fn is_lap_dancing() -> bool {
    STATE.lock().is_ok_and(|st| st.phase == ClubPhase::LapDancing)
}

/// Picks the best secluded private VIP booth seat from `seats` using:
/// 1. `furniture::vip_seat_priority_tier` (2nd-floor VIP booth plush chairs first),
/// 2. Fewest nearby ambient NPCs (`nearby_ped_counts[i]`), preferring an empty private booth,
/// 3. Preference for `prop_am_chair_club_01a` (Jack of Hearts private VIP booth chairs in Rooms 20/09),
/// 4. Shorter horizontal distance as a deterministic tie-breaker.
pub(crate) fn pick_best_private_vip_booth_seat(
    seats: &[FurnitureTarget],
    club_floor_z: f32,
    nearby_ped_counts: &[usize],
) -> Option<FurnitureTarget> {
    seats
        .iter()
        .enumerate()
        .min_by(|&(ia, a), &(ib, b)| {
            let ta = furniture::vip_seat_priority_tier(a.key64, a.kind, a.floor_z, club_floor_z);
            let tb = furniture::vip_seat_priority_tier(b.key64, b.kind, b.floor_z, club_floor_z);
            let ca = nearby_ped_counts.get(ia).copied().unwrap_or(0);
            let cb = nearby_ped_counts.get(ib).copied().unwrap_or(0);
            let ka = u8::from(a.key64 != furniture::KEY_CLUB_CHAIR_01A);
            let kb = u8::from(b.key64 != furniture::KEY_CLUB_CHAIR_01A);
            ta.cmp(&tb)
                .then_with(|| ca.cmp(&cb))
                .then_with(|| ka.cmp(&kb))
                .then_with(|| a.dist_to_player.total_cmp(&b.dist_to_player))
        })
        .map(|(_, &s)| s)
}

/// Returns `true` when the screen has faded to black long enough to safely teleport behind the curtain.
pub(crate) fn should_complete_fade_out_wait(is_faded_out: bool, elapsed_ms: u64) -> bool {
    (is_faded_out && elapsed_ms >= BOOTH_FADE_MIN_WAIT_MS) || elapsed_ms >= BOOTH_FADE_OUT_TIMEOUT_MS
}

/// Returns `true` when the post-teleport black hold is ready to fade back in cleanly.
pub(crate) fn should_begin_fade_in(ready_signal: bool, elapsed_ms: u64, min_ms: u64, max_ms: u64) -> bool {
    (ready_signal && elapsed_ms >= min_ms) || elapsed_ms >= max_ms
}

/// Returns the horizontal center of the U-shaped VIP booth (`1.40 m` outward in front of the
/// banquette seat, along `FurnitureKind::Couch` outward direction `(sin(yaw), -cos(yaw))`) for
/// ambient NPC counting and booth privacy clearing.
pub(crate) fn booth_clear_center_from_seat(seat: &FurnitureTarget) -> Vec3 {
    let outward = Vec3::new(seat.anchor_yaw.sin(), -seat.anchor_yaw.cos(), 0.0);
    Vec3::new(
        seat.anchor_pos.x + outward.x * 1.40,
        seat.anchor_pos.y + outward.y * 1.40,
        seat.floor_z + PED_STANDING_HALF_HEIGHT,
    )
}

/// Picks the quietest verified venue VIP booth from `candidates` (fewest ambient NPCs inside the
/// booth, deterministic shorter-distance tie-breaker).
pub(crate) fn pick_best_venue_vip_booth(
    candidates: &[(&'static str, FurnitureTarget)],
    nearby_ped_counts: &[usize],
) -> Option<(&'static str, FurnitureTarget)> {
    candidates
        .iter()
        .enumerate()
        .min_by(|&(ia, (_, a)), &(ib, (_, b))| {
            let ca = nearby_ped_counts.get(ia).copied().unwrap_or(0);
            let cb = nearby_ped_counts.get(ib).copied().unwrap_or(0);
            ca.cmp(&cb)
                .then_with(|| a.dist_to_player.total_cmp(&b.dist_to_player))
        })
        .map(|(_, &pair)| pair)
}

/// Radius around `booth_clear_center_from_seat` covering all three sides of a U-shaped 2nd-floor
/// VIP booth (`~6.5 m` center-to-center between Booth #1 and Booth #2, so `3.50 m` clears the
/// entire chosen booth without touching the adjacent booth).
const VIP_BOOTH_PRIVACY_RADIUS_M: f32 = 3.50;

/// Counts live ambient peds inside a candidate VIP booth (excluding Lucia and her customer).
fn count_ambient_peds_near_seat(player: usize, client: usize, seat: &FurnitureTarget) -> usize {
    let center = booth_clear_center_from_seat(seat);
    let mut count = 0usize;
    for_each_live_ped(player, |ped, pos, _| {
        if ped == client || is_ped_dead_or_dying(ped) {
            return;
        }
        if (pos.z - center.z).abs() <= 1.40 && pos.dist_2d(center) <= VIP_BOOTH_PRIVACY_RADIUS_M {
            count += 1;
        }
    });
    count
}

/// Clears any ambient NPCs sitting or standing inside the selected 2nd-floor private VIP booth
/// while the screen is black (`RVA_NATIVES_LOCK` script thread only, capped & deduped).
unsafe fn clear_booth_seat_ambient_peds_locked(
    st: &mut StripClubState,
    player: usize,
    client: usize,
    seat: &FurnitureTarget,
    now_ms: u64,
) {
    let center = booth_clear_center_from_seat(seat);
    st.dismissed_peds.retain(|&(_, ts)| now_ms.saturating_sub(ts) < 20_000);
    let mut to_clear: Vec<usize> = Vec::new();
    for_each_live_ped(player, |ped, pos, _| {
        if ped == client || is_ped_dead_or_dying(ped) || ped_current_vehicle(ped).is_some() {
            return;
        }
        if st.dismissed_peds.iter().any(|&(p, _)| p == ped) {
            return;
        }
        if (pos.z - center.z).abs() <= 1.40 && pos.dist_2d(center) <= VIP_BOOTH_PRIVACY_RADIUS_M {
            to_clear.push(ped);
        }
    });
    let booth_label = if st.active_vip_booth_label.is_empty() {
        "VIP Booth"
    } else {
        st.active_vip_booth_label
    };
    for ped in to_clear.into_iter().take(8) {
        if is_ped_live(ped) && !is_ped_dead_or_dying(ped) {
            st.dismissed_peds.push((ped, now_ms));
            let _ = dismiss_ambient_ped_native(ped);
            tracing::info!(
                "intimacy[club]: cleared ambient ped={ped:#x} occupying selected {booth_label} (floor_z={:.2})",
                seat.floor_z
            );
        }
    }
}

/// Probes outward from `pole_pos` across 16 radial directions via `WorldProbe` to find the real
/// stage drop-off edge onto the lower main club floor (`main_floor_surface_z`), placing all crowd
/// watch slots STRICTLY OFF THE STAGE so male patrons stand around the stage edge and throw cash
/// up onto the stage instead of climbing onto it.
fn compute_crowd_watch_slots(pole_pos: Vec3, stage_floor_z: f32, club_floor_z: f32) -> [Vec3; MAX_STAGE_CROWD] {
    let main_surface_z = if club_floor_z.is_finite() && club_floor_z > -100.0 && club_floor_z < stage_floor_z + 0.80 {
        club_floor_z - PED_STANDING_HALF_HEIGHT
    } else {
        stage_floor_z - 0.45
    };
    const RADII: &[f32] = &[1.6, 2.1, 2.6, 3.1, 3.6, 4.1, 4.6, 5.2, 5.8];
    let mut candidates: Vec<(f32, Vec3)> = Vec::new();

    for i in 0..16usize {
        let ang = (i as f32) * (std::f32::consts::TAU / 16.0);
        let dx = ang.cos();
        let dy = ang.sin();
        for &r in RADII {
            let ex = pole_pos.x + dx * r;
            let ey = pole_pos.y + dy * r;
            let Some(edge_hit) = probe_world_ray(
                Vec3::new(ex, ey, stage_floor_z + 0.80),
                Vec3::new(ex, ey, main_surface_z - 0.85),
                WORLD_PROBE_FLAGS_MAP,
            ) else {
                continue;
            };
            if !is_off_stage_floor_z(edge_hit.z, stage_floor_z, main_surface_z) {
                continue;
            }
            // Step 0.55m further off the stage lip so the patron stands cleanly beside the stage
            // edge on the lower floor without clipping the stage or climbing up onto it.
            let r_stand = r + 0.55;
            let sx = pole_pos.x + dx * r_stand;
            let sy = pole_pos.y + dy * r_stand;
            let Some(stand_hit) = probe_world_ray(
                Vec3::new(sx, sy, stage_floor_z + 0.60),
                Vec3::new(sx, sy, main_surface_z - 0.85),
                WORLD_PROBE_FLAGS_MAP,
            ) else {
                break;
            };
            if !is_off_stage_floor_z(stand_hit.z, stage_floor_z, main_surface_z) {
                break;
            }
            // Reject spots blocked by a wall or solid column between the stage lip and stand spot.
            let clear = probe_world_ray(
                Vec3::new(ex, ey, stand_hit.z + 1.05),
                Vec3::new(sx, sy, stand_hit.z + 1.05),
                WORLD_PROBE_FLAGS_MAP_AND_PROPS,
            )
            .is_none();
            if clear {
                candidates.push((
                    r_stand,
                    Vec3::new(sx, sy, stand_hit.z + PED_STANDING_HALF_HEIGHT),
                ));
            }
            break;
        }
    }

    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut chosen: Vec<Vec3> = Vec::with_capacity(MAX_STAGE_CROWD);
    for &(_, pt) in &candidates {
        if chosen.len() >= MAX_STAGE_CROWD {
            break;
        }
        if chosen.iter().all(|c| c.dist_2d(pt) >= 1.10) {
            chosen.push(pt);
        }
    }
    if chosen.len() < MAX_STAGE_CROWD {
        // Fill remaining slots with lower-floor fallback ring outside typical stage radius (4.2m).
        const FALLBACK_ANGLES: [f32; MAX_STAGE_CROWD] = [0.25, 1.35, -0.85, 2.45];
        for &ang in &FALLBACK_ANGLES {
            if chosen.len() >= MAX_STAGE_CROWD {
                break;
            }
            let cx = pole_pos.x + ang.cos() * 4.20;
            let cy = pole_pos.y + ang.sin() * 4.20;
            let pt = probe_floor_stand_pos(cx, cy, main_surface_z + 0.45)
                .filter(|p| p.z <= stage_floor_z + PED_STANDING_HALF_HEIGHT - 0.15)
                .unwrap_or(Vec3::new(cx, cy, main_surface_z + PED_STANDING_HALF_HEIGHT));
            if chosen.iter().all(|c| c.dist_2d(pt) >= 0.85) {
                chosen.push(pt);
            }
        }
    }
    let mut out = [Vec3::new(pole_pos.x, pole_pos.y, main_surface_z + PED_STANDING_HALF_HEIGHT); MAX_STAGE_CROWD];
    for (i, pt) in chosen.into_iter().take(MAX_STAGE_CROWD).enumerate() {
        out[i] = pt;
    }
    out
}

/// Returns a patron's right-hand world position (`SKEL_R_Hand`) for throwing 3D dollar bills,
/// falling back to a chest-forward offset if the bone read is momentarily unavailable.
fn patron_hand_throw_origin(ped: usize, target_pos: Vec3) -> Option<Vec3> {
    if let Some(hand) = entity_bone_world_pos(ped, joaat32("SKEL_R_Hand")) {
        return Some(hand);
    }
    let pos = entity_world_pos(ped)?;
    let dx = target_pos.x - pos.x;
    let dy = target_pos.y - pos.y;
    let len = (dx * dx + dy * dy).sqrt().max(0.01);
    Some(Vec3::new(pos.x + (dx / len) * 0.35, pos.y + (dy / len) * 0.35, pos.z + 0.35))
}

fn queue_ptfx_burst(st: &mut StripClubState, effect_hash: u32, pos: Vec3, rot_deg: Vec3, scale: f32) {
    if st.pending_ptfx.len() >= 12 {
        st.pending_ptfx.remove(0);
    }
    st.pending_ptfx.push(CashPtfxBurst { effect_hash, pos, rot_deg, scale });
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

fn queue_stage_make_it_rain_burst(st: &mut StripClubState, pole_pos: Vec3, floor_z: f32) {
    let stage_top = Vec3::new(pole_pos.x, pole_pos.y, floor_z + 1.55);
    let rain_fx = FX_CASH_RAIN_VARIANTS[st.rain_variant_counter % FX_CASH_RAIN_VARIANTS.len()];
    st.rain_variant_counter = st.rain_variant_counter.wrapping_add(1);

    // Fire full Make-It-Rain bill shower from up to 2 watching patrons' right hands toward Lucia,
    // plus fluttering falling bills directly above the stage!
    let mut throwers = [0usize; 2];
    let mut n_throwers = 0usize;
    for patron in st.crowd.iter().filter(|c| c.arrived).take(2) {
        throwers[n_throwers] = patron.ped;
        n_throwers += 1;
    }
    let mut fired_from_patron = false;
    for &ped in &throwers[..n_throwers] {
        if let Some(hand) = patron_hand_throw_origin(ped, stage_top) {
            let rot = compute_cash_throw_rot_deg(hand, stage_top);
            queue_ptfx_burst(st, rain_fx, hand, rot, 1.15);
            fired_from_patron = true;
        }
    }
    if fired_from_patron {
        queue_ptfx_burst(
            st,
            FX_CASH_FALLING,
            Vec3::new(pole_pos.x, pole_pos.y, floor_z + 2.10),
            Vec3::ZERO,
            1.10,
        );
    }
}

fn set_desired_prompts(
    st: &mut StripClubState,
    p: Option<&'static str>,
    s: Option<&'static str>,
    c: Option<&'static str>,
) {
    if st.prompt_primary != p || st.prompt_secondary != s || st.prompt_cancel != c {
        st.prompt_primary = p;
        st.prompt_secondary = s;
        st.prompt_cancel = c;
        st.prompts_dirty = true;
        HAS_SCRIPT_WORK.store(true, Ordering::Release);
    }
}

fn set_desired_objective(st: &mut StripClubState, text: Option<&str>) {
    let next = text.map(|s| s.to_owned());
    if st.desired_objective != next {
        st.desired_objective = next;
        HAS_SCRIPT_WORK.store(true, Ordering::Release);
    }
}

fn queue_payout(st: &mut StripClubState, amount_usd: u32, toast_title: &'static str, is_tip: bool) {
    if amount_usd == 0 {
        return;
    }
    st.pending_payouts.push(PendingCashPayout { amount_usd, toast_title, is_tip });
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

fn queue_lap_move_anim(st: &mut StripClubState, now_ms: u64) {
    let mv = LAP_DANCE_MOVES[st.lap_move_idx % LAP_DANCE_MOVES.len()];
    st.lap_anim_req = Some(PairedAnimReq {
        dict_hash: joaat32(mv.dict),
        clip_f_hash: joaat32(mv.clip_female),
        clip_m_hash: joaat32(mv.clip_male),
        label: mv.label,
        dict_name: mv.dict,
        requested_ms: now_ms,
        dict_requested: false,
        dispatched: false,
        attempts_remaining: LAP_DANCE_MOVES.len(),
    });
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

/// Scans real live male patrons inside the same club floor within `max_range` meters of `ppos`.
fn scan_nearest_club_patron(
    player: usize,
    ppos: Vec3,
    declined: &[(usize, u64)],
    now_ms: u64,
    max_range: f32,
) -> Option<(usize, Vec3, f32)> {
    let mut best: Option<(usize, Vec3, f32)> = None;
    for_each_live_ped(player, |ped, pos, _| {
        if is_ped_dead_or_dying(ped) {
            return;
        }
        if ped_current_vehicle(ped).is_some() {
            return;
        }
        if (pos.z - ppos.z).abs() > 1.8 {
            return;
        }
        let d = ppos.dist_2d(pos);
        if d > max_range || d < 0.35 {
            return;
        }
        if declined.iter().any(|&(p, until)| p == ped && now_ms < until) {
            return;
        }
        if !is_ped_male_human(ped) {
            return;
        }
        if best.is_none_or(|(_, _, bd)| d < bd) {
            best = Some((ped, pos, d));
        }
    });
    best
}

fn release_crowd_inner(st: &mut StripClubState) {
    for c in st.crowd.drain(..) {
        if c.ped != 0 && is_ped_live(c.ped) {
            let clip = CROWD_RAIN_CLIPS[c.clip_idx % CROWD_RAIN_CLIPS.len()];
            st.pending_stop_crowd.push((c.ped, joaat32(clip.dict), joaat32(clip.clip)));
        }
    }
    st.pending_ptfx.clear();
    st.last_crowd_log_count = usize::MAX;
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

fn release_client_inner(st: &mut StripClubState, add_cooldown: bool, now_ms: u64) {
    let ped = st.client_ped;
    st.client_ped = 0;
    st.client_configured = false;
    st.client_agreed_vip_upfront = false;
    st.active_vip_seat = None;
    st.active_vip_booth_label = "";
    st.pending_launch_visf = None;
    undress::clear_protected_escort_entities();
    if ped != 0 {
        if add_cooldown {
            st.declined_patrons.retain(|&(_, until)| now_ms < until);
            st.declined_patrons.push((ped, now_ms.saturating_add(45_000)));
        }
        st.pending_dismiss_clients.push(ped);
        HAS_SCRIPT_WORK.store(true, Ordering::Release);
    }
}

fn stop_lap_dance_locks_inner(st: &mut StripClubState, player: usize, teleport_to_exit: bool) {
    let client = st.client_ped;
    if let Some((dh, cf, cm)) = st.lap_active_anim.take() {
        st.pending_stop_lap_anim = Some((player, client, dh, cf, cm));
    }
    st.lap_anim_req = None;
    if teleport_to_exit {
        if let Some(seat) = st.active_vip_seat {
            let ((e0, y0), (e1, y1)) = seat.exit_spots.unwrap_or_else(|| {
                let fallback =
                    Vec3::new(seat.anchor_pos.x, seat.anchor_pos.y, seat.floor_z + PED_STANDING_HALF_HEIGHT);
                ((fallback, seat.anchor_yaw), (fallback, seat.anchor_yaw))
            });
            undress::request_pole_unlock(player, e1, y1);
            if client != 0 && is_ped_live(client) {
                undress::request_pole_unlock(client, e0, y0);
            }
        } else {
            let ppos = entity_world_pos(player).unwrap_or(Vec3::ZERO);
            undress::request_pole_unlock(player, ppos, entity_yaw(player));
            if client != 0 && is_ped_live(client) {
                let cpos = entity_world_pos(client).unwrap_or(ppos);
                undress::request_pole_unlock(client, cpos, entity_yaw(client));
            }
        }
    } else {
        // Seamless VISF handoff: clear position locks cleanly without teleporting away so
        // `start_escort_scene` locks both peds directly onto the VIP booth chair/sofa.
        undress::clear_locked_pos_ped(player);
        if client != 0 {
            undress::clear_locked_pos_ped(client);
        }
    }
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

fn clock_out_inner(st: &mut StripClubState, player: Option<usize>, reason: &str, show_summary: bool, now_ms: u64) {
    let was_on_shift = !matches!(st.phase, ClubPhase::OffShift | ClubPhase::ClockInModal);
    if st.phase == ClubPhase::LapDancing || st.phase == ClubPhase::UpsellModal {
        if let Some(p) = player {
            stop_lap_dance_locks_inner(st, p, true);
        }
    }
    release_crowd_inner(st);
    release_client_inner(st, false, now_ms);
    if was_on_shift {
        let total = st.shift_tips_usd + st.shift_dances_usd;
        if show_summary {
            undress::request_toast(
                "SHIFT COMPLETE",
                &format!(
                    "Clocked out! Earned ${total} (${} tips, {} dances, {} VIP)",
                    st.shift_tips_usd, st.shift_dances_count, st.shift_vip_count
                ),
                4.5,
            );
        }
        tracing::info!(
            "intimacy[club]: clocked out ({reason}) — tips=${} dances=${} ({}) vip={} total=${total}",
            st.shift_tips_usd,
            st.shift_dances_usd,
            st.shift_dances_count,
            st.shift_vip_count
        );
        // Restore original street outfit cleanly on clock-out.
        undress::request_restore_all();
    }
    st.phase = ClubPhase::OffShift;
    st.shift_outfit = ShiftOutfit::KeepCurrent;
    st.outside_since_ms = 0;
    st.was_pole_dancing = false;
    st.stage_hype = 20;
    st.shift_tips_usd = 0;
    st.shift_dances_usd = 0;
    st.shift_dances_count = 0;
    st.shift_vip_count = 0;
    st.lap_strip = LapStripStage::ShiftOutfit;
    st.pre_booth_return = None;
    st.booth_fade_stage = BoothFadeStage::Done;
    st.booth_fade_stage_ms = 0;
    if st.screen_faded_by_us {
        st.pending_force_fade_in = true;
    }
    st.pending_reapply_shift_outfit_at_ms = 0;
    bbc_mods::set_club_stage_unlock(false);
    for (h, _, _) in st.scenario_block_areas.drain(..) {
        if h >= 0 {
            st.pending_remove_block_handles.push(h);
        }
    }
    st.pending_stage_sweep = false;
    st.pending_stage_sweep_initial = false;
    st.pending_enable_trespass = false;
    st.pending_disable_trespass = true;
    st.dismissed_peds.clear();
    st.club_floor_z = 0.0;
    st.active_stage_floor_z = f32::NAN;
    st.active_crowd_floor_z = 0.0;
    st.logged_first_ptfx = false;
    st.last_stage_sweep_ms = 0;
    st.last_trespass_refresh_ms = 0;
    if let Ok(mut poles) = CAPTURED_STAGE_POLES.lock() {
        poles.clear();
    }
    set_desired_objective(st, None);
    set_desired_prompts(st, None, None, None);
    ON_SHIFT_FLAG.store(false, Ordering::Release);
    set_owns_prompts(false);
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

/// Aborts any active strip club shift cleanly (switch toggled off or protagonist switched).
pub fn request_abort(reason: &str) {
    let now = crate::now_ms();
    let player = local_player_ped();
    patron_clear_prompt(reason);
    let Ok(mut st) = STATE.lock() else { return };
    let had_prompts =
        st.prompt_primary.is_some() || st.prompt_secondary.is_some() || st.prompt_cancel.is_some();
    let patron_prompt_live =
        PATRON_PROMPT_SHOWN.load(Ordering::Acquire) || PATRON_PROMPT_OWNED.load(Ordering::Acquire);
    if st.phase == ClubPhase::OffShift
        && st.venue_idx.is_none()
        && !OWNS_PROMPTS.load(Ordering::Acquire)
        && !had_prompts
        && (patron_prompt_live || !crate::prompt::has_visible_escort_prompts())
    {
        return;
    }
    clock_out_inner(&mut st, player, reason, false, now);
    st.venue_idx = None;
    PROMPT_CLEAR_PENDING.store(true, Ordering::Release);
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

/// Called by `lib.rs::stop_scene` when a VISF scene ends. If Lucia was running a VIP Booth Happy
/// Ending session, credits the full VIP payout (`$400`), keeps her in the private VIP booth with
/// `[Y/E] Leave Private Booth` (or returns to floor if no booth return spot was saved), and
/// re-applies her shift outfit after unlock settles!
pub fn on_scene_stopped(user_exit: bool) {
    let now = crate::now_ms();
    patron_on_scene_stopped(user_exit);
    let Ok(mut st) = STATE.lock() else { return };
    if st.phase != ClubPhase::InVisfVipScene {
        return;
    }
    let elapsed_ms = now.saturating_sub(st.client_entered_phase_ms);
    let venue = st.venue_idx.and_then(|i| CLUB_VENUES.get(i)).unwrap_or(&CLUB_VENUES[0]);
    if !user_exit && elapsed_ms < 1_500 {
        tracing::warn!(
            "intimacy[club]: VIP VISF scene aborted early after {elapsed_ms}ms -> returning without payout"
        );
    } else {
        let rate = venue.vip_happy_ending_usd;
        st.shift_dances_usd = st.shift_dances_usd.saturating_add(rate);
        st.shift_vip_count = st.shift_vip_count.saturating_add(1);
        queue_payout(&mut st, rate, "VIP PAYOUT", false);
        tracing::info!(
            "intimacy[club]: VIP Happy Ending finished (user_exit={user_exit}, elapsed={elapsed_ms}ms) -> crediting +${rate} real Wallet cash"
        );
    }
    if st.screen_faded_by_us {
        st.pending_force_fade_in = true;
    }
    st.lap_strip = LapStripStage::ShiftOutfit;
    if st.shift_outfit == ShiftOutfit::StageLingerie {
        // Re-apply Stage Lingerie after `stop_scene`'s ~220ms outfit restore & unlock settles!
        st.pending_reapply_shift_outfit_at_ms = now.saturating_add(750);
    }
    if st.pre_booth_return.is_some() {
        st.phase = ClubPhase::InVipBoothIdle;
        st.client_agreed_vip_upfront = false;
        set_desired_objective(
            &mut st,
            Some("You're in the ~COLOR_MISSION_SIDE~private VIP booth~s~. Press [Y/E] to ~COLOR_MISSION_SIDE~leave the booth~s~ and return to the club floor."),
        );
    } else {
        release_client_inner(&mut st, true, now);
        st.phase = ClubPhase::OnShiftFloor;
        set_desired_objective(
            &mut st,
            Some("Work the ~COLOR_MISSION_SIDE~stage pole~s~ for tips or invite a patron to a ~COLOR_MISSION_SIDE~private dance~s~."),
        );
    }
    HAS_SCRIPT_WORK.store(true, Ordering::Release);
}

// ============================================================================
// Frame Tick (Called From `lib.rs::tick_frame` Before `escort::tick_frame`)
// ============================================================================

pub fn tick_frame(game_foreground: bool, game_paused: bool, scene_active: bool, input: PatronInput) {
    let now = crate::now_ms();

    let Some(player) = local_player_ped() else {
        set_owns_prompts(false);
        patron_clear_prompt("no player");
        return;
    };
    let Some(ppos) = entity_world_pos(player) else {
        return;
    };
    let in_veh = ped_current_vehicle(player);
    let companion_active = crate::bootycall::active_companion_ped().is_some();

    // Jason patron overlay: native Jack of Hearts VIP booth private dance + VISF Happy Ending.
    if is_jason_ped(player) && !is_ped_dead_or_dying(player) {
        let lucia_active = STATE
            .lock()
            .map(|st| {
                st.phase != ClubPhase::OffShift
                    || st.venue_idx.is_some()
                    || st.prompt_primary.is_some()
                    || st.prompt_secondary.is_some()
                    || st.prompt_cancel.is_some()
            })
            .unwrap_or(false);
        if lucia_active {
            request_abort("protagonist changed or dead");
        }
        if scene_active {
            if let Ok(mut ps) = PATRON_STATE.lock() {
                ps.pending_purchase = false;
                patron_reset_session(&mut ps);
            }
            patron_sync_work_flag();
            return;
        }
        if PATRON_ENABLED.load(Ordering::Relaxed) && crate::is_enabled() {
            if game_foreground && !game_paused {
                tick_jason_patron_frame(player, ppos, in_veh, game_foreground, game_paused, now, input);
            } else if let Ok(mut ps) = PATRON_STATE.lock() {
                ps.prompt_wanted = false;
                ps.accept_started_ms = None;
                drop(ps);
                patron_sync_work_flag();
            } else {
                patron_sync_work_flag();
            }
        } else {
            patron_clear_prompt("patron disabled");
        }
        return;
    }
    patron_clear_prompt("not Jason");

    if !ENABLED.load(Ordering::Relaxed) {
        request_abort("disabled");
        return;
    }

    if scene_active {
        set_owns_prompts(false);
        if let Ok(mut st) = STATE.lock() {
            set_desired_prompts(&mut st, None, None, None);
        }
        return;
    }

    if !is_lucia_ped(player) || is_ped_dead_or_dying(player) {
        request_abort("protagonist changed or dead");
        return;
    }

    // Handle completed native modal choices first (even while modal closes).
    if let Some(choice) = crate::native_ui::take_club_clockin_choice() {
        if let Ok(mut st) = STATE.lock() {
            if st.phase == ClubPhase::ClockInModal {
                match choice {
                    KitchenChoice::Bikini | KitchenChoice::Nude => {
                        let outfit = if choice == KitchenChoice::Bikini {
                            ShiftOutfit::StageLingerie
                        } else {
                            ShiftOutfit::KeepCurrent
                        };
                        st.shift_outfit = outfit;
                        st.phase = ClubPhase::OnShiftFloor;
                        st.outside_since_ms = 0;
                        st.stage_hype = 25;
                        st.shift_tips_usd = 0;
                        st.shift_dances_usd = 0;
                        st.shift_dances_count = 0;
                        st.shift_vip_count = 0;
                        // Establish true baseline main club floor Z: use the venue's verified
                        // main-floor ped height when known (so clocking in on an elevated entryway
                        // step can NEVER poison `club_floor_z`), otherwise sample indoor male
                        // patrons broadly across the lower floor.
                        let venue_ref = st
                            .venue_idx
                            .and_then(|i| CLUB_VENUES.get(i))
                            .unwrap_or(&CLUB_VENUES[0]);
                        let mut male_zs: Vec<f32> = Vec::new();
                        if let Some(known_z) = venue_ref.main_floor_ped_z {
                            st.club_floor_z = known_z;
                        } else {
                            let club_int = get_interior_at_coords(ppos);
                            if club_int != 0 {
                                for_each_live_ped(player, |ped, pos, _| {
                                    let dz = pos.z - ppos.z;
                                    if !is_ped_dead_or_dying(ped)
                                        && ped_current_vehicle(ped).is_none()
                                        && is_ped_male_human(ped)
                                        && pos.dist_2d(ppos) <= 28.0
                                        && get_interior_at_coords(pos) == club_int
                                        && (-1.50..=1.00).contains(&dz)
                                    {
                                        male_zs.push(pos.z);
                                    }
                                });
                            }
                            st.club_floor_z = compute_club_floor_z(ppos.z, &male_zs);
                        }
                        st.active_stage_floor_z = f32::NAN;
                        st.active_crowd_floor_z = st.club_floor_z;
                        LOGGED_CLIMB_UNLOCK.store(false, Ordering::Relaxed);
                        LOGGED_LEDGE_UNLOCK.store(false, Ordering::Relaxed);
                        LOGGED_PUSHOUT_UNLOCK.store(false, Ordering::Relaxed);
                        st.logged_first_ptfx = false;
                        st.dismissed_peds.clear();
                        st.last_stage_sweep_ms = 0;
                        st.last_trespass_refresh_ms = now;
                        st.pending_disable_trespass = false;
                        st.pending_enable_trespass = true;
                        st.pending_stage_sweep = true;
                        st.pending_stage_sweep_initial = true;
                        if let Ok(mut poles) = CAPTURED_STAGE_POLES.lock() {
                            poles.clear();
                            if let Some(venue) = st.venue_idx.and_then(|i| CLUB_VENUES.get(i)) {
                                poles.extend_from_slice(venue.stage_poles);
                            }
                        }
                        ON_SHIFT_FLAG.store(true, Ordering::Release);
                        bbc_mods::set_club_stage_unlock(true);
                        clear_player_jump_climb_ped_flags(player);
                        if outfit == ShiftOutfit::StageLingerie {
                            undress::request_preload_mandy_files(player);
                            undress::request_strip(player, StripLevel::StageLingerie, true);
                        }
                        let vname = st
                            .venue_idx
                            .and_then(|i| CLUB_VENUES.get(i))
                            .map_or("The Jack of Hearts", |v| v.name);
                        set_desired_objective(
                            &mut st,
                            Some("Jump onto the ~COLOR_MISSION_SIDE~stage~s~ to work the pole for tips, or invite a patron to a ~COLOR_MISSION_SIDE~private dance~s~."),
                        );
                        undress::request_toast(
                            "SHIFT STARTED",
                            &format!(
                                "Clocked in at {vname}! Jump up on stage to work the poles, or approach a guy for a private dance."
                            ),
                            4.5,
                        );
                        HAS_SCRIPT_WORK.store(true, Ordering::Release);
                        tracing::info!(
                            "intimacy[club]: clocked in at '{vname}' (outfit={outfit:?}, floor_z={:.2} from {} male samples, ppos_z={:.2}, stage_unlock=ON)",
                            st.club_floor_z,
                            male_zs.len(),
                            ppos.z
                        );
                    }
                    KitchenChoice::Decline => {
                        st.phase = ClubPhase::OffShift;
                        tracing::info!("intimacy[club]: declined clock-in modal");
                    }
                }
            }
        }
    }

    if let Some(choice) = crate::native_ui::take_club_offer_choice() {
        if let Ok(mut st) = STATE.lock() {
            if st.phase == ClubPhase::OfferModal {
                let venue = st.venue_idx.and_then(|i| CLUB_VENUES.get(i)).unwrap_or(&CLUB_VENUES[0]);
                match choice {
                    KitchenChoice::Bikini | KitchenChoice::Nude => {
                        let vip_upfront = choice == KitchenChoice::Nude;
                        let ped = st.client_ped;
                        if ped != 0 && is_ped_live(ped) && !is_ped_dead_or_dying(ped) {
                            let already_in_booth = st.pre_booth_return.is_some();
                            let chosen: Option<(&'static str, FurnitureTarget)> = if already_in_booth {
                                st.active_vip_seat.map(|s| {
                                    let lbl = if st.active_vip_booth_label.is_empty() {
                                        "VIP Booth"
                                    } else {
                                        st.active_vip_booth_label
                                    };
                                    (lbl, s)
                                })
                            } else if !venue.vip_booths.is_empty() {
                                // Strictly use verified MLO private VIP booths for this venue
                                // (zero fallback to random ground-floor or backstage couches).
                                let candidates: Vec<(&'static str, FurnitureTarget)> = venue
                                    .vip_booths
                                    .iter()
                                    .map(|b| {
                                        (
                                            b.label,
                                            furniture::build_verified_club_booth_target(
                                                b.seat_pos,
                                                b.floor_z,
                                                b.surface_z,
                                                b.heading_rad,
                                                ppos,
                                            ),
                                        )
                                    })
                                    .collect();
                                let counts: Vec<usize> = candidates
                                    .iter()
                                    .map(|(_, s)| count_ambient_peds_near_seat(player, ped, s))
                                    .collect();
                                pick_best_venue_vip_booth(&candidates, &counts)
                            } else {
                                let seats = furniture::scan_club_vip_seats(
                                    ppos,
                                    VIP_BOOTH_SCAN_RADIUS_M,
                                    st.club_floor_z,
                                );
                                let counts: Vec<usize> = seats
                                    .iter()
                                    .map(|s| count_ambient_peds_near_seat(player, ped, s))
                                    .collect();
                                pick_best_private_vip_booth_seat(&seats, st.club_floor_z, &counts)
                                    .map(|s| ("Scanned VIP Seat", s))
                            };
                            if let Some((booth_label, seat)) = chosen {
                                if !already_in_booth {
                                    st.pre_booth_return = Some((ppos, entity_yaw(player)));
                                }
                                st.active_vip_seat = Some(seat);
                                st.active_vip_booth_label = booth_label;
                                st.client_agreed_vip_upfront = vip_upfront;
                                st.client_configured = false;
                                st.client_entered_phase_ms = now;
                                st.last_client_cmd_ms = 0;
                                st.phase = ClubPhase::EnteringVipBooth;
                                st.booth_fade_stage = BoothFadeStage::NeedFadeOut;
                                st.booth_fade_stage_ms = now;
                                set_desired_prompts(&mut st, None, None, None);
                                set_desired_objective(&mut st, None);
                                undress::set_protected_escort_entities(ped, 0);
                                undress::register_ped_male_nude_profile(ped, MaleNudeProfile::tan_latino());
                                undress::request_preload_male_files(ped);

                                let offer_desc = if vip_upfront {
                                    format!("VIP Happy Ending (${})", venue.vip_happy_ending_usd)
                                } else {
                                    format!("Lap Dance (${})", venue.lap_dance_usd)
                                };
                                tracing::info!(
                                    "intimacy[club]: patron ped={ped:#x} accepted '{offer_desc}' -> EnteringVipBooth (fade-to-black) booth='{booth_label}' kind={:?} anchor=({:.2},{:.2},{:.2}) floor_z={:.2} surf_z={:.2} yaw={:.2} return={:?}",
                                    seat.kind,
                                    seat.anchor_pos.x,
                                    seat.anchor_pos.y,
                                    seat.anchor_pos.z,
                                    seat.floor_z,
                                    seat.surface_z,
                                    seat.anchor_yaw,
                                    st.pre_booth_return
                                );
                                HAS_SCRIPT_WORK.store(true, Ordering::Release);
                            } else {
                                tracing::warn!(
                                    "intimacy[club]: no real private VIP booth seat found within {:.0}m -> aborting offer cleanly",
                                    VIP_BOOTH_SCAN_RADIUS_M
                                );
                                undress::request_toast(
                                    "VIP BOOTH",
                                    "No private VIP booth seat found nearby right now.",
                                    3.5,
                                );
                                release_client_inner(&mut st, false, now);
                                st.phase = ClubPhase::OnShiftFloor;
                            }
                        } else if st.pre_booth_return.is_some() {
                            st.client_ped = 0;
                            st.phase = ClubPhase::InVipBoothIdle;
                        } else {
                            release_client_inner(&mut st, false, now);
                            st.phase = ClubPhase::OnShiftFloor;
                        }
                    }
                    KitchenChoice::Decline => {
                        if st.pre_booth_return.is_some() {
                            st.phase = ClubPhase::InVipBoothIdle;
                            tracing::info!("intimacy[club]: cancelled repeat private dance offer (staying in booth)");
                        } else {
                            release_client_inner(&mut st, true, now);
                            st.phase = ClubPhase::OnShiftFloor;
                            tracing::info!("intimacy[club]: cancelled private dance offer");
                        }
                    }
                }
            }
        }
    }

    if let Some(choice) = crate::native_ui::take_club_upsell_choice() {
        if let Ok(mut st) = STATE.lock() {
            if st.phase == ClubPhase::UpsellModal {
                match choice {
                    KitchenChoice::Bikini => {
                        // Accept: Seamless VISF VIP Booth Happy Ending right on this chair/sofa!
                        if let Some(seat) = st.active_vip_seat {
                            let cped = st.client_ped;
                            if cped != 0 && is_ped_live(cped) {
                                stop_lap_dance_locks_inner(&mut st, player, false);
                                st.pending_launch_visf = Some((cped, seat));
                                tracing::info!(
                                    "intimacy[club]: mid-dance VIP Happy Ending accepted -> queuing seamless VISF handoff on {:?} ent={:#x}",
                                    seat.kind,
                                    seat.entity
                                );
                            } else {
                                stop_lap_dance_locks_inner(&mut st, player, true);
                                if st.pre_booth_return.is_some() {
                                    st.client_ped = 0;
                                    st.phase = ClubPhase::InVipBoothIdle;
                                    set_desired_objective(
                                        &mut st,
                                        Some("You're in the ~COLOR_MISSION_SIDE~private VIP booth~s~. Press [Y/E] to ~COLOR_MISSION_SIDE~leave the booth~s~ and return to the club floor."),
                                    );
                                } else {
                                    release_client_inner(&mut st, false, now);
                                    st.phase = ClubPhase::OnShiftFloor;
                                }
                            }
                        } else {
                            st.phase = ClubPhase::LapDancing;
                        }
                    }
                    KitchenChoice::Nude => {
                        // Option: Strip / Tease layer mid-dance!
                        st.lap_strip = match st.lap_strip {
                            LapStripStage::ShiftOutfit => LapStripStage::TopOff,
                            LapStripStage::TopOff => LapStripStage::FullNude,
                            LapStripStage::FullNude => LapStripStage::ShiftOutfit,
                        };
                        match st.lap_strip {
                            LapStripStage::TopOff => {
                                undress::request_strip(player, StripLevel::Top, true);
                                undress::request_transient_toast("VIP TEASE", "Top removed!", 1.5);
                            }
                            LapStripStage::FullNude => {
                                undress::request_strip(player, StripLevel::Full, true);
                                undress::request_transient_toast("VIP TEASE", "Fully nude!", 1.5);
                            }
                            LapStripStage::ShiftOutfit => {
                                undress::request_restore_ped(player);
                                if st.shift_outfit == ShiftOutfit::StageLingerie {
                                    st.pending_reapply_shift_outfit_at_ms = now.saturating_add(500);
                                }
                                undress::request_transient_toast("VIP TEASE", "Stage outfit restored", 1.5);
                            }
                        }
                        st.phase = ClubPhase::LapDancing;
                    }
                    KitchenChoice::Decline => {
                        st.phase = ClubPhase::LapDancing;
                    }
                }
            }
        }
    }

    // Launch pending seamless VISF VIP booth scene outside the mutex lock!
    let visf_req = STATE.lock().ok().and_then(|mut s| s.pending_launch_visf.take());
    if let Some((cped, seat)) = visf_req {
        if crate::start_escort_scene(cped, 0, true, Some(seat)) {
            if let Ok(mut st) = STATE.lock() {
                st.phase = ClubPhase::InVisfVipScene;
                st.client_entered_phase_ms = now;
                set_desired_objective(&mut st, None);
                set_desired_prompts(&mut st, None, None, None);
                set_owns_prompts(false);
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
            }
            return;
        } else {
            tracing::warn!("intimacy[club]: start_escort_scene failed on VIP booth seat -> restoring visibility");
            if let Ok(mut st) = STATE.lock() {
                if st.screen_faded_by_us {
                    st.pending_force_fade_in = true;
                }
                st.booth_fade_stage = BoothFadeStage::Done;
                st.phase = if st.pre_booth_return.is_some() {
                    ClubPhase::InVipBoothIdle
                } else {
                    ClubPhase::OnShiftFloor
                };
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
            }
        }
    }

    // Re-apply shift lingerie cleanly after VISF scene exit or mid-shift restore settles.
    if let Ok(mut st) = STATE.lock() {
        if st.pending_reapply_shift_outfit_at_ms != 0 && now >= st.pending_reapply_shift_outfit_at_ms {
            st.pending_reapply_shift_outfit_at_ms = 0;
            if matches!(
                st.phase,
                ClubPhase::OnShiftFloor | ClubPhase::LapDancing | ClubPhase::InVipBoothIdle
            ) && st.shift_outfit == ShiftOutfit::StageLingerie
            {
                undress::request_strip(player, StripLevel::StageLingerie, true);
            }
        }
    }

    if !game_foreground || game_paused || crate::native_ui::is_modal_open() {
        return;
    }

    let escort_active = crate::escort::is_active_dance_or_solicit();
    let pole_state = crate::escort::is_pole_dancing();
    let near_pole = crate::escort::is_near_pole();

    let Ok(mut st) = STATE.lock() else { return };

    // 1) Detect whether Lucia is inside a supported strip club (every 300ms)
    if now.saturating_sub(st.last_venue_scan_ms) >= 300 {
        st.last_venue_scan_ms = now;
        let detected = if in_veh.is_none() {
            detect_current_club_venue(ppos)
        } else {
            None
        };
        if let Some(vidx) = detected {
            if st.venue_idx != Some(vidx) {
                undress::request_preload_stage_lingerie(player);
                tracing::info!(
                    "intimacy[club]: entered '{}' (arch_key={:#018x}, pos=({:.1},{:.1},{:.1}))",
                    CLUB_VENUES[vidx].name,
                    CLUB_VENUES[vidx].arch_key,
                    ppos.x,
                    ppos.y,
                    ppos.z
                );
            }
            st.venue_idx = Some(vidx);
            st.outside_since_ms = 0;
        } else if st.phase == ClubPhase::OffShift {
            if let Some(prev) = st.venue_idx.take() {
                tracing::info!(
                    "intimacy[club]: exited '{}' (in_veh={}, pos=({:.1},{:.1},{:.1})) -> clearing club prompts",
                    CLUB_VENUES[prev].name,
                    in_veh.is_some(),
                    ppos.x,
                    ppos.y,
                    ppos.z
                );
            }
        } else {
            if st.outside_since_ms == 0 {
                st.outside_since_ms = now;
            } else if now.saturating_sub(st.outside_since_ms) >= LEAVE_CLUB_GRACE_MS {
                clock_out_inner(&mut st, Some(player), "left club interior", true, now);
                st.venue_idx = None;
                return;
            }
        }
    }

    // Determine if `strip_club` owns `CUiPrompt` slots [6..9] this frame.
    let inside_club = st.venue_idx.is_some();
    let in_club_owned_state = matches!(
        st.phase,
        ClubPhase::EnteringVipBooth
            | ClubPhase::LapDancing
            | ClubPhase::UpsellModal
            | ClubPhase::InVipBoothIdle
            | ClubPhase::LeavingVipBooth
    );
    let want_own_prompts = !companion_active
        && in_veh.is_none()
        && (in_club_owned_state || (inside_club && !escort_active));
    set_owns_prompts(want_own_prompts);

    if !inside_club && st.phase == ClubPhase::OffShift {
        set_desired_prompts(&mut st, None, None, None);
        return;
    }

    // 1b) While on shift inside the club, keep jump/climb stage locks lifted, and queue script-thread
    // trespass refresh + stage dancer sweeps (never mutating entity pools from the render thread!).
    if !matches!(st.phase, ClubPhase::OffShift | ClubPhase::ClockInModal) {
        clear_player_jump_climb_ped_flags(player);
        if now.saturating_sub(st.last_trespass_refresh_ms) >= 500 {
            st.last_trespass_refresh_ms = now;
            st.pending_enable_trespass = true;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
        }
        if inside_club && now.saturating_sub(st.last_stage_sweep_ms) >= 2_500 {
            st.last_stage_sweep_ms = now;
            st.pending_stage_sweep = true;
            HAS_SCRIPT_WORK.store(true, Ordering::Release);
        }
    }

    // 2) Live Stage Crowd (Real Club Patrons Only) & Native `anm_paper` Flying Cash Tipping!
    if st.phase == ClubPhase::OnShiftFloor {
        if let Some((pole_pos, floor_z, move_idx, outfit_stage)) = pole_state {
            let active_venue = st
                .venue_idx
                .and_then(|i| CLUB_VENUES.get(i))
                .unwrap_or(&CLUB_VENUES[0]);
            let stage_crowd_floor_z =
                surrounding_floor_z_for_stage_spot(active_venue, pole_pos, st.club_floor_z);
            st.active_stage_floor_z = floor_z;
            st.active_crowd_floor_z = stage_crowd_floor_z;
            if !st.was_pole_dancing {
                st.was_pole_dancing = true;
                st.pole_started_ms = now;
                st.last_pole_move_idx = move_idx;
                st.last_pole_outfit_stage = outfit_stage;
                st.next_tip_ms = now.saturating_add(5_000);
                set_desired_objective(
                    &mut st,
                    Some("Perform on the ~COLOR_MISSION_SIDE~stage pole~s~ to hype the crowd and earn ~COLOR_MONEY~cash tips~s~."),
                );
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
                tracing::info!(
                    "intimacy[club]: started stage pole performance at ({:.1},{:.1},{:.1})",
                    pole_pos.x,
                    pole_pos.y,
                    floor_z
                );
            } else {
                let mut hype_spike = false;
                if move_idx != st.last_pole_move_idx {
                    st.last_pole_move_idx = move_idx;
                    st.stage_hype = (st.stage_hype + 14).min(100);
                    hype_spike = true;
                }
                if outfit_stage > st.last_pole_outfit_stage {
                    st.stage_hype = (st.stage_hype + 24).min(100);
                    hype_spike = true;
                }
                st.last_pole_outfit_stage = outfit_stage;
                if hype_spike && st.crowd.iter().any(|c| c.arrived) {
                    queue_stage_make_it_rain_burst(&mut st, pole_pos, floor_z);
                }
            }

            // Maintain up to 4 real live male patrons on the lower club floor around the stage edge
            // (never climbing onto the stage!).
            st.crowd.retain(|c| c.ped != 0 && is_ped_live(c.ped) && !is_ped_dead_or_dying(c.ped));
            if st.crowd.len() < MAX_STAGE_CROWD && now.saturating_sub(st.last_patron_scan_ms) >= 900 {
                st.last_patron_scan_ms = now;
                let watch_slots = compute_crowd_watch_slots(pole_pos, floor_z, stage_crowd_floor_z);
                if st.crowd.is_empty() {
                    tracing::info!(
                        "intimacy[club]: off-stage floor crowd slots (stage_z={:.2}, club_z={:.2}): ({:.1},{:.1},{:.2}) ({:.1},{:.1},{:.2}) ({:.1},{:.1},{:.2}) ({:.1},{:.1},{:.2})",
                        floor_z,
                        stage_crowd_floor_z,
                        watch_slots[0].x, watch_slots[0].y, watch_slots[0].z,
                        watch_slots[1].x, watch_slots[1].y, watch_slots[1].z,
                        watch_slots[2].x, watch_slots[2].y, watch_slots[2].z,
                        watch_slots[3].x, watch_slots[3].y, watch_slots[3].z,
                    );
                }
                let club_int = get_interior_at_coords(ppos);
                let mut found_new: Vec<(f32, usize)> = Vec::new();
                for_each_live_ped(player, |ped, pos, _| {
                    if ped == st.client_ped || is_ped_dead_or_dying(ped) {
                        return;
                    }
                    if ped_current_vehicle(ped).is_some() {
                        return;
                    }
                    if club_int != 0 && get_interior_at_coords(pos) != club_int {
                        return;
                    }
                    // Strictly lower main club floor patrons (never recruit peds on stage or 2nd floor).
                    if !is_patron_on_lower_floor(pos.z, st.active_stage_floor_z, stage_crowd_floor_z) {
                        return;
                    }
                    let d = pos.dist_2d(pole_pos);
                    if d > STAGE_CROWD_SCAN_RADIUS_M {
                        return;
                    }
                    if st.crowd.iter().any(|c| c.ped == ped) || found_new.iter().any(|&(_, p)| p == ped) {
                        return;
                    }
                    if is_ped_male_human(ped) {
                        found_new.push((d, ped));
                    }
                });
                found_new.sort_by(|a, b| a.0.total_cmp(&b.0));
                for &(_, ped) in &found_new {
                    let idx = st.crowd.len();
                    if idx >= MAX_STAGE_CROWD {
                        break;
                    }
                    st.crowd.push(CrowdPatron {
                        ped,
                        slot_pos: watch_slots[idx],
                        clip_idx: idx % CROWD_RAIN_CLIPS.len(),
                        configured: false,
                        arrived: false,
                        arrived_at_ms: 0,
                        anim_dict_requested: false,
                        anim_playing: false,
                        last_cmd_ms: 0,
                        next_clip_swap_ms: now.saturating_add(7_500 + (idx as u64) * 1_800),
                        next_bill_throw_ms: now.saturating_add(900 + (idx as u64) * 550),
                    });
                    HAS_SCRIPT_WORK.store(true, Ordering::Release);
                }
                if st.crowd.len() != st.last_crowd_log_count {
                    st.last_crowd_log_count = st.crowd.len();
                    tracing::info!(
                        "intimacy[club]: live stage crowd count={} (real club patrons within {:.0}m)",
                        st.crowd.len(),
                        STAGE_CROWD_SCAN_RADIUS_M
                    );
                }
            }

            // Periodic individual thrown 3D dollar bills from each watching patron's right hand!
            let stage_target = Vec3::new(pole_pos.x, pole_pos.y, floor_z + 1.35);
            let mut throws_to_queue = Vec::new();
            for (idx, patron) in st.crowd.iter_mut().enumerate() {
                if patron.arrived && now >= patron.next_bill_throw_ms {
                    patron.next_bill_throw_ms = now.saturating_add(1_900 + ((idx as u64) * 350));
                    if let Some(hand) = patron_hand_throw_origin(patron.ped, stage_target) {
                        let rot = compute_cash_throw_rot_deg(hand, stage_target);
                        throws_to_queue.push((hand, rot));
                    }
                }
            }
            for (hand, rot) in throws_to_queue {
                queue_ptfx_burst(&mut st, FX_CASH_THROWN, hand, rot, 1.0);
            }

            // Periodic real Green Wallet cash tips ONLY when at least 1 real patron is watching!
            let watching = st.crowd.iter().filter(|c| c.arrived).count();
            if now >= st.next_tip_ms {
                st.next_tip_ms = now.saturating_add(5_500);
                if watching > 0 {
                    st.stage_hype = (st.stage_hype + 6).min(100);
                    let tip = compute_stage_tip_usd(st.stage_hype, watching, outfit_stage);
                    st.shift_tips_usd = st.shift_tips_usd.saturating_add(tip);
                    queue_stage_make_it_rain_burst(&mut st, pole_pos, floor_z);
                    queue_payout(&mut st, tip, "STAGE TIP", true);
                }
            }
            if !st.crowd.is_empty() || !st.ptfx_loaded {
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
            }
        } else if st.was_pole_dancing {
            // Lucia stepped off the pole -> release crowd Make-It-Rain clips so real club patrons
            // remain on the floor ready to be invited for a Private Dance!
            st.was_pole_dancing = false;
            st.active_stage_floor_z = f32::NAN;
            release_crowd_inner(&mut st);
            set_desired_objective(
                &mut st,
                Some("Work the ~COLOR_MISSION_SIDE~stage pole~s~ for tips or invite a patron to a ~COLOR_MISSION_SIDE~private dance~s~."),
            );
        }
    }

    // If `escort` currently owns prompts (e.g. pole dancing), do NOT poll prompts or overwrite them.
    if !want_own_prompts {
        st.prompt_primary = None;
        st.prompt_secondary = None;
        st.prompt_cancel = None;
        st.prompts_dirty = false;
        return;
    }

    // 3) Poll native `CUiPrompt` slots [6..9]
    let (p_primary, p_secondary, p_cancel) = crate::prompt::poll_escort_triggered();
    let venue = st.venue_idx.and_then(|i| CLUB_VENUES.get(i)).unwrap_or(&CLUB_VENUES[0]);

    // Detect LuciaPlayer near the circle
    let near_nine1nine_stage_ground =
    venue.id == "nine1nine"
    && ppos.z < NINE1NINE_STAGE_DANCE_POS.z
    && ppos.dist_2d(NINE1NINE_STAGE_DANCE_POS)
        <= NINE1NINE_STAGE_PROMPT_RADIUS_M;

    // 4) Club Shift State Machine
    match st.phase {
        ClubPhase::EnteringNine1NineStage
        | ClubPhase::LeavingNine1NineStage => {
            set_desired_prompts(&mut st, None, None, None);
        }

        ClubPhase::OnNine1NineStage => {
            if p_cancel {
                st.phase = ClubPhase::LeavingNine1NineStage;
                st.booth_fade_stage = BoothFadeStage::NeedFadeOut;
                st.booth_fade_stage_ms = now;

                set_desired_prompts(&mut st, None, None, None);
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
            } else {
                set_desired_prompts(
                    &mut st,
                    None,
                    None,
                    Some("Return to Floor"),
                );
            }
        }
        ClubPhase::OffShift => {
             if near_pole {
                if p_primary {
                    set_owns_prompts(false);
                    crate::prompt::reset_escort_latches();
                    drop(st);
                    let _ = crate::escort::request_start_nearby_pole_dance();
                    return;
                } else if p_secondary {
                    st.phase = ClubPhase::ClockInModal;
                    crate::native_ui::open_club_clockin_modal(venue.name);
                }
                set_desired_prompts(&mut st, Some("Dance on Pole"), Some("Clock In (Strip Club)"), None);
            } else {
                if p_primary {
                    st.phase = ClubPhase::ClockInModal;
                    crate::native_ui::open_club_clockin_modal(venue.name);
                }

                let clockin_prompt = match venue.id {
                    "delights_cabaret" => "Clock In at Delights Cabaret",
                    "nine1nine" => "Clock In at NINE1NINE",
                    _ => "Clock In at Jack of Hearts",
                };

                set_desired_prompts(&mut st, Some(clockin_prompt), None, None);
            }
        }
        ClubPhase::ClockInModal
        | ClubPhase::OfferModal
        | ClubPhase::EnteringVipBooth
        | ClubPhase::UpsellModal
        | ClubPhase::InVisfVipScene
        | ClubPhase::LeavingVipBooth => {
            set_desired_prompts(&mut st, None, None, None);
        }
        ClubPhase::OnShiftFloor => {
            // Scan nearest live male patron on the club floor every 220ms.
            if now.saturating_sub(st.last_patron_scan_ms) >= 220 {
                st.last_patron_scan_ms = now;
                st.nearby_patron =
                    scan_nearest_club_patron(player, ppos, &st.declined_patrons, now, PATRON_OFFER_RANGE_M);
            }

            if p_cancel {
                clock_out_inner(&mut st, Some(player), "player clocked out", true, now);
                return;
            }
            // NINE1NINE Stage Dance Prompt
            if venue.id == "nine1nine" && near_nine1nine_stage_ground {
                if p_primary
                    && st.pre_stage_return.is_none()
                    && st.pre_booth_return.is_none()
                    && st.booth_fade_stage == BoothFadeStage::Done
                    && !st.screen_faded_by_us
                {
                    st.pre_stage_return = Some((ppos, entity_yaw(player)));
                    st.phase = ClubPhase::EnteringNine1NineStage;
                    st.booth_fade_stage = BoothFadeStage::NeedFadeOut;
                    st.booth_fade_stage_ms = now;

                    crate::prompt::reset_escort_latches();
                    set_desired_prompts(&mut st, None, None, None);
                    HAS_SCRIPT_WORK.store(true, Ordering::Release);
                    return;
                }

                set_desired_prompts(
                    &mut st,
                    Some("Dance on Stage"),
                    None,
                    Some("Clock Out"),
                );
            } else if near_pole {
                if p_primary {
                    set_owns_prompts(false);
                    crate::prompt::reset_escort_latches();
                    drop(st);
                    let _ = crate::escort::request_start_nearby_pole_dance();
                    return;
                }
                set_desired_prompts(&mut st, Some("Perform on Stage Pole"), None, Some("Clock Out"));
            } else if let Some((patron_ped, _, _)) = st.nearby_patron {
                if p_primary {
                    st.client_ped = patron_ped;
                    st.phase = ClubPhase::OfferModal;
                    crate::native_ui::open_club_offer_modal(
                        venue.lap_dance_usd,
                        venue.vip_happy_ending_usd,
                    );
                }
                set_desired_prompts(&mut st, Some("Offer Private Dance"), None, Some("Clock Out"));
            } else {
                set_desired_prompts(&mut st, None, None, Some("Clock Out"));
            }
        }
        ClubPhase::InVipBoothIdle => {
            if p_cancel {
                clock_out_inner(&mut st, Some(player), "player clocked out from VIP booth", true, now);
                return;
            }
            if p_primary {
                if st.pre_booth_return.is_some() {
                    st.phase = ClubPhase::LeavingVipBooth;
                    st.booth_fade_stage = BoothFadeStage::NeedFadeOut;
                    st.booth_fade_stage_ms = now;
                    set_desired_prompts(&mut st, None, None, None);
                    set_desired_objective(&mut st, None);
                    HAS_SCRIPT_WORK.store(true, Ordering::Release);
                    tracing::info!("intimacy[club]: Lucia chose Leave Private Booth -> LeavingVipBooth (fade-to-black)");
                } else {
                    release_client_inner(&mut st, true, now);
                    st.phase = ClubPhase::OnShiftFloor;
                    set_desired_objective(
                        &mut st,
                        Some("Work the ~COLOR_MISSION_SIDE~stage pole~s~ for tips or invite a patron to a ~COLOR_MISSION_SIDE~private dance~s~."),
                    );
                }
                return;
            }
            let can_repeat = st.client_ped != 0
                && is_ped_live(st.client_ped)
                && !is_ped_dead_or_dying(st.client_ped)
                && st.active_vip_seat.is_some();
            if can_repeat && p_secondary {
                st.phase = ClubPhase::OfferModal;
                crate::native_ui::open_club_offer_modal(
                    venue.lap_dance_usd,
                    venue.vip_happy_ending_usd,
                );
                set_desired_prompts(&mut st, None, None, None);
                return;
            }
            set_desired_prompts(
                &mut st,
                Some("Leave Private Booth"),
                can_repeat.then_some("Another Private Dance"),
                Some("Clock Out"),
            );
        }
        ClubPhase::LapDancing => {
            let cped = st.client_ped;
            if cped == 0 || !is_ped_live(cped) || is_ped_dead_or_dying(cped) {
                stop_lap_dance_locks_inner(&mut st, player, true);
                if st.pre_booth_return.is_some() {
                    st.client_ped = 0;
                    st.phase = ClubPhase::InVipBoothIdle;
                    set_desired_objective(
                        &mut st,
                        Some("You're in the ~COLOR_MISSION_SIDE~private VIP booth~s~. Press [Y/E] to ~COLOR_MISSION_SIDE~leave the booth~s~ and return to the club floor."),
                    );
                } else {
                    release_client_inner(&mut st, false, now);
                    st.phase = ClubPhase::OnShiftFloor;
                    set_desired_objective(
                        &mut st,
                        Some("Work the ~COLOR_MISSION_SIDE~stage pole~s~ for tips or invite a patron to a ~COLOR_MISSION_SIDE~private dance~s~."),
                    );
                }
                return;
            }

            if p_primary {
                // Cycle paired native 1m_1f lap-dance move & update Lucia's relative mover transform!
                if let Some((dh, cf, cm)) = st.lap_active_anim.take() {
                    st.pending_stop_lap_anim = Some((player, cped, dh, cf, cm));
                }
                st.lap_move_idx = (st.lap_move_idx + 1) % LAP_DANCE_MOVES.len();
                if let Some(seat) = st.active_vip_seat {
                    let ((m_pos, m_yaw), (f_pos, f_yaw)) = compute_lap_pair_transforms(
                        &seat,
                        st.lap_move_idx,
                        st.lap_nudge_pos,
                        st.lap_nudge_yaw,
                    );
                    undress::request_pole_move(cped, m_pos, m_yaw);
                    undress::request_pole_move(player, f_pos, f_yaw);
                }
                queue_lap_move_anim(&mut st, now);
            } else if p_secondary {
                // Open native VIP Booth Upsell / Strip modal!
                st.phase = ClubPhase::UpsellModal;
                let strip_lbl = match st.lap_strip {
                    LapStripStage::ShiftOutfit => "Strip Top (Topless)",
                    LapStripStage::TopOff => "Strip Completely Nude",
                    LapStripStage::FullNude => "Restore Stage Outfit",
                };
                crate::native_ui::open_club_upsell_modal(venue.upsell_bonus_usd, strip_lbl);
            } else if p_cancel {
                // Finish Lap Dance, collect real Wallet cash, and stay in the private booth until
                // Lucia chooses `[Y/E] Leave Private Booth`!
                let elapsed = now.saturating_sub(st.lap_started_ms);
                stop_lap_dance_locks_inner(&mut st, player, true);
                if elapsed >= 2_000 {
                    let rate = venue.lap_dance_usd;
                    st.shift_dances_usd = st.shift_dances_usd.saturating_add(rate);
                    st.shift_dances_count = st.shift_dances_count.saturating_add(1);
                    queue_payout(&mut st, rate, "LAP DANCE PAYOUT", false);
                }
                if st.lap_strip != LapStripStage::ShiftOutfit {
                    st.lap_strip = LapStripStage::ShiftOutfit;
                    undress::request_restore_ped(player);
                    if st.shift_outfit == ShiftOutfit::StageLingerie {
                        st.pending_reapply_shift_outfit_at_ms = now.saturating_add(500);
                    }
                }
                if st.pre_booth_return.is_some() {
                    st.phase = ClubPhase::InVipBoothIdle;
                    set_desired_objective(
                        &mut st,
                        Some("You're in the ~COLOR_MISSION_SIDE~private VIP booth~s~. Press [Y/E] to ~COLOR_MISSION_SIDE~leave the booth~s~ and return to the club floor."),
                    );
                } else {
                    release_client_inner(&mut st, true, now);
                    st.phase = ClubPhase::OnShiftFloor;
                    set_desired_objective(
                        &mut st,
                        Some("Work the ~COLOR_MISSION_SIDE~stage pole~s~ for tips or invite a patron to a ~COLOR_MISSION_SIDE~private dance~s~."),
                    );
                }
                return;
            }

            set_desired_prompts(
                &mut st,
                Some("Next Lap Move"),
                Some("VIP Happy Ending / Strip"),
                Some("Finish Dance"),
            );
        }
    }

    if st.prompts_dirty
        || st.lap_anim_req.is_some_and(|r| !r.dispatched)
        || st.pending_stop_lap_anim.is_some()
        || !st.pending_payouts.is_empty()
        || st.pending_cash_verify.is_some()
        || !st.pending_dismiss_clients.is_empty()
        || !st.pending_stop_crowd.is_empty()
        || !st.pending_ptfx.is_empty()
        || st.pending_stage_sweep
        || !st.pending_remove_block_handles.is_empty()
        || st.pending_enable_trespass
        || st.pending_disable_trespass
        || st.pending_force_fade_in
        || st.screen_faded_by_us
        || matches!(st.phase, ClubPhase::EnteringVipBooth | ClubPhase::LeavingVipBooth)
        || matches!(st.phase, ClubPhase::EnteringNine1NineStage | ClubPhase::LeavingNine1NineStage) //nineonenine club
    {
        HAS_SCRIPT_WORK.store(true, Ordering::Release);
    }
}

// ============================================================================
// Script-Thread Pump (Called Under `RVA_NATIVES_LOCK` Inside `undress::hook_unlock`)
// ============================================================================

pub unsafe fn pump_script_thread_locked(now_ms: u64) {
    // Patron overlay prompt/cash handling runs before the Lucia state lock (separate mutex).
    unsafe { patron_pump_script_thread_locked(now_ms) };

    // Snapshot `escort` state BEFORE locking `strip_club::STATE` so we maintain a strict
    // acyclic lock order (`escort::STATE` never acquired while holding `strip_club::STATE`).
    let escort_active = crate::escort::is_active_dance_or_solicit();
    let escort_near_pole = crate::escort::is_near_pole();

    let Ok(mut st) = STATE.lock() else { return };

    // 0a) Guaranteed fail-safe screen fade-in so a booth transition can NEVER leave the screen black.
    let fade_failsafe_expired = st.screen_faded_by_us
        && now_ms.saturating_sub(st.screen_faded_since_ms) >= BOOTH_FADE_FAILSAFE_MS;
    if st.pending_force_fade_in || fade_failsafe_expired {
        if fade_failsafe_expired && !st.pending_force_fade_in {
            tracing::warn!(
                "intimacy[club]: booth fade fail-safe triggered after {}ms -> forcing cam_fade_in",
                now_ms.saturating_sub(st.screen_faded_since_ms)
            );
        }
        unsafe { cam_fade_in_locked(400) };
        st.pending_force_fade_in = false;
        st.screen_faded_by_us = false;
        // Remember whether the teleport completed before resetting the fade state.
        let stage_teleport_completed = matches!(
            st.booth_fade_stage,
            BoothFadeStage::HoldingBlackBeforeFadeIn
        );

        st.booth_fade_stage = BoothFadeStage::Done;

        // Preserve existing VIP recovery.
        if matches!(
            st.phase,
            ClubPhase::EnteringVipBooth | ClubPhase::LeavingVipBooth
        ) {
            st.phase = if st.pre_booth_return.is_some() {
                ClubPhase::InVipBoothIdle
            } else {
                ClubPhase::OnShiftFloor
            };
        }

        // NINE1NINE stage entry recovery.
        else if st.phase == ClubPhase::EnteringNine1NineStage {
            if stage_teleport_completed {
                st.phase = ClubPhase::OnNine1NineStage;
            } else {
                st.phase = ClubPhase::OffShift;
                st.pre_stage_return = None;
            }
        }

        // NINE1NINE stage exit recovery.
        else if st.phase == ClubPhase::LeavingNine1NineStage {
            if stage_teleport_completed {
                st.phase = ClubPhase::OffShift;
                st.pre_stage_return = None;
            } else {
                st.phase = ClubPhase::OnNine1NineStage;
            }
        }
    }

    // 0) Execute ALL native stage-blocking, trespass-auth, and stage-stripper clearing strictly
    // on the script thread under `RVA_NATIVES_LOCK` (zero render-thread entity/pool races!).
    for h in st.pending_remove_block_handles.drain(..) {
        if h >= 0 {
            remove_scenario_blocking_area_native(h);
            tracing::info!("intimacy[club]: removed stage scenario blocking AABB handle={h}");
        }
    }
    if st.pending_disable_trespass {
        st.pending_disable_trespass = false;
        disable_player_shift_authorization(local_player_ped().unwrap_or(0), &mut st.saved_trespass);
    }
    if st.pending_enable_trespass {
        st.pending_enable_trespass = false;
        if let Some(player) = local_player_ped() {
            if !matches!(st.phase, ClubPhase::OffShift | ClubPhase::ClockInModal) {
                enable_player_shift_authorization(player, &mut st.saved_trespass);
            }
        }
    }
    if st.pending_stage_sweep {
        st.pending_stage_sweep = false;
        let initial = st.pending_stage_sweep_initial;
        st.pending_stage_sweep_initial = false;
        if !matches!(st.phase, ClubPhase::OffShift | ClubPhase::ClockInModal) {
            if let Some(player) = local_player_ped() {
                if let Some(ppos) = entity_world_pos(player) {
                    unsafe { clear_stage_strippers_and_block_locked(&mut st, player, ppos, now_ms, initial) };
                }
            }
        }
    }

    // 1) Sync native `CUiPrompt` slots [6..9] when owned by `strip_club`, OR clear them on
    // ownership release / protagonist switch to Jason so `[Y] Clock In at Jack of Hearts` never sticks.
    let is_lucia_live = local_player_ped().is_some_and(|p| is_lucia_ped(p) && !is_ped_dead_or_dying(p));
    let patron_prompt_live =
        PATRON_PROMPT_OWNED.load(Ordering::Acquire) || PATRON_PROMPT_SHOWN.load(Ordering::Acquire);
    if OWNS_PROMPTS.load(Ordering::Acquire) && is_lucia_live && !patron_prompt_live {
        PROMPT_CLEAR_PENDING.store(false, Ordering::Release);
        if st.prompts_dirty {
            if crate::prompt::set_escort_prompts(st.prompt_primary, st.prompt_secondary, st.prompt_cancel) {
                st.prompts_dirty = false;
            } else {
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
            }
        }
    } else if !patron_prompt_live
        && (PROMPT_CLEAR_PENDING.swap(false, Ordering::AcqRel)
            || (!is_lucia_live && crate::prompt::has_visible_escort_prompts()))
    {
        st.prompts_dirty = false;
        if !is_lucia_live || (!escort_active && !escort_near_pole) {
            if !crate::prompt::set_escort_prompts(None, None, None) {
                PROMPT_CLEAR_PENDING.store(true, Ordering::Release);
                HAS_SCRIPT_WORK.store(true, Ordering::Release);
            }
        }
    }

    // 2) Sync native bottom-center objective bar (`uiObjectivesDataProvider`)
    // Only touch the objective bar when `escort.rs` is not actively soliciting outdoors.
    if !escort_active || st.was_pole_dancing {
        match st.desired_objective.as_deref() {
            Some(text) => {
                let changed = text != st.last_objective_sent;
                let refresh = now_ms.saturating_sub(st.last_objective_ms) >= 45_000;
                if (changed || refresh) && set_native_objective_text(text, 90_000) {
                    st.last_objective_sent = text.to_owned();
                    st.last_objective_ms = now_ms;
                }
            }
            None => {
                if !st.last_objective_sent.is_empty() {
                    clear_native_objective_text();
                    st.last_objective_sent.clear();
                    st.last_objective_ms = 0;
                }
            }
        }
    }

    // 3) Drive immersive Fade-to-Black Private VIP Booth entry & return transitions!

    // NINE1NINE elevated stage entry and return.
    if matches!(
        st.phase,
        ClubPhase::EnteringNine1NineStage | ClubPhase::LeavingNine1NineStage
    ) && st.booth_fade_stage != BoothFadeStage::Done
    {
        let entering = st.phase == ClubPhase::EnteringNine1NineStage;
        let elapsed = now_ms.saturating_sub(st.booth_fade_stage_ms);

        //play twerk animation upon teleporting to sky stage in NINE1NINE
        let stage_twerk_dict_hash =
            joaat32("scripted@non_interactive_events@ped_twerk@showoff_twerk");
        let stage_twerk_clip_hash = joaat32("1f_standing_loop_ped_00");

        if entering
            && unsafe { does_anim_dict_exist_locked(stage_twerk_dict_hash) }
            && !unsafe { has_anim_dict_loaded_locked(stage_twerk_dict_hash) }
        {
            unsafe { request_anim_dict_locked(stage_twerk_dict_hash) };
        }

        match st.booth_fade_stage {
            BoothFadeStage::NeedFadeOut => {
                unsafe { cam_fade_out_locked(BOOTH_FADE_OUT_MS, true) };
                st.screen_faded_by_us = true;
                st.screen_faded_since_ms = now_ms;
                st.booth_fade_stage = BoothFadeStage::WaitingBlack;
                st.booth_fade_stage_ms = now_ms;
            }

            BoothFadeStage::WaitingBlack => {
                let is_black = unsafe { cam_is_faded_out_locked() };

                if should_complete_fade_out_wait(is_black, elapsed) {
                    let player = local_player_ped().unwrap_or(0);

                    let destination = if entering {
                        Some((
                            NINE1NINE_STAGE_DANCE_POS,
                            NINE1NINE_STAGE_DANCE_YAW_RAD,
                        ))
                    } else {
                        st.pre_stage_return
                    };

                    if player != 0
                        && is_lucia_ped(player)
                        && !is_ped_dead_or_dying(player)
                        && let Some((pos, yaw)) = destination
                    {
                        unsafe {
                            if entering {
                                let _ = clear_ped_tasks_primary_locked(
                                    player, true, true, true, true,
                                );
                            } else {
                            let _ = clear_ped_tasks_primary_locked(player, true, true, true, true);
                            }
                            set_entity_coords_locked(player, pos, yaw);
                        }

                        if !entering {
                            st.pre_stage_return = None;
                        }

                        st.booth_fade_stage =
                            BoothFadeStage::HoldingBlackBeforeFadeIn;
                        st.booth_fade_stage_ms = now_ms;
                    } else {
                        unsafe { cam_fade_in_locked(400) };
                        st.screen_faded_by_us = false;
                        st.booth_fade_stage = BoothFadeStage::Done;

                        if entering {
                            st.pre_stage_return = None;
                            st.phase = ClubPhase::OffShift;
                        } else {
                            st.phase = ClubPhase::OnNine1NineStage;
                        }
                    }
                }
            }

            BoothFadeStage::HoldingBlackBeforeFadeIn => {
                if elapsed >= BOOTH_HOLD_RETURN_MS {
                if entering {
                    let player = local_player_ped().unwrap_or(0);

                    if player != 0
                        && is_lucia_ped(player)
                        && unsafe { has_anim_dict_loaded_locked(stage_twerk_dict_hash) }
                    {
                        let _ = unsafe {
                            task_scripted_anim_locked(
                                player,
                                stage_twerk_dict_hash,
                                stage_twerk_clip_hash,
                                -1,
                                1,
                                0,
                                0.28,
                                0.35,
                            )
                        };
                    }
                }
                    unsafe { cam_fade_in_locked(BOOTH_FADE_IN_MS) };

                    st.screen_faded_by_us = false;
                    st.booth_fade_stage = BoothFadeStage::Done;

                    if entering {
                        st.phase = ClubPhase::OnNine1NineStage;
                        tracing::info!(
                            "intimacy[club]: Lucia teleported onto NINE1NINE dance platform"
                        );
                    } else {
                        st.phase = ClubPhase::OffShift;
                        tracing::info!(
                            "intimacy[club]: Lucia returned from NINE1NINE dance platform"
                        );
                    }
                }
            }

            BoothFadeStage::Done => {}
        }
    }

    // Runs on the script thread under `RVA_NATIVES_LOCK` (including `HoldingBlackBeforeFadeIn`
    // while `InVisfVipScene` is starting up so upfront VISF Happy Endings fade in seamlessly).
    if matches!(st.phase, ClubPhase::EnteringVipBooth | ClubPhase::InVisfVipScene)
        && st.booth_fade_stage != BoothFadeStage::Done
    {
        let elapsed = now_ms.saturating_sub(st.booth_fade_stage_ms);
        match st.booth_fade_stage {
            BoothFadeStage::NeedFadeOut => {
                unsafe { cam_fade_out_locked(BOOTH_FADE_OUT_MS, true) };
                st.screen_faded_by_us = true;
                st.screen_faded_since_ms = now_ms;
                st.booth_fade_stage = BoothFadeStage::WaitingBlack;
                st.booth_fade_stage_ms = now_ms;
                tracing::info!("intimacy[club]: booth entry fade-out started ({BOOTH_FADE_OUT_MS}ms)");
            }
            BoothFadeStage::WaitingBlack => {
                let is_black = unsafe { cam_is_faded_out_locked() };
                if should_complete_fade_out_wait(is_black, elapsed) {
                    let player = local_player_ped().unwrap_or(0);
                    let cped = st.client_ped;
                    let seat_opt = st.active_vip_seat;
                    if player != 0
                        && cped != 0
                        && is_ped_live(cped)
                        && !is_ped_dead_or_dying(cped)
                        && let Some(seat) = seat_opt
                    {
                        unsafe {
                            clear_booth_seat_ambient_peds_locked(&mut st, player, cped, &seat, now_ms);
                            let _ = configure_escort_client_ped_locked(cped, false);
                            let _ = remove_ped_from_group_locked(cped);
                            let _ = clear_ped_tasks_primary_locked(player, true, true, true, true);
                            let _ = clear_ped_tasks_primary_locked(cped, true, true, true, true);
                        }
                        st.lap_nudge_pos = Vec3::ZERO;
                        st.lap_nudge_yaw = 0.0;
                        let ((lap_anchor, lap_yaw), (f_anchor, f_yaw)) =
                            compute_lap_pair_transforms(&seat, 0, Vec3::ZERO, 0.0);
                        unsafe {
                            set_entity_coords_locked(player, f_anchor, f_yaw);
                            set_entity_coords_locked(cped, lap_anchor, lap_yaw);
                        }
                        st.client_configured = true;
                        st.booth_fade_stage = BoothFadeStage::HoldingBlackBeforeFadeIn;
                        st.booth_fade_stage_ms = now_ms;

                        let booth_label = if st.active_vip_booth_label.is_empty() {
                            "VIP Booth"
                        } else {
                            st.active_vip_booth_label
                        };
                        if st.client_agreed_vip_upfront {
                            st.pending_launch_visf = Some((cped, seat));
                            tracing::info!(
                                "intimacy[club]: teleported Lucia + client={cped:#x} into '{booth_label}' anchor=({:.2},{:.2},{:.2}) floor_z={:.2} surf_z={:.2} yaw={:.2} while black -> queuing upfront VISF Happy Ending",
                                seat.anchor_pos.x,
                                seat.anchor_pos.y,
                                seat.anchor_pos.z,
                                seat.floor_z,
                                seat.surface_z,
                                seat.anchor_yaw
                            );
                        } else {
                            st.lap_move_idx = 0;
                            st.lap_strip = LapStripStage::ShiftOutfit;
                            st.lap_started_ms = now_ms;
                            undress::clear_all_locked_pos_peds();
                            undress::request_pole_lock(player, f_anchor, f_yaw);
                            undress::request_pole_lock(cped, lap_anchor, lap_yaw);
                            queue_lap_move_anim(&mut st, now_ms);
                            tracing::info!(
                                "intimacy[club]: teleported Lucia + client={cped:#x} into '{booth_label}' male=({:.2},{:.2},{:.2},yaw={:.2}) female=({:.2},{:.2},{:.2},yaw={:.2}) floor_z={:.2} while black -> starting paired 1m_1f Lap Dance",
                                lap_anchor.x,
                                lap_anchor.y,
                                lap_anchor.z,
                                lap_yaw,
                                f_anchor.x,
                                f_anchor.y,
                                f_anchor.z,
                                f_yaw,
                                seat.floor_z
                            );
                        }
                    } else {
                        tracing::warn!("intimacy[club]: booth entry aborted (player/client/seat lost) -> fading back in");
                        unsafe { cam_fade_in_locked(400) };
                        st.screen_faded_by_us = false;
                        st.booth_fade_stage = BoothFadeStage::Done;
                        st.pre_booth_return = None;
                        release_client_inner(&mut st, false, now_ms);
                        st.phase = ClubPhase::OnShiftFloor;
                    }
                }
            }
            BoothFadeStage::HoldingBlackBeforeFadeIn => {
                let (ready, min_ms, max_ms) = if st.client_agreed_vip_upfront {
                    (
                        st.phase == ClubPhase::InVisfVipScene,
                        BOOTH_HOLD_VISF_MIN_MS,
                        BOOTH_HOLD_VISF_MAX_MS,
                    )
                } else {
                    (
                        st.lap_anim_req.is_none_or(|r| r.dispatched),
                        BOOTH_HOLD_LAP_MIN_MS,
                        BOOTH_HOLD_LAP_MAX_MS,
                    )
                };
                if should_begin_fade_in(ready, elapsed, min_ms, max_ms) {
                    unsafe { cam_fade_in_locked(BOOTH_FADE_IN_MS) };
                    st.screen_faded_by_us = false;
                    st.booth_fade_stage = BoothFadeStage::Done;
                    if st.phase == ClubPhase::EnteringVipBooth {
                        st.phase = ClubPhase::LapDancing;
                        set_desired_objective(
                            &mut st,
                            Some("Enjoy the ~COLOR_MISSION_SIDE~private lap dance~s~ — or press [X/G] to offer a ~COLOR_MONEY~VIP Happy Ending~s~."),
                        );
                        undress::request_toast(
                            "PRIVATE VIP BOOTH",
                            &format!("[Y/E] Next Move  |  [X/G] VIP Happy Ending (+${})  |  [B] Finish  |  RB+Sticks: Move", CLUB_VENUES[st.venue_idx.unwrap_or(0)].upsell_bonus_usd),
                            4.5,
                        );
                    }
                    tracing::info!(
                        "intimacy[club]: booth entry fade-in started ({BOOTH_FADE_IN_MS}ms, phase={:?}, ready={ready}, hold={elapsed}ms)",
                        st.phase
                    );
                }
            }
            BoothFadeStage::Done => {}
        }
    } else if st.phase == ClubPhase::LeavingVipBooth {
        let elapsed = now_ms.saturating_sub(st.booth_fade_stage_ms);
        match st.booth_fade_stage {
            BoothFadeStage::NeedFadeOut => {
                unsafe { cam_fade_out_locked(BOOTH_FADE_OUT_MS, true) };
                st.screen_faded_by_us = true;
                st.screen_faded_since_ms = now_ms;
                st.booth_fade_stage = BoothFadeStage::WaitingBlack;
                st.booth_fade_stage_ms = now_ms;
                tracing::info!("intimacy[club]: booth exit fade-out started ({BOOTH_FADE_OUT_MS}ms)");
            }
            BoothFadeStage::WaitingBlack => {
                let is_black = unsafe { cam_is_faded_out_locked() };
                if should_complete_fade_out_wait(is_black, elapsed) {
                    if let (Some(player), Some((ret_pos, ret_yaw))) =
                        (local_player_ped(), st.pre_booth_return.take())
                    {
                        unsafe {
                            let _ = clear_ped_tasks_real_locked(player);
                            set_entity_coords_locked(player, ret_pos, ret_yaw);
                        }
                        tracing::info!(
                            "intimacy[club]: teleported Lucia back to saved floor spot ({:.2},{:.2},{:.2}) yaw={:.2} while black",
                            ret_pos.x,
                            ret_pos.y,
                            ret_pos.z,
                            ret_yaw
                        );
                    }
                    release_client_inner(&mut st, true, now_ms);
                    st.booth_fade_stage = BoothFadeStage::HoldingBlackBeforeFadeIn;
                    st.booth_fade_stage_ms = now_ms;
                }
            }
            BoothFadeStage::HoldingBlackBeforeFadeIn => {
                if elapsed >= BOOTH_HOLD_RETURN_MS {
                    unsafe { cam_fade_in_locked(BOOTH_FADE_IN_MS) };
                    st.screen_faded_by_us = false;
                    st.booth_fade_stage = BoothFadeStage::Done;
                    st.phase = ClubPhase::OnShiftFloor;
                    set_desired_objective(
                        &mut st,
                        Some("Work the ~COLOR_MISSION_SIDE~stage pole~s~ for tips or invite a patron to a ~COLOR_MISSION_SIDE~private dance~s~."),
                    );
                    undress::request_toast(
                        "BACK ON THE FLOOR",
                        "Returned to the main club floor.",
                        3.0,
                    );
                    tracing::info!("intimacy[club]: booth exit fade-in started ({BOOTH_FADE_IN_MS}ms) -> OnShiftFloor");
                }
            }
            BoothFadeStage::Done => {
                st.phase = ClubPhase::OnShiftFloor;
            }
        }
    }

    // 4) Stream & fire native `anm_paper` (`0x2F7E_8980`) flying 3D dollar-bill PTFX!
    if st.phase != ClubPhase::OffShift && unsafe { has_current_script_handler_locked() } {
        if !st.ptfx_requested {
            unsafe { request_named_ptfx_asset_locked(PTFX_ASSET_ANM_PAPER) };
            st.ptfx_requested = true;
            tracing::info!(
                "intimacy[club]: requested native PTFX asset 'anm_paper' ({:#010x}) for flying cash bills",
                PTFX_ASSET_ANM_PAPER
            );
        }
        if !st.ptfx_loaded && unsafe { has_named_ptfx_asset_loaded_locked(PTFX_ASSET_ANM_PAPER) } {
            st.ptfx_loaded = true;
            tracing::info!("intimacy[club]: native PTFX asset 'anm_paper' LOADED");
        }
        if st.ptfx_loaded && !st.pending_ptfx.is_empty() {
            let mut logged_first = st.logged_first_ptfx;
            for fx in st.pending_ptfx.drain(..) {
                let ok = unsafe {
                    spawn_ptfx_at_coord_locked(
                        PTFX_ASSET_ANM_PAPER,
                        fx.effect_hash,
                        fx.pos,
                        fx.rot_deg,
                        fx.scale,
                    )
                };
                if ok && !logged_first {
                    logged_first = true;
                    tracing::info!(
                        "intimacy[club]: spawned first native 3D cash PTFX fx={:#010x} at ({:.2},{:.2},{:.2}) yaw={:.1}deg",
                        fx.effect_hash, fx.pos.x, fx.pos.y, fx.pos.z, fx.rot_deg.z
                    );
                }
            }
            st.logged_first_ptfx = logged_first;
        } else if !st.ptfx_loaded && st.pending_ptfx.len() > 6 {
            st.pending_ptfx.clear();
        }
    }

    // 5) Stop released crowd Make-It-Rain clips cleanly
    for (ped, dh, ch) in st.pending_stop_crowd.drain(..) {
        if is_ped_live(ped) && !is_ped_dead_or_dying(ped) {
            unsafe {
                let _ = stop_anim_task_locked(ped, dh, ch, -4.0);
                let _ = clear_ped_tasks_real_locked(ped);
            }
        }
    }

    // 6) Drive real live Stage Crowd patrons (walk to stage edge -> face Lucia -> Make-It-Rain!)
    if let Some(player) = local_player_ped() {
        let ppos = entity_world_pos(player).unwrap_or(Vec3::ZERO);
        let has_script_handler = unsafe { has_current_script_handler_locked() };
        let club_floor_z = if st.active_crowd_floor_z > 0.0 {
            st.active_crowd_floor_z
        } else {
            st.club_floor_z
        };
        let active_stage_floor_z = st.active_stage_floor_z;
        for patron in &mut st.crowd {
            if !is_ped_live(patron.ped) || is_ped_dead_or_dying(patron.ped) {
                continue;
            }
            if !patron.configured {
                patron.configured = true;
                unsafe {
                    let _ = configure_escort_client_ped_locked(patron.ped, false);
                    let _ = clear_ped_tasks_real_locked(patron.ped);
                }
            }
            let cpos = entity_world_pos(patron.ped).unwrap_or(patron.slot_pos);
            let dist_slot = cpos.dist_2d(patron.slot_pos);
            let on_lower_floor = is_patron_on_lower_floor(cpos.z, active_stage_floor_z, club_floor_z);
            if !patron.arrived {
                if dist_slot <= 1.55 && on_lower_floor {
                    patron.arrived = true;
                    patron.arrived_at_ms = now_ms;
                    patron.last_cmd_ms = 0;
                    patron.next_bill_throw_ms = now_ms.saturating_add(850);
                    unsafe {
                        let _ = task_turn_ped_to_face_entity_locked(patron.ped, player, 4_000);
                    }
                    tracing::info!(
                        "intimacy[club]: crowd patron ped={:#x} arrived off-stage at ({:.2},{:.2},{:.2}) dist_slot={:.2}m (stage_z={:.2}, club_z={:.2})",
                        patron.ped, cpos.x, cpos.y, cpos.z, dist_slot, active_stage_floor_z, club_floor_z
                    );
                } else {
                    let moving = is_ped_task_active(patron.ped, TASK_ID_CONTROL_MOVEMENT);
                    if patron.last_cmd_ms == 0
                        || (!moving && now_ms.saturating_sub(patron.last_cmd_ms) >= 1_200)
                        || now_ms.saturating_sub(patron.last_cmd_ms) >= 3_500
                    {
                        patron.last_cmd_ms = now_ms;
                        let face_yaw = (-(ppos.x - patron.slot_pos.x)).atan2(ppos.y - patron.slot_pos.y);
                        unsafe {
                            let _ = task_follow_nav_mesh_to_coord_locked(
                                patron.ped,
                                patron.slot_pos,
                                1.15,
                                -1,
                                0.85,
                                face_yaw,
                            );
                        }
                    }
                }
            } else if !on_lower_floor {
                // Guard: if a patron ever got nudged up onto stage height, walk him back to his
                // off-stage floor spot before resuming Make-It-Rain.
                patron.arrived = false;
                patron.anim_playing = false;
                patron.last_cmd_ms = 0;
            } else if has_script_handler {
                // Let the patron finish turning toward Lucia (~0.65s or within 30 deg) before
                // starting his Make-It-Rain clip so he throws cash straight at the stage.
                let desired_yaw = (-(ppos.x - cpos.x)).atan2(ppos.y - cpos.y);
                let yaw_err = wrap_pi(desired_yaw - entity_yaw(patron.ped)).abs();
                let facing_ready = yaw_err <= 0.55 || now_ms.saturating_sub(patron.arrived_at_ms) >= 750;
                // Periodically cycle Make-It-Rain idle clips (throwing cash -> base -> cheering).
                if patron.anim_playing && now_ms >= patron.next_clip_swap_ms {
                    let prev = CROWD_RAIN_CLIPS[patron.clip_idx % CROWD_RAIN_CLIPS.len()];
                    unsafe {
                        let _ = stop_anim_task_locked(patron.ped, joaat32(prev.dict), joaat32(prev.clip), -4.0);
                    }
                    patron.clip_idx = (patron.clip_idx + 1) % CROWD_RAIN_CLIPS.len();
                    patron.anim_dict_requested = false;
                    patron.anim_playing = false;
                    patron.next_clip_swap_ms = now_ms.saturating_add(7_500);
                }
                if !patron.anim_playing && facing_ready {
                    let clip = CROWD_RAIN_CLIPS[patron.clip_idx % CROWD_RAIN_CLIPS.len()];
                    let dh = joaat32(clip.dict);
                    let ch = joaat32(clip.clip);
                    if !patron.anim_dict_requested {
                        if unsafe { does_anim_dict_exist_locked(dh) } {
                            unsafe { request_anim_dict_locked(dh) };
                            patron.anim_dict_requested = true;
                            patron.last_cmd_ms = now_ms;
                        } else {
                            patron.clip_idx = (patron.clip_idx + 1) % CROWD_RAIN_CLIPS.len();
                        }
                    } else if unsafe { has_anim_dict_loaded_locked(dh) } {
                        if unsafe { get_anim_clip_locked(dh, ch) } != 0 {
                            let ok = unsafe {
                                task_scripted_anim_locked(patron.ped, dh, ch, -1, 1, 0, 0.28, 0.35)
                            };
                            if ok.is_some() {
                                patron.anim_playing = true;
                                tracing::info!(
                                    "intimacy[club]: crowd patron ped={:#x} playing makeitrain '{}/{}'",
                                    patron.ped, clip.dict, clip.clip
                                );
                            }
                        } else {
                            patron.clip_idx = (patron.clip_idx + 1) % CROWD_RAIN_CLIPS.len();
                            patron.anim_dict_requested = false;
                        }
                    }
                }
            }
        }
    }

    // 7) Stop previous paired lap-dance clip cleanly on both peds
    if let Some((p_ped, c_ped, dh, cf, cm)) = st.pending_stop_lap_anim.take() {
        let in_visf = st.phase == ClubPhase::InVisfVipScene;
        if is_ped_live(p_ped) {
            unsafe {
                let _ = stop_anim_task_locked(p_ped, dh, cf, -4.0);
                if !in_visf {
                    let _ = clear_ped_tasks_real_locked(p_ped);
                }
            }
        }
        if c_ped != 0 && is_ped_live(c_ped) {
            unsafe {
                let _ = stop_anim_task_locked(c_ped, dh, cm, -4.0);
                if !in_visf {
                    let _ = clear_ped_tasks_primary_locked(c_ped, true, true, true, true);
                }
            }
        }
    }

    // 8) Stream & dispatch synchronized paired `1m_1f` native VIP lap dance clips on BOTH peds!
    if let Some(mut req) = st.lap_anim_req {
        if !req.dispatched {
            let player = local_player_ped().unwrap_or(0);
            let client = st.client_ped;
            let locks_ready = (undress::is_ped_pos_locked(player) && undress::is_ped_pos_locked(client))
                || now_ms.saturating_sub(st.lap_started_ms) >= 300;
            let mut advance_next = false;

            if locks_ready && player != 0 && client != 0 && unsafe { has_current_script_handler_locked() } {
                if !req.dict_requested {
                    if !unsafe { does_anim_dict_exist_locked(req.dict_hash) } {
                        tracing::warn!(
                            "intimacy[club]: lap dance dict '{}' ({:#010x}) not found -> skipping",
                            req.dict_name,
                            req.dict_hash
                        );
                        advance_next = true;
                    } else {
                        unsafe { request_anim_dict_locked(req.dict_hash) };
                        req.dict_requested = true;
                        req.requested_ms = now_ms;
                    }
                } else if unsafe { has_anim_dict_loaded_locked(req.dict_hash) } {
                    let cf_ptr = unsafe { get_anim_clip_locked(req.dict_hash, req.clip_f_hash) };
                    let cm_ptr = unsafe { get_anim_clip_locked(req.dict_hash, req.clip_m_hash) };
                    if cf_ptr == 0 || cm_ptr == 0 {
                        tracing::warn!(
                            "intimacy[club]: paired lap clip missing in '{}' (f={cf_ptr:#x}, m={cm_ptr:#x}) -> skipping",
                            req.dict_name
                        );
                        advance_next = true;
                    } else {
                        // Detach customer from Lucia's `CPedGroup` & flush ambient navmesh tasks so
                        // follower AI never interrupts his seated `ped_01` lap-dance clip!
                        unsafe {
                            let _ = remove_ped_from_group_locked(client);
                            let _ = clear_ped_tasks_primary_locked(player, true, true, true, true);
                            let _ = clear_ped_tasks_primary_locked(client, true, true, true, true);
                        }
                        let ok_f = unsafe {
                            task_scripted_anim_locked(
                                player,
                                req.dict_hash,
                                req.clip_f_hash,
                                -1,
                                1,
                                0,
                                0.28,
                                0.35,
                            )
                        };
                        let ok_m = unsafe {
                            task_scripted_anim_locked(
                                client,
                                req.dict_hash,
                                req.clip_m_hash,
                                -1,
                                1,
                                0,
                                0.28,
                                0.35,
                            )
                        };
                        if ok_f.is_some() && ok_m.is_some() {
                            req.dispatched = true;
                            st.lap_active_anim = Some((req.dict_hash, req.clip_f_hash, req.clip_m_hash));
                            undress::request_transient_toast("LAP DANCE", req.label, 1.5);
                            tracing::info!(
                                "intimacy[club]: playing paired 1m_1f clip '{}' ({})",
                                req.label,
                                req.dict_name
                            );
                        }
                    }
                } else if now_ms.saturating_sub(req.requested_ms) >= 2_500 {
                    tracing::warn!("intimacy[club]: timed out streaming '{}' -> skipping", req.dict_name);
                    advance_next = true;
                }
            }

            if advance_next {
                let rem = req.attempts_remaining.saturating_sub(1);
                if rem > 0 {
                    st.lap_move_idx = (st.lap_move_idx + 1) % LAP_DANCE_MOVES.len();
                    let mv = LAP_DANCE_MOVES[st.lap_move_idx];
                    if let Some(seat) = st.active_vip_seat {
                        let ((m_pos, m_yaw), (f_pos, f_yaw)) = compute_lap_pair_transforms(
                            &seat,
                            st.lap_move_idx,
                            st.lap_nudge_pos,
                            st.lap_nudge_yaw,
                        );
                        if client != 0 {
                            undress::request_pole_move(client, m_pos, m_yaw);
                        }
                        if player != 0 {
                            undress::request_pole_move(player, f_pos, f_yaw);
                        }
                    }
                    st.lap_anim_req = Some(PairedAnimReq {
                        dict_hash: joaat32(mv.dict),
                        clip_f_hash: joaat32(mv.clip_female),
                        clip_m_hash: joaat32(mv.clip_male),
                        label: mv.label,
                        dict_name: mv.dict,
                        requested_ms: now_ms,
                        dict_requested: false,
                        dispatched: false,
                        attempts_remaining: rem,
                    });
                } else {
                    st.lap_anim_req = None;
                }
            } else {
                st.lap_anim_req = Some(req);
            }
        }
    }

    // 9) Keep patron facing Lucia while the private dance offer modal is open
    if st.phase == ClubPhase::OfferModal {
        let cped = st.client_ped;
        if cped != 0 && is_ped_live(cped) && !is_ped_dead_or_dying(cped) {
            if !st.client_configured {
                st.client_configured = true;
                unsafe {
                    let _ = configure_escort_client_ped_locked(cped, false);
                    let _ = clear_ped_tasks_real_locked(cped);
                }
            }
            if let Some(player) = local_player_ped() {
                let facing = unsafe { is_script_task_active_locked(cped, TASK_ID_TURN_TO_FACE_ENTITY) };
                if st.last_client_cmd_ms == 0
                    || (!facing && now_ms.saturating_sub(st.last_client_cmd_ms) >= 1_500)
                {
                    st.last_client_cmd_ms = now_ms;
                    unsafe {
                        let _ = task_turn_ped_to_face_entity_locked(cped, player, 20_000);
                    }
                }
            }
        }
    }

    // 10) Dismiss released VIP customers cleanly back to ambient wander
    for ped in st.pending_dismiss_clients.drain(..) {
        if ped != 0 && is_ped_live(ped) && !is_ped_dead_or_dying(ped) {
            unsafe {
                let _ = remove_ped_from_group_locked(ped);
                let _ = clear_ped_tasks_real_locked(ped);
                task_wander_standard_locked(ped, DEFAULT_NAVMESH_FINAL_HEADING, 0);
            }
        }
    }

    // 11) Credit real persisted Green Wallet cash payouts (`CInventory::AddItemAutoResolve`)
    if let Some(payout) = st.pending_payouts.pop() {
        let res = unsafe { add_player_cash_locked(payout.amount_usd) };
        play_text_alert_sound();
        if let Some(r) = res {
            st.pending_cash_verify = Some(PendingCashVerify {
                before: r.before,
                added_usd: payout.amount_usd,
                op_id: r.op_id,
                verify_at_ms: now_ms.saturating_add(450),
            });
            let display_bal = if r.before.is_sp_inv {
                r.after_immediate.sp_96f2.max(r.before.sp_96f2 + payout.amount_usd as i64)
            } else {
                r.after_immediate.total.max(r.before.total + payout.amount_usd as i64)
            };
            let body = if payout.is_tip {
                format!(
                    "+${} tip from the crowd! (Shift Tips: ${} | Cash: ${display_bal})",
                    payout.amount_usd, st.shift_tips_usd
                )
            } else {
                format!("Earned +${} (Cash: ${display_bal})", payout.amount_usd)
            };
            undress::request_toast(payout.toast_title, &body, 3.8);
        } else {
            tracing::warn!(
                "intimacy[club]: add_player_cash_locked(+${}) returned None",
                payout.amount_usd
            );
        }
    }

    // 12) Deferred post-commit cash verification & native HUD cash refresh (~450ms)
    if let Some(pv) = st.pending_cash_verify {
        if now_ms >= pv.verify_at_ms {
            st.pending_cash_verify = None;
            if local_player_ped().is_some_and(is_ped_live) {
                unsafe { refresh_native_hud_cash_locked() };
                if let Some(after) = unsafe { snapshot_player_cash_locked() } {
                    let d_wallet = after.sp_96f2 - pv.before.sp_96f2;
                    tracing::info!(
                        "intimacy[club-cash]: verified +${} (op_id=0x{:08X}): Wallet {} -> {} (delta={:+})",
                        pv.added_usd,
                        pv.op_id,
                        pv.before.sp_96f2,
                        after.sp_96f2,
                        d_wallet
                    );
                }
            }
        }
    }

    let still_busy = st.prompts_dirty
        || PROMPT_CLEAR_PENDING.load(Ordering::Acquire)
        || st.lap_anim_req.is_some_and(|r| !r.dispatched)
        || st.pending_stop_lap_anim.is_some()
        || !st.pending_payouts.is_empty()
        || st.pending_cash_verify.is_some()
        || !st.pending_dismiss_clients.is_empty()
        || !st.pending_stop_crowd.is_empty()
        || !st.pending_ptfx.is_empty()
        || st.pending_stage_sweep
        || !st.pending_remove_block_handles.is_empty()
        || st.pending_enable_trespass
        || st.pending_disable_trespass
        || !st.crowd.is_empty()
        || (st.phase != ClubPhase::OffShift && !st.ptfx_loaded)
        || st.phase == ClubPhase::EnteringVipBooth
        || st.phase == ClubPhase::LeavingVipBooth
        || st.phase == ClubPhase::OfferModal
        || st.screen_faded_by_us
        || st.pending_force_fade_in
        || st.booth_fade_stage != BoothFadeStage::Done;
    HAS_SCRIPT_WORK.store(still_busy, Ordering::Release);
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::furniture_catalog::FurnitureKind;

    #[test]
    fn matches_jack_of_hearts_by_verified_arch_key_and_rejects_outdoors() {
        let inside_pos = Vec3::new(-676.6, 1231.9, 2.8);
        assert_eq!(
            match_venue_by_arch_or_pos(1234, Some(JACK_OF_HEARTS_ARCH_KEY), Vec3::ZERO),
            Some(0)
        );
        // Outdoors (interior_handle == 0) must never match even at the club entrance coordinates.
        assert_eq!(
            match_venue_by_arch_or_pos(0, Some(JACK_OF_HEARTS_ARCH_KEY), inside_pos),
            None
        );
        // Missing or unrelated arch_key must never match via 48m radius fallback.
        assert_eq!(match_venue_by_arch_or_pos(42, None, inside_pos), None);
        assert_eq!(
            match_venue_by_arch_or_pos(42, Some(0x1111_2222_3333_4444), inside_pos),
            None
        );
    }

    #[test]
    fn stage_tip_scales_with_hype_crowd_and_strip_stage() {
        let low = compute_stage_tip_usd(0, 1, 0);
        let mid = compute_stage_tip_usd(60, 3, 1);
        let high = compute_stage_tip_usd(100, 4, 2);
        assert_eq!(low, 15);
        assert!(mid > low);
        assert!(high > mid);
        assert!(high <= 75);
    }

    #[test]
    fn cash_ptfx_hashes_match_verified_fxlists_row30() {
        assert_eq!(PTFX_ASSET_ANM_PAPER, joaat32("anm_paper"));
        assert_eq!(FX_CASH_THROWN, joaat32("anm_paper_cash_thrown"));
        assert_eq!(FX_CASH_FALLING, joaat32("anm_paper_cash_falling"));
        assert_eq!(FX_CASH_RAIN_VARIANTS[0], joaat32("anm_paper_cash_make_it_rain"));
        assert_eq!(FX_CASH_RAIN_VARIANTS[1], joaat32("anm_paper_cash_make_it_rain_v2"));
        assert_eq!(FX_CASH_RAIN_VARIANTS[2], joaat32("anm_paper_cash_make_it_rain_v3"));
    }

    #[test]
    fn cash_throw_rotation_aims_toward_stage_pole() {
        // Patron standing south of pole (`+Y` points straight at pole -> yaw = 0 deg)
        let r_north = compute_cash_throw_rot_deg(Vec3::new(0.0, -2.0, 1.0), Vec3::new(0.0, 0.0, 1.3));
        assert!(r_north.z.abs() < 1e-3);
        // Patron standing east of pole (`-X` points at pole -> yaw = +90 deg)
        let r_west = compute_cash_throw_rot_deg(Vec3::new(2.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 1.3));
        assert!((r_west.z - 90.0).abs() < 1e-3);
    }

    #[test]
    fn native_lap_dance_anchor_flips_yaw_and_snaps_to_floor_standing_height() {
        let seat = FurnitureTarget {
            entity: 0x1000,
            key64: 0x4FBB_13A7_13CD_10B7,
            kind: FurnitureKind::Chair,
            is_building: false,
            world_pos: Vec3::new(10.0, 20.0, 3.0),
            anchor_pos: Vec3::new(10.1, 20.2, 4.10),
            anchor_yaw: 0.25,
            surface_z: 3.48,
            floor_z: 3.00,
            dist_to_player: 1.0,
            exit_spots: None,
            car_constraint: None,
        };
        let (pos, yaw) = compute_native_lap_dance_anchor(&seat);
        assert!((pos.x - 10.1).abs() < 1e-4);
        assert!((pos.y - 20.2).abs() < 1e-4);
        assert!((pos.z - (3.00 + PED_STANDING_HALF_HEIGHT)).abs() < 1e-4);
        assert!((wrap_pi(yaw - (0.25 + PI))).abs() < 1e-4);
    }

    #[test]
    fn paired_lap_dance_and_crowd_clip_catalogs_are_complete_and_distinct() {
        assert_eq!(LAP_DANCE_MOVES.len(), 7);
        for mv in LAP_DANCE_MOVES {
            assert!(!mv.dict.is_empty());
            assert!(mv.clip_female.ends_with("ped_00"));
            assert!(mv.clip_male.ends_with("ped_01"));
            assert_ne!(joaat32(mv.clip_female), joaat32(mv.clip_male));
        }
        assert!(CROWD_RAIN_CLIPS.len() >= 4);
        for c in CROWD_RAIN_CLIPS {
            assert!(c.dict.contains("joh@makeitrain"));
            assert!(!c.clip.is_empty());
        }
    }

    #[test]
    fn stage_elevation_and_blocking_aabb_exclude_main_floor_and_second_floor() {
        // Median main-floor calculation ignores a single lower stairwell outlier (2.74m)
        let floor_z = compute_club_floor_z(3.38, &[2.74, 3.35, 3.38, 3.40, 3.37, 3.39]);
        assert!((floor_z - 3.38).abs() < 0.02);
        // Falls back to player_z when fewer than 3 male patrons are sampled
        assert!((compute_club_floor_z(3.38, &[2.74, 3.35]) - 3.38).abs() < 1e-4);

        // Main club floor patron & slight steps -> NOT on stage
        assert!(!is_elevated_stage_z(3.38, floor_z));
        assert!(!is_elevated_stage_z(3.62, floor_z));
        // Stage dancer (~0.45..0.60m elevated on Jack of Hearts stage) -> ON stage
        assert!(is_elevated_stage_z(3.82, floor_z));
        assert!(is_elevated_stage_z(3.98, floor_z));
        // Second-floor room (+3.0m) -> NOT on stage
        assert!(!is_elevated_stage_z(6.38, floor_z));

        // Lower-floor patron check accepts main-floor patrons (3.21..3.45m) and rejects stage (3.82m)
        let stage_surf = 2.86;
        assert!(is_patron_on_lower_floor(3.21, stage_surf, floor_z));
        assert!(is_patron_on_lower_floor(3.38, stage_surf, floor_z));
        assert!(is_patron_on_lower_floor(3.45, stage_surf, floor_z));
        assert!(!is_patron_on_lower_floor(3.82, stage_surf, floor_z));
        assert!(!is_patron_on_lower_floor(6.20, stage_surf, floor_z));

        // Stage blocking AABB keeps min_z strictly above main floor patrons
        let spots = vec![Vec3::new(-684.5, 1218.8, 3.85), Vec3::new(-682.0, 1219.5, 3.90)];
        let (bmin, bmax) = compute_stage_block_aabb(&spots, floor_z).unwrap();
        assert!(bmin.z >= floor_z + 0.14);
        assert!(bmax.z >= 6.2);
        assert!(bmin.x < -686.0 && bmax.x > -680.0);

        // Off-stage floor surface filter accepts lower main club floor and rejects stage deck & 2nd floor
        let main_surf = 2.41;
        assert!(is_off_stage_floor_z(2.41, stage_surf, main_surf));
        assert!(is_off_stage_floor_z(2.50, stage_surf, main_surf));
        assert!(!is_off_stage_floor_z(2.86, stage_surf, main_surf));
        assert!(!is_off_stage_floor_z(5.40, stage_surf, main_surf));

        // Per-cluster blocking containment check distinguishes main stage from backstage cluster
        let areas = vec![(0, bmin, bmax)];
        assert!(point_in_any_block_area(&areas, Vec3::new(-683.0, 1219.0, 3.90)));
        assert!(!point_in_any_block_area(&areas, Vec3::new(-699.0, 1206.0, 3.90)));
    }

    #[test]
    fn stage_volumelock_masks_do_not_overlap_trespass_suppression_bits() {
        // `CRIME_SUPPRESS_MASK_1C = 1 << 24` must stay disjoint from `CLUB_STAGE_VL_WORD1_MASK`
        assert_eq!(crate::rva::CLUB_STAGE_VL_WORD1_MASK & (1 << 24), 0);
        // Includes verified jump/climb bits 0x21, 0x22, 0x23, 0x26, 0x35 (word 1) & 0x47, 0x55 (word 2)
        for bit in [0x21u32, 0x22, 0x23, 0x26, 0x35] {
            assert_ne!(crate::rva::CLUB_STAGE_VL_WORD1_MASK & (1 << (bit - 32)), 0);
        }
        for bit in [0x47u32, 0x55] {
            assert_ne!(crate::rva::CLUB_STAGE_VL_WORD2_MASK & (1 << (bit - 64)), 0);
        }
    }

    #[test]
    fn private_vip_booth_selector_prefers_empty_second_floor_club_chair() {
        let mk = |ent: usize, key64: u64, kind: FurnitureKind, floor_z: f32, dist: f32| FurnitureTarget {
            entity: ent,
            key64,
            kind,
            is_building: false,
            world_pos: Vec3::new(0.0, dist, floor_z),
            anchor_pos: Vec3::new(0.0, dist, floor_z + 0.5),
            anchor_yaw: 0.0,
            surface_z: floor_z + 0.45,
            floor_z,
            dist_to_player: dist,
            exit_spots: None,
            car_constraint: None,
        };
        let main_ped_z = 3.38;
        let seats = vec![
            // Closer ground-floor lobby chair (tier 2)
            mk(0x100, furniture::KEY_ARM_CHAIR_01A, FurnitureKind::Chair, 2.45, 4.0),
            // 2nd-floor VIP chair with 2 ambient peds nearby (tier 0, count 2)
            mk(0x200, furniture::KEY_CLUB_CHAIR_01A, FurnitureKind::Chair, 5.80, 11.0),
            // 2nd-floor arm chair with 0 peds nearby (tier 0, count 0, non-club-01a)
            mk(0x300, furniture::KEY_ARM_CHAIR_08A, FurnitureKind::Chair, 5.80, 12.0),
            // 2nd-floor private booth club chair with 0 peds nearby (tier 0, count 0, club-01a!)
            mk(0x400, furniture::KEY_CLUB_CHAIR_01A, FurnitureKind::Chair, 5.80, 15.0),
        ];
        let counts = vec![0, 2, 0, 0];
        let best = pick_best_private_vip_booth_seat(&seats, main_ped_z, &counts).unwrap();
        assert_eq!(
            best.entity, 0x400,
            "must select empty 2nd-floor prop_am_chair_club_01a over crowded or ground-floor chairs"
        );
    }

    #[test]
    fn booth_fade_wait_and_fade_in_timing_guards() {
        // Never teleport prematurely before min black duration even if IsFadedOut flips early
        assert!(!should_complete_fade_out_wait(true, 100));
        assert!(should_complete_fade_out_wait(true, BOOTH_FADE_MIN_WAIT_MS));
        // Always advance on timeout even if IsFadedOut never reports true
        assert!(!should_complete_fade_out_wait(false, BOOTH_FADE_MIN_WAIT_MS));
        assert!(should_complete_fade_out_wait(false, BOOTH_FADE_OUT_TIMEOUT_MS));

        // Fade-in waits for min settle when ready, or max timeout as safety net
        assert!(!should_begin_fade_in(true, 100, BOOTH_HOLD_LAP_MIN_MS, BOOTH_HOLD_LAP_MAX_MS));
        assert!(should_begin_fade_in(
            true,
            BOOTH_HOLD_LAP_MIN_MS,
            BOOTH_HOLD_LAP_MIN_MS,
            BOOTH_HOLD_LAP_MAX_MS
        ));
        assert!(!should_begin_fade_in(false, BOOTH_HOLD_LAP_MIN_MS, BOOTH_HOLD_LAP_MIN_MS, BOOTH_HOLD_LAP_MAX_MS));
        assert!(should_begin_fade_in(false, BOOTH_HOLD_LAP_MAX_MS, BOOTH_HOLD_LAP_MIN_MS, BOOTH_HOLD_LAP_MAX_MS));
    }

    #[test]
    fn jack_of_hearts_verified_vip_booths_align_lap_dance_visf_and_privacy_zone() {
        assert_eq!(CLUB_VENUES[0].vip_booths.len(), 2);
        let mk_target = |spec: &ClubVipBoothSpec, dist: f32| {
            let (_out, anchor_pos, anchor_yaw) = furniture::compute_verified_club_booth_anchor(
                spec.seat_pos,
                spec.floor_z,
                spec.surface_z,
                spec.heading_rad,
            );
            FurnitureTarget {
                entity: 0,
                key64: 0,
                kind: FurnitureKind::Couch,
                is_building: true,
                world_pos: spec.seat_pos,
                anchor_pos,
                anchor_yaw,
                surface_z: spec.surface_z,
                floor_z: spec.floor_z,
                dist_to_player: dist,
                exit_spots: None,
                car_constraint: None,
            }
        };

        let b1_spec = &JACK_OF_HEARTS_VIP_BOOTHS[0];
        let b2_spec = &JACK_OF_HEARTS_VIP_BOOTHS[1];
        let b1 = mk_target(b1_spec, 18.0);
        let b2 = mk_target(b2_spec, 22.0);

        // Native paired 1m_1f lap dance yaw must recover the exact outward scenario heading!
        let (lap1_pos, lap1_yaw) = compute_native_lap_dance_anchor(&b1);
        assert!((wrap_pi(lap1_yaw - b1_spec.heading_rad)).abs() < 1e-4);
        assert!((lap1_pos.z - (5.62 + PED_STANDING_HALF_HEIGHT)).abs() < 1e-4);

        let (_lap2_pos, lap2_yaw) = compute_native_lap_dance_anchor(&b2);
        assert!((wrap_pi(lap2_yaw - b2_spec.heading_rad)).abs() < 1e-4);

        // Booth #1 privacy clearing circle covers all three verified U-shaped banquette sides
        // without overlapping Booth #2!
        let c1 = booth_clear_center_from_seat(&b1);
        let c2 = booth_clear_center_from_seat(&b2);
        assert!(c1.dist_2d(b1_spec.seat_pos) <= VIP_BOOTH_PRIVACY_RADIUS_M);
        assert!(c1.dist_2d(Vec3::new(-675.96, 1225.51, 6.12)) <= VIP_BOOTH_PRIVACY_RADIUS_M);
        assert!(c1.dist_2d(Vec3::new(-680.65, 1227.73, 6.12)) <= VIP_BOOTH_PRIVACY_RADIUS_M);
        assert!(c1.dist_2d(c2) > 6.0, "Booth #1 and Booth #2 centers must be disjoint");

        // Quiet-booth selector picks empty Booth #2 over occupied Booth #1
        let cands = [(b1_spec.label, b1), (b2_spec.label, b2)];
        let (lbl, _) = pick_best_venue_vip_booth(&cands, &[3, 0]).unwrap();
        assert_eq!(lbl, "2F VIP Booth #2");
        // Tie-breaker picks closer Booth #1 when both are empty
        let (lbl_tie, _) = pick_best_venue_vip_booth(&cands, &[0, 0]).unwrap();
        assert_eq!(lbl_tie, "2F VIP Booth #1");
    }

    #[test]
    fn jack_of_hearts_stage_zones_clear_both_stages_without_touching_floor_patrons() {
        let joh = &CLUB_VENUES[0];
        assert_eq!(joh.main_floor_ped_z, Some(3.38));

        // Main stage dancers (3.74..3.87m) & West stage dancers (3.92..3.98m) MUST clear
        // regardless of whether `club_floor_z` is 3.38, 3.56, or even an entryway 3.96!
        for club_z in [3.38f32, 3.56, 3.96] {
            assert!(is_stage_dancer_pos(joh, Vec3::new(-684.66, 1218.52, 3.85), club_z, 0));
            assert!(is_stage_dancer_pos(joh, Vec3::new(-680.12, 1213.08, 3.74), club_z, 0));
            assert!(is_stage_dancer_pos(joh, Vec3::new(-682.16, 1219.66, 3.87), club_z, 0));
            assert!(is_stage_dancer_pos(joh, Vec3::new(-701.31, 1203.71, 3.98), club_z, 0));
            assert!(is_stage_dancer_pos(joh, Vec3::new(-700.63, 1206.00, 3.92), club_z, 0));
            assert!(is_stage_dancer_pos(joh, Vec3::new(-698.74, 1208.38, 3.95), club_z, 0));
        }

        // Main-floor female patrons from live log (3.37..3.61m) & 2nd-floor NPCs (6.58m) MUST NOT clear!
        let base_z = joh.main_floor_ped_z.unwrap();
        assert!(!is_stage_dancer_pos(joh, Vec3::new(-698.55, 1200.22, 3.59), base_z, 0));
        assert!(!is_stage_dancer_pos(joh, Vec3::new(-702.49, 1202.08, 3.56), base_z, 0));
        assert!(!is_stage_dancer_pos(joh, Vec3::new(-694.81, 1204.04, 3.61), base_z, 0));
        assert!(!is_stage_dancer_pos(joh, Vec3::new(-698.04, 1197.70, 3.37), base_z, 0));
        assert!(!is_stage_dancer_pos(joh, Vec3::new(-684.06, 1231.40, 6.58), base_z, 0));

        // Local surrounding floor Z matches each stage's exact stepped floor height
        let main_floor = surrounding_floor_z_for_stage_spot(joh, Vec3::new(-684.33, 1218.41, 2.86), base_z);
        assert!((main_floor - 3.38).abs() < 1e-4);
        assert!(is_patron_on_lower_floor(3.38, 2.86, main_floor));
        assert!(!is_patron_on_lower_floor(3.82, 2.86, main_floor));

        let west_floor = surrounding_floor_z_for_stage_spot(joh, Vec3::new(-700.0, 1206.0, 3.00), base_z);
        assert!((west_floor - 3.56).abs() < 1e-4);
        assert!(is_patron_on_lower_floor(3.56, 3.00, west_floor));
        assert!(!is_patron_on_lower_floor(3.96, 3.00, west_floor));
    }

    #[test]
    fn lap_dance_female_transforms_face_and_position_correctly_relative_to_male() {
        // Male sitting at (10, 20, 6.585) facing North (+Y, yaw = 0)
        let male_pos = Vec3::new(10.0, 20.0, 6.585);
        let male_yaw = 0.0f32;

        // 0: Front Lap Dance -> Lucia stands ~0.68m in front (+Y) of male, facing him (~180 deg)
        let (f0_pos, f0_yaw) = compute_lap_female_transform(male_pos, male_yaw, &LAP_DANCE_MOVES[0]);
        assert!((f0_pos.y - 20.680).abs() < 0.01, "front lap y={}", f0_pos.y);
        assert!((wrap_pi(f0_yaw - std::f32::consts::PI)).abs() < 0.05, "front lap must face male, yaw={f0_yaw}");

        // 2: Rear Lap Grind -> Lucia stands ~0.60m in front (+Y) of male, facing away (~0 deg)
        let (f2_pos, f2_yaw) = compute_lap_female_transform(male_pos, male_yaw, &LAP_DANCE_MOVES[2]);
        assert!((f2_pos.y - 20.601).abs() < 0.01, "rear lap y={}", f2_pos.y);
        assert!(wrap_pi(f2_yaw).abs() < 0.15, "rear lap faces same direction as male, yaw={f2_yaw}");

        // 4: On-Top Straddle -> Lucia sits right on male's lap (~0.33m total 2D offset)
        let (f4_pos, _) = compute_lap_female_transform(male_pos, male_yaw, &LAP_DANCE_MOVES[4]);
        assert!(f4_pos.dist_2d(male_pos) < 0.40, "straddle dist={}", f4_pos.dist_2d(male_pos));

        // 6: VIP Hands-On Tease -> Lucia sits on lap (~0.32m 2D offset, +93 deg)
        let (f6_pos, f6_yaw) = compute_lap_female_transform(male_pos, male_yaw, &LAP_DANCE_MOVES[6]);
        assert!(f6_pos.dist_2d(male_pos) < 0.40, "hands-on dist={}", f6_pos.dist_2d(male_pos));
        assert!((wrap_pi(f6_yaw - 92.9f32.to_radians())).abs() < 0.05);

        // Rotation invariance: for any booth yaw, distance between male & female stays exact!
        for deg in [0.0f32, 42.0, -118.0, 179.0] {
            let yaw = deg.to_radians();
            for mv in LAP_DANCE_MOVES {
                let (fp, fy) = compute_lap_female_transform(male_pos, yaw, mv);
                let expected_d2 = (mv.female_right * mv.female_right + mv.female_fwd * mv.female_fwd).sqrt();
                assert!((fp.dist_2d(male_pos) - expected_d2).abs() < 1e-4, "mv={} deg={deg}", mv.label);
                assert!(
                    wrap_pi(fy - (yaw + mv.female_dyaw_deg.to_radians())).abs() < 1e-4,
                    "yaw mismatch mv={} deg={deg}",
                    mv.label
                );
            }
        }
    }

    #[test]
    fn joh_accept_requires_a_fresh_uninterrupted_hold() {
        let mut ps = ClubPatronState::new();
        ps.venue_idx = patron_venue_index(Some("Jack of Hearts"));
        let down = PatronInput { accept_pressed: true, accept_held: true };
        let held = PatronInput { accept_held: true, ..Default::default() };
        assert!(!ps.joh_accept(&down, 0));
        ps.prompt_wanted = true;
        assert!(!ps.joh_accept(&held, 1000));
        assert!(!ps.joh_accept(&down, 1100));
        assert!(!ps.joh_accept(&held, 1749));
        assert!(!ps.joh_accept(&PatronInput::default(), 1750));
        assert!(!ps.joh_accept(&held, 1900));
        assert!(!ps.joh_accept(&down, 2000));
        assert!(ps.joh_accept(&held, 2650));
        assert!(!ps.joh_accept(&held, 3400));
        ps.venue_idx = patron_venue_index(Some("Delights Cabaret"));
        assert!(!ps.joh_accept(&down, 3500));
        assert!(!ps.joh_accept(&held, 4500));
    }

    #[test]
    fn joh_offer_is_latched_until_session_reset() {
        let mut ps = ClubPatronState::new();
        ps.venue_idx = patron_venue_index(Some("Jack of Hearts"));
        assert!(patron_in_joh_vip(Vec3::new(-683.29, 1230.32, 6.65)));
        assert!(!patron_in_joh_vip(Vec3::new(-683.29, 1230.32, 3.65)));
        assert!(patron_dancer_score(1.95, None, true).is_some());
        assert!(!ps.update_offer(true, 0));
        ps.offer_window_open = true;
        assert!(ps.update_offer(false, 600));
        patron_reset_session(&mut ps);
        assert!(!ps.update_offer(false, 0));
        ps.venue_idx = patron_venue_index(Some("Delights Cabaret"));
        assert!(!ps.update_offer(false, 600));
        assert!(ps.update_offer(true, 600));
    }

    #[test]
    fn patron_happy_ending_detection_prefers_staff_dancers_and_booth_zones() {
        let joh = &CLUB_VENUES[0];
        assert_eq!(joh.upsell_bonus_usd, 250);
        assert_eq!(PATRON_HAPPY_ENDING_FREE_LABEL, "Accept FREE Happy Ending");
        assert_eq!(PATRON_TIPS_FOR_OFFER, 4);
        assert_eq!(patron_offer_price_usd(0, joh), 250);
        assert_eq!(patron_offer_price_usd(3, joh), 250);
        assert_eq!(patron_offer_price_usd(4, joh), 0);
        assert_eq!(patron_offer_price_usd(9, joh), 0);
        assert_eq!(patron_offer_label(3, joh), "Accept Happy Ending (+$250)");
        assert_eq!(patron_offer_label(3, &CLUB_VENUES[1]), "Accept Happy Ending (+$150)");
        assert_eq!(patron_offer_label(3, &CLUB_VENUES[2]), "Accept Happy Ending (+$500)");
        assert_eq!(patron_offer_label(4, joh), PATRON_HAPPY_ENDING_FREE_LABEL);
        assert!(patron_tip_counts_as_tip(1));
        assert!(patron_tip_counts_as_tip(250));
        assert!(patron_tip_counts_as_tip(500));
        assert!(!patron_tip_counts_as_tip(0));
        assert!(!patron_tip_counts_as_tip(-20));
        assert!(!patron_tip_counts_as_tip(501));
        let b1 = &joh.vip_booths[0];
        let b2 = &joh.vip_booths[1];
        let c1 = patron_booth_center(b1);
        let c2 = patron_booth_center(b2);
        assert!(c1.dist_2d(c2) > 6.0);
        assert!(patron_player_in_booth(b1, c1));
        assert!(!patron_player_in_booth(b1, c2));
        assert!(patron_player_in_booth(b1, Vec3::new(c1.x, c1.y, c1.z + 0.8)));
        assert!(!patron_player_in_booth(b1, Vec3::new(c1.x, c1.y, c1.z - 2.0)));
        assert!(patron_dancer_score(2.4, Some(0xabc), false).is_some());
        assert!(patron_dancer_score(2.4, None, false).is_none());
        assert!(patron_dancer_score(1.5, None, false).is_some());
        assert!(patron_dancer_score(0.1, Some(1), false).is_none());
        assert!(patron_dancer_score(3.5, Some(1), false).is_none());
        assert!(patron_is_encore_prompt_text("Encore"));
        assert!(patron_is_encore_prompt_text("Private Dance Encore"));
        assert!(patron_is_encore_prompt_text("[Y] ENCORE"));
        assert!(!patron_is_encore_prompt_text("Accept FREE Happy Ending"));
        assert!(!patron_is_encore_prompt_text("Flirt"));
        assert!(patron_is_strip_club_name(Some("Jack of Hearts")));
        assert!(patron_is_strip_club_name(Some("Delights Cabaret")));
        assert!(patron_is_strip_club_name(Some("Vice Strip Club")));
        assert!(patron_is_strip_club_name(Some("NINE1NINE")));
        assert!(!patron_is_strip_club_name(Some("The Vault")));
        assert!(!patron_is_strip_club_name(None));
        assert_eq!(CLUB_VENUES.len(), 3);
        for (i, name) in ["Jack of Hearts", "Delights Cabaret", "NINE1NINE"].iter().enumerate() {
            assert_eq!(patron_venue_index(Some(name)), Some(i));
            assert_eq!(patron_offer_price_usd(3, &CLUB_VENUES[i]), [250, 150, 500][i]);
            assert_eq!(patron_offer_price_usd(4, &CLUB_VENUES[i]), 0);
        }
        assert_eq!(CLUB_VENUES[1].name, "Delights Cabaret");
        assert_eq!(CLUB_VENUES[2].name, "NINE1NINE");
    }
}
