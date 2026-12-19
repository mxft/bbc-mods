//! Runtime Skeleton Pose Driver hooking `crSkeleton::Update` (`0x04DA_4DB0`).
//!
//! Verified `crSkeleton` layout (`game_scarlett_master.exe` 1.0.2.1):
//! - `[skel + 0x00]` = `pose_buf: *mut u8`
//! - `[skel + 0x08]` = `parent_mtx: *mut Mat34V` (entity world matrix)
//! - `[skel + 0x18]` = `part0: *const crSkeletonData` (`+0x28` = `0x50`-byte bone records, `+0x6C` = `u16` count)
//! - `[skel + 0x1D0]` = `part0_bone_count: i32`
//! - `[skel + 0x1D4]` = `total_bone_count: i32`
//! - `[skel + 0x1D8]` = `active_slots: i32` (`N`)
//! - `pose_buf + 0x00 .. N*0x30` = LOCAL bind-pose delta records `{ quat_delta[4], trans_delta[4], scale_delta[4] }`
//! - `pose_buf + 0x60*N + 0x30 + bone_idx*2` = `i16 remap_table[total_bone_count]`
//!
//! For each active actor (`Jason` = actor 0, `Mandy` = actor 1), we write exact local deltas for
//! every animated `SKEL_*` track in the active `.panim` stage (with smooth 0.35 s cross-fade on
//! stage changes), leave `FB_*` facial and `SEC_*` breast-physics bones untouched, lock the actor's
//! world matrix to the shared scene anchor, and then call the original `crSkeleton::Update(skel)`
//! so RAGE's own SIMD pass composes all 596/560 bones straight into GPU skinning.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::furniture::{BackPlaneProfile, CarSceneConstraint};
use crate::math::{Quat, Vec3, joaat32, pack_world_pos};
use crate::pack::{ActorClip, ContactMode, OralRole};
use crate::rva::{
    ENT_FWD_OFF, ENT_POS_OFF, ENT_RIGHT_OFF, ENT_UP_OFF, RVA_COMPUTE_BONE_OBJ, RVA_SMH_COMPUTE_BBOX,
    RVA_SMH_PACK_BBOX, base, bone_index_from_tag, entity_skeleton, is_ped_live, is_valid_ptr, rd,
};

pub static ORIG_SKEL_UPDATE: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_POSE_UPDATE: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_SMH_UPDATE_BBOX: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_SMH_BUILD_SIM_DISPATCH: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_SECMO_SYNC_NODE_FLAGS: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_SECMO_INIT_NODE_FLAGS: AtomicUsize = AtomicUsize::new(0);
pub static ORIG_EXPR_PROCESS_ALL: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static ERECT_ENABLED: AtomicBool = AtomicBool::new(true);
pub const JIGGLE_STRENGTH_MIN: i32 = 0;
pub const JIGGLE_STRENGTH_MAX: i32 = 200;
pub const JIGGLE_STRENGTH_STEP: i32 = 5;
pub const JIGGLE_STRENGTH_DEFAULT: i32 = 100;
static BREAST_JIGGLE_STRENGTH: AtomicU32 = AtomicU32::new(JIGGLE_STRENGTH_DEFAULT as u32);
static BUTT_JIGGLE_STRENGTH: AtomicU32 = AtomicU32::new(JIGGLE_STRENGTH_DEFAULT as u32);
static AUTO_SIZE_ALIGN_ENABLED: AtomicBool = AtomicBool::new(true);
/// Lock-free bone index probes captured in `set_stage` / `refresh_attached_bones` so
/// `capture_external_body_scales` reads BOTH `RIG0` (`LOD0_Body_Shapes_*`, radial `s.y/s.z`!) AND
/// post-`vi_body.dll` (`BoneSculpt`) multipliers on BOTH Actor 0 & Actor 1 right before
/// `orig_pose_update` overwrites `pose_buf` on the next frame (zero DLL coupling).
/// `[0]=MH_C_PenisBase(a0), [1]=BM_L_Butt(a1), [2]=BM_L_Thigh(a1), [3]=BM_Stomach(a1),
///  [4]=BM_L_Breast(a1), [5]=RB_L_Thigh02(a1), [6]=BM_L_Spine0(a1), [7]=SEC_L_Full_Breast(a1),
///  [8]=BM_L_Pelvis(a1), [9]=BM_L_Pectoralis(a0), [10]=BM_L_DeltoidMid(a0),
///  [11]=BM_StomachUpper(a0), [12]=BM_L_Thigh(a0)`.
static SCALE_PROBE_IDX: [AtomicI32; 13] = [
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
    AtomicI32::new(-1),
];
static LAST_WRITTEN_PENIS_SX_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_PENIS_LEN_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_PENIS_GIRTH_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_BUTT_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_HIP_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_THIGH_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_WAIST_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_BREAST_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_M_CHEST_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_M_ARM_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_M_WAIST_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static EXT_M_THIGH_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static MORPH_SEP_SMOOTH_BITS: AtomicU32 = AtomicU32::new(0);
static MORPH_SEP_WORLD_BITS: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static MORPH_LIFT_Z_BITS: AtomicU32 = AtomicU32::new(0);
static VAGINAL_ENTRY_W: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static VAGINAL_DEEP_W: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static VAGINAL_TARGET_VALID: AtomicBool = AtomicBool::new(false);
static VAGINAL_LOCK_LOG_BUDGET: AtomicU64 = AtomicU64::new(0);
static LAST_THRUST_IMPACT_MS: AtomicU64 = AtomicU64::new(0);
static LAST_THRUST_IMPACT_STRENGTH_BITS: AtomicU32 = AtomicU32::new(0);
static ACTOR_PED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static ACTOR_SKEL: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static ACTOR_HEAD_IDX: [AtomicI32; 2] = [AtomicI32::new(-1), AtomicI32::new(-1)];
static ACTOR_PELVIS_IDX: [AtomicI32; 2] = [AtomicI32::new(-1), AtomicI32::new(-1)];
const MAX_GROOMS_PER_ACTOR: usize = 32;
static ACTIVE_GROOMS: [[AtomicUsize; MAX_GROOMS_PER_ACTOR]; 2] = [
    [const { AtomicUsize::new(0) }; MAX_GROOMS_PER_ACTOR],
    [const { AtomicUsize::new(0) }; MAX_GROOMS_PER_ACTOR],
];
static RESET_GROOMS: [AtomicUsize; MAX_GROOMS_PER_ACTOR * 2] =
    [const { AtomicUsize::new(0) }; MAX_GROOMS_PER_ACTOR * 2];
static ORAL_MOUTH_OPEN_BITS: AtomicU32 = AtomicU32::new(0);
static ORAL_MOUTH_TARGET_W: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static ORAL_MOUTH_TARGET_VALID: AtomicBool = AtomicBool::new(false);
static ORAL_LOCK_LOG_BUDGET: AtomicU64 = AtomicU64::new(0);
static ORAL_VAGINA_TARGET_W: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static ORAL_VAGINA_TARGET_VALID: AtomicBool = AtomicBool::new(false);
static MALE_ORAL_TRACK_LOG_BUDGET: AtomicU64 = AtomicU64::new(0);
static ACTOR_TORSO_A_W: [[AtomicU32; 3]; 2] = [
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
];
static ACTOR_TORSO_B_W: [[AtomicU32; 3]; 2] = [
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
];
static ACTOR_HEAD_W: [[AtomicU32; 3]; 2] = [
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
];
static ACTOR_TORSO_VALID: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
/// Full anatomical partner bone snapshot published per actor for Round 3 skin-exact multi-capsule
/// arm/hand/thumb/leg clearance (torso, morphed hip sides, buttocks, tapered breasts, lateral flanks,
/// thighs, calves, feet, neck, trapezius/shoulders, head, upper arms, AND forearms).
#[derive(Clone, Copy)]
struct PartnerBodySnapshot {
    pelvis: Vec3,
    spine3: Vec3,
    neck0: Vec3,
    head: Vec3,
    butt: [Option<Vec3>; 2],
    hip_side: [Option<Vec3>; 2],
    breast_full: [Option<Vec3>; 2],
    breast_mid: [Option<Vec3>; 2],
    thigh: [Option<Vec3>; 2],
    calf: [Option<Vec3>; 2],
    foot: [Option<Vec3>; 2],
    upper_arm: [Option<Vec3>; 2],
    forearm: [Option<Vec3>; 2],
    hand: [Option<Vec3>; 2],
}
static PARTNER_BODY_SNAP: Mutex<[Option<PartnerBodySnapshot>; 2]> = Mutex::new([None, None]);
static ARM_CLEARANCE_LOG_BUDGET: AtomicU64 = AtomicU64::new(0);
static LEG_CLEARANCE_LOG_BUDGET: AtomicU64 = AtomicU64::new(0);
static SURFACE_CLEARANCE_LOG_BUDGET: AtomicU64 = AtomicU64::new(0);
static POSE_HITS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static UPDATE_HITS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static UNREMAPPED_PARENTS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_HITS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_MISMATCHES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_LOG_BUDGET: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_SIM_SUPPRESSED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_SIM_WAS_ON: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_COL_CLEARED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_SIM_LOG_BUDGET: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static SMH_SIM_RESETS: AtomicU64 = AtomicU64::new(0);
static SECMO_SUPPRESSED: AtomicU64 = AtomicU64::new(0);
static EXPR_HITS: AtomicU64 = AtomicU64::new(0);
static EXPR_DOF_MATCHES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static BLEND_ACTIVE: AtomicBool = AtomicBool::new(false);

fn track_active_groom(actor_idx: usize, groom: usize) {
    if groom == 0 || actor_idx >= 2 {
        return;
    }
    let table = &ACTIVE_GROOMS[actor_idx];
    for slot in table {
        if slot.load(Ordering::Acquire) == groom {
            return;
        }
    }
    for slot in table {
        let cur = slot.load(Ordering::Acquire);
        if cur == groom {
            return;
        }
        if cur == 0
            && slot
                .compare_exchange(0, groom, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return;
        }
    }
}

#[inline]
fn find_active_groom_actor(groom: usize) -> Option<usize> {
    if groom == 0 {
        return None;
    }
    for actor_idx in 0..2 {
        if ACTIVE_GROOMS[actor_idx]
            .iter()
            .any(|s| s.load(Ordering::Acquire) == groom)
        {
            return Some(actor_idx);
        }
    }
    None
}

fn active_groom_count(actor_idx: usize) -> usize {
    if actor_idx >= 2 {
        return 0;
    }
    ACTIVE_GROOMS[actor_idx]
        .iter()
        .filter(|s| s.load(Ordering::Acquire) != 0)
        .count()
}

fn arm_post_exit_groom_resets() {
    for table in &ACTIVE_GROOMS {
        for src in table {
            let g = src.swap(0, Ordering::AcqRel);
            if g == 0 {
                continue;
            }
            if RESET_GROOMS.iter().any(|s| s.load(Ordering::Acquire) == g) {
                continue;
            }
            for dst in &RESET_GROOMS {
                if dst
                    .compare_exchange(0, g, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break;
                }
            }
        }
    }
}

fn take_reset_groom(groom: usize) -> bool {
    if groom == 0 {
        return false;
    }
    for slot in &RESET_GROOMS {
        if slot.load(Ordering::Acquire) == groom
            && slot
                .compare_exchange(groom, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return true;
        }
    }
    false
}

fn clear_groom_tables() {
    for table in &ACTIVE_GROOMS {
        for s in table {
            s.store(0, Ordering::Release);
        }
    }
    for s in &RESET_GROOMS {
        s.store(0, Ordering::Release);
    }
}

/// Verified hand/wrist/finger/foot/toe/limb helper bones (`packs.rpf @ 0x45417010` fr1 & mr1)
/// reset cleanly to bind defaults every frame so public NPCs who were walking, holding items,
/// or wearing high heels never retain stale vanilla expression deformations on bare hands/feet.
const HELPER_RESET_BONES: &[&str] = &[
    // Feet, heels & toes (clears high-heel/footwear/locomotion expressions on stripped public NPCs)
    "EO_L_Foot", "EO_R_Foot", "EO_L_Toe", "EO_R_Toe",
    "BM_L_Foot", "BM_R_Foot", "BM_L_Metatarsals", "BM_R_Metatarsals",
    "BM_L_Sole", "BM_R_Sole", "BM_L_ToeCrease", "BM_R_ToeCrease",
    "MH_L_HeelFoot", "MH_R_HeelFoot",
    "SKEL_L_Toe10", "SKEL_L_Toe20", "SKEL_R_Toe10", "SKEL_R_Toe20",
    "MH_L_Toe", "MH_R_Toe",
    // Wrist volume & finger crease/bulge helpers (clears phone/bag/idle hand expressions)
    "MH_L_WristVolumeTop", "MH_L_WristVolumeSide", "MH_L_WristVolumeLow",
    "MH_L_WristVolumeIn", "MH_L_WristVolumeOut",
    "MH_R_WristVolumeTop", "MH_R_WristVolumeSide", "MH_R_WristVolumeLow",
    "MH_R_WristVolumeIn", "MH_R_WristVolumeOut",
    "MH_L_Finger00", "MH_L_Finger01", "MH_L_Finger01Top", "MH_L_Finger01Bulge",
    "MH_L_Finger10Bulge", "MH_L_Finger10Stretch", "MH_L_Finger10Top", "MH_L_Finger11",
    "MH_L_Finger20Bulge", "MH_L_Finger20Top", "MH_L_Finger21",
    "MH_L_Finger30Bulge", "MH_L_Finger30Top", "MH_L_Finger31",
    "MH_L_Finger40Bulge", "MH_L_Finger40Top", "MH_L_Finger41", "MH_L_HandSide",
    "MH_R_Finger00", "MH_R_Finger01", "MH_R_Finger01Top", "MH_R_Finger01Bulge",
    "MH_R_Finger10Bulge", "MH_R_Finger10Stretch", "MH_R_Finger10Top", "MH_R_Finger11",
    "MH_R_Finger20Bulge", "MH_R_Finger20Top", "MH_R_Finger21",
    "MH_R_Finger30Bulge", "MH_R_Finger30Top", "MH_R_Finger31",
    "MH_R_Finger40Bulge", "MH_R_Finger40Top", "MH_R_Finger41", "MH_R_HandSide",
];

const SKEL_HEAD_TAG: u32 = 0x34C5_3E77;
/// Verified `joaat32("SKEL_Pelvis")` (`math.rs`).
const SKEL_PELVIS_TAG: u32 = 0x8133_DE19;
/// Verified `bodygenitalsgen_fr1_008` vaginal entrance in `SKEL_Pelvis` local space (`core_restofworld.rpf @ 0xb01010`).
const FR1_VAGINA_IN_PELVIS: Vec3 = Vec3::new(0.1333, 0.0150, 0.0);
/// Posterior anal canal entry offset in `SKEL_Pelvis` local space (`ContactMode::Anal`).
const FR1_ANAL_IN_PELVIS: Vec3 = Vec3::new(0.1200, -0.0250, 0.0);
/// Verified deep pelvic canal target in `SKEL_Pelvis` local space (vaginal canal axis points from entrance -> deep).
const FR1_CANAL_DEEP_IN_PELVIS: Vec3 = Vec3::new(0.0300, -0.0100, 0.0);
const FB_JAW_TAG: u32 = 0x067C_5ECA;
const BM_CHIN_TAG: u32 = 0xFBE4_A1C8;
const BM_L_CHEEK_TAG: u32 = 0x318E_D271;
const BM_R_CHEEK_TAG: u32 = 0x9C2D_2CC4;
const FB_TONGUE01_TAG: u32 = 0x3C4C_3546;
const FB_TONGUE02_TAG: u32 = 0x2A93_91D5;
const FB_TONGUE03_TAG: u32 = 0xE8D0_0E4F;
const PART_CLASS_BODY_HAIR: u32 = 0xA228_CC57;

/// Verified female master skeleton (`packs.rpf @ 0x45417010`) breast physics bone tags.
/// Measured right-handed local axes (`+X` = UP along chest, `+Y` = OUTWARD through nipple, `+Z` = LATERAL).
const BM_L_BREAST_TAG: u32 = 0xDD55_D570;
const SEC_L_FULL_BREAST_TAG: u32 = 0xB9F6_05FE;
const SEC_L_MID_BREAST_TAG: u32 = 0x357C_CAC0;
const BM_R_BREAST_TAG: u32 = 0xEBAC_0423;
const SEC_R_FULL_BREAST_TAG: u32 = 0x9588_B38E;
const SEC_R_MID_BREAST_TAG: u32 = 0xC20A_F69B;

/// Verified female master skeleton (`packs.rpf @ 0x45417010`) buttock/glute physics bone tags.
/// Measured right-handed local axes (`+X` = DOWN, `+Y` = FORWARD so `-Y` = outward through cheek, `+Z` = RIGHT).
const BM_PELVIS_TAG: u32 = 0x4919_FB05;
const BM_PELVIS_REAR_TAG: u32 = 0x3AC8_C682;
const BM_L_BUTT_TAG: u32 = 0xB2A7_CDA2;
const MH_L_BUTT_TAG: u32 = 0x3082_960E;
const BM_R_BUTT_TAG: u32 = 0x3BCC_5A51;
const MH_R_BUTT_TAG: u32 = 0xA6CB_B422;

/// Measured `bodygenitalsgen_mr1_000_regular_ws00_full.#dr` (`core_restofworld.rpf @ 0xb23010`)
/// 6-bone penis chain: `(joaat32_hash, base_z_lift_deg, s_delta_xyz, takes_user_bend)`.
/// In `MH_C_PenisBase`'s parent (`SKEL_Pelvis`) space, `+X` = down, `+Y` = forward, `+Z` = right,
/// so positive rotation around `+Z` lifts the shaft forward and upward cleanly in the sagittal plane.
/// Because `MH_C_PenisBase -> 01 -> 02 -> 03 -> Head -> Tip` is a parent-child chain whose scales
/// multiply cumulatively in `rebuild_object_matrices_exact`, apply uniform erect length/girth scale
/// ONLY on `MH_C_PenisBase` (`[1.45, 1.15, 1.15]` -> ~15.7 cm natural erect shaft, uniform girth)
/// and keep children at `[1.0, 1.0, 1.0]` so the shaft/head never balloon cumulatively!
const PENIS_CHAIN: &[(u32, f32, [f32; 3], bool)] = &[
    (0x0D37_6C19, 52.0, [1.45, 1.15, 1.15], true),  // MH_C_PenisBase (+9 deg standing horizontal-fwd + uniform scale)
    (0xF543_6868, 20.0, [1.00, 1.00, 1.00], false), // MH_C_Penis01 (cancels -17.4 deg bind droop)
    (0x0A25_922C, 14.0, [1.00, 1.00, 1.00], false), // MH_C_Penis02 (cancels -12.7 deg bind droop)
    (0x18D0_AF82, 14.0, [1.00, 1.00, 1.00], false), // MH_C_Penis03 (cancels -19.1 deg bind droop)
    (0x1465_A28F, 4.0, [1.00, 1.00, 1.00], false),  // MH_C_PenisHead
    (0x54EE_A5B9, 0.0, [1.00, 1.00, 1.00], false),  // MH_C_PenisTip
];

#[derive(Clone, Copy)]
struct BreastBoneDef {
    bone_idx: i32,
    q_def: Quat,
    t_def: Vec3,
    s_def: Vec3,
}

#[derive(Clone, Copy)]
struct BreastSideRig {
    bm_idx: i32,
    full: BreastBoneDef,
    mid: BreastBoneDef,
}

#[derive(Clone, Copy)]
struct BreastSpringSide {
    initialized: bool,
    last_sim_frame: u64,
    prev_pos: Vec3,
    prev_vel: Vec3,
    acc_filt: Vec3,
    full_x: Vec3,
    full_v: Vec3,
    mid_x: Vec3,
    mid_v: Vec3,
}

impl BreastSpringSide {
    const fn new() -> Self {
        Self {
            initialized: false,
            last_sim_frame: 0,
            prev_pos: Vec3::ZERO,
            prev_vel: Vec3::ZERO,
            acc_filt: Vec3::ZERO,
            full_x: Vec3::ZERO,
            full_v: Vec3::ZERO,
            mid_x: Vec3::ZERO,
            mid_v: Vec3::ZERO,
        }
    }

    /// Advances the coupled 2-layer underdamped 3D spring-damper (`full` + `mid` follow-through ripple)
    /// driven by breast-local inertial acceleration (`-acc`) and posture gravity delta (`dg_local`).
    fn step(&mut self, drive_local: Vec3, dt: f32, omega_full: f32, zeta_full: f32, omega_mid: f32, zeta_mid: f32) {
        let sub_dt = (dt * 0.5).clamp(0.001, 0.025);
        let k_f = omega_full * omega_full;
        let c_f = 2.0 * zeta_full * omega_full;
        let k_m = omega_mid * omega_mid;
        let c_m = 2.0 * zeta_mid * omega_mid;

        for _ in 0..2 {
            // Primary mass (`SEC_*_Full_Breast`)
            let af = drive_local
                .sub(self.full_x.scale(k_f))
                .sub(self.full_v.scale(c_f));
            self.full_v = self.full_v.add(af.scale(sub_dt));
            self.full_x = self.full_x.add(self.full_v.scale(sub_dt));
            self.full_x = Vec3::new(
                self.full_x.x.clamp(-0.024, 0.024),
                self.full_x.y.clamp(-0.015, 0.019),
                self.full_x.z.clamp(-0.022, 0.022),
            );

            // Secondary coupled ripple (`SEC_*_Mid_Breast` lags behind `full_x`)
            let mid_drive = drive_local.scale(0.55).add(self.full_x.sub(self.mid_x).scale(k_m * 0.75));
            let am = mid_drive
                .sub(self.mid_x.scale(k_m * 0.55))
                .sub(self.mid_v.scale(c_m));
            self.mid_v = self.mid_v.add(am.scale(sub_dt));
            self.mid_x = self.mid_x.add(self.mid_v.scale(sub_dt));
            self.mid_x = Vec3::new(
                self.mid_x.x.clamp(-0.014, 0.014),
                self.mid_x.y.clamp(-0.009, 0.011),
                self.mid_x.z.clamp(-0.013, 0.013),
            );
        }
        if !self.full_x.x.is_finite() || !self.full_x.y.is_finite() || !self.full_x.z.is_finite() {
            self.full_x = Vec3::ZERO;
            self.full_v = Vec3::ZERO;
        }
        if !self.mid_x.x.is_finite() || !self.mid_x.y.is_finite() || !self.mid_x.z.is_finite() {
            self.mid_x = Vec3::ZERO;
            self.mid_v = Vec3::ZERO;
        }
    }
}

struct BreastPhysicsState {
    sides: [BreastSpringSide; 2],
}

impl BreastPhysicsState {
    const fn new() -> Self {
        Self { sides: [BreastSpringSide::new(), BreastSpringSide::new()] }
    }

    fn reset(&mut self) {
        self.sides = [BreastSpringSide::new(), BreastSpringSide::new()];
    }
}

#[derive(Clone, Copy)]
struct ButtSideRig {
    bm_idx: i32,
    mh: BreastBoneDef,
}

#[derive(Clone, Copy)]
struct ButtRig {
    sides: [Option<ButtSideRig>; 2],
    pelvis_idx: i32,
    rear: Option<BreastBoneDef>,
}

impl ButtRig {
    const fn empty() -> Self {
        Self { sides: [None, None], pelvis_idx: -1, rear: None }
    }

    fn count(&self) -> usize {
        usize::from(self.sides[0].is_some()) + usize::from(self.sides[1].is_some())
    }
}

#[derive(Clone, Copy)]
struct ButtSpringSide {
    initialized: bool,
    last_sim_frame: u64,
    prev_pos: Vec3,
    prev_vel: Vec3,
    acc_filt: Vec3,
    x: Vec3,
    v: Vec3,
}

impl ButtSpringSide {
    const fn new() -> Self {
        Self {
            initialized: false,
            last_sim_frame: 0,
            prev_pos: Vec3::ZERO,
            prev_vel: Vec3::ZERO,
            acc_filt: Vec3::ZERO,
            x: Vec3::ZERO,
            v: Vec3::ZERO,
        }
    }

    /// Advances the underdamped 3D spring-damper for one glute cheek (`MH_L/R_Butt`) with 2 substeps.
    fn step(&mut self, drive_local: Vec3, dt: f32, omega: f32, zeta: f32) {
        let sub_dt = (dt * 0.5).clamp(0.001, 0.025);
        let k = omega * omega;
        let c = 2.0 * zeta * omega;
        for _ in 0..2 {
            let a = drive_local.sub(self.x.scale(k)).sub(self.v.scale(c));
            self.v = self.v.add(a.scale(sub_dt));
            self.x = self.x.add(self.v.scale(sub_dt));
            self.x = Vec3::new(
                self.x.x.clamp(-0.024, 0.024),
                self.x.y.clamp(-0.020, 0.020),
                self.x.z.clamp(-0.020, 0.020),
            );
        }
        if !self.x.x.is_finite() || !self.x.y.is_finite() || !self.x.z.is_finite() {
            self.x = Vec3::ZERO;
            self.v = Vec3::ZERO;
        }
    }
}

/// Tracks inter-pelvis separation to detect crisp thrust bottom-out local minima for
/// elastic glute slap shockwaves even when the female torso is braced still on a bed/table.
struct ThrustImpactTracker {
    initialized: bool,
    last_sim_frame: u64,
    prev_dist: f32,
    prev_vel: f32,
    peak_approach: f32,
    last_impact_ms: u64,
}

impl ThrustImpactTracker {
    const fn new() -> Self {
        Self {
            initialized: false,
            last_sim_frame: 0,
            prev_dist: 0.0,
            prev_vel: 0.0,
            peak_approach: 0.0,
            last_impact_ms: 0,
        }
    }

    fn step(&mut self, dist: f32, dt: f32, sim_frame: u64, now_ms: u64) -> Option<f32> {
        if !dist.is_finite() || !(0.05..=0.85).contains(&dist) {
            return None;
        }
        if !self.initialized {
            self.initialized = true;
            self.last_sim_frame = sim_frame;
            self.prev_dist = dist;
            self.prev_vel = 0.0;
            self.peak_approach = 0.0;
            return None;
        }
        if self.last_sim_frame == sim_frame {
            return None;
        }
        self.last_sim_frame = sim_frame;
        let dd = dist - self.prev_dist;
        self.prev_dist = dist;
        if dd.abs() > 0.25 {
            self.prev_vel = 0.0;
            self.peak_approach = 0.0;
            return None;
        }
        let vel = dd / dt.max(0.004);
        let smooth_v = self.prev_vel * 0.45 + vel * 0.55;
        let mut fired = None;
        if smooth_v < -0.04 {
            self.peak_approach = self.peak_approach.max(-smooth_v);
        } else if self.prev_vel < -0.025 && smooth_v >= -0.015 && self.peak_approach > 0.09 {
            if now_ms.saturating_sub(self.last_impact_ms) >= 260 {
                self.last_impact_ms = now_ms;
                let strength = ((self.peak_approach - 0.07) / 0.45).clamp(0.45, 1.0);
                fired = Some(strength);
            }
            self.peak_approach = 0.0;
        }
        self.prev_vel = smooth_v;
        fired
    }
}

struct ButtPhysicsState {
    sides: [ButtSpringSide; 2],
    thrust: ThrustImpactTracker,
}

impl ButtPhysicsState {
    const fn new() -> Self {
        Self {
            sides: [ButtSpringSide::new(), ButtSpringSide::new()],
            thrust: ThrustImpactTracker::new(),
        }
    }

    fn reset(&mut self) {
        self.sides = [ButtSpringSide::new(), ButtSpringSide::new()];
        self.thrust = ThrustImpactTracker::new();
    }
}

#[derive(Clone, Copy)]
struct ResolvedPenisBone {
    bone_idx: i32,
    lift_deg: f32,
    scale: [f32; 3],
    takes_bend: bool,
}

#[derive(Clone, Copy)]
struct ResolvedBone {
    bone_hash: u32,
    track_idx: usize,
    bone_idx: i32,
    q_def: Quat,
    t_def: Vec3,
    s_def: Vec3,
}

#[derive(Clone, Copy)]
struct ShoulderRollRig {
    upper_arm_idx: i32,
    upper_arm_q_def: Quat,
    shoulder01: Option<BreastBoneDef>, // -75% twist + deltoid relief
    shoulder02: Option<BreastBoneDef>, // -50% twist
    shoulder03: Option<BreastBoneDef>, // -25% twist
}

#[derive(Clone, Copy)]
struct ElbowHelperRig {
    forearm_idx: i32,
    forearm_q_def: Quat,
    bm_forearm: Option<BreastBoneDef>,
    elbow_upper: Option<BreastBoneDef>,
    elbow_lower: Option<BreastBoneDef>,
    elbow_crease: Option<BreastBoneDef>,
    outer_elbow: Option<BreastBoneDef>,
    inner_elbow: Option<BreastBoneDef>,
}

#[derive(Clone, Copy)]
struct ThighRollRig {
    thigh_idx: i32,
    thigh_q_def: Quat,
    thigh01: Option<BreastBoneDef>,
    thigh02: Option<BreastBoneDef>,
    thigh03: Option<BreastBoneDef>,
    hip: Option<BreastBoneDef>,
    thigh_roll: Option<BreastBoneDef>,
}

#[derive(Clone, Copy)]
struct KneeHelperRig {
    calf_idx: i32,
    calf_q_def: Quat,
    bm_calf: Option<BreastBoneDef>,
    knee: Option<BreastBoneDef>,
    knee_crease: Option<BreastBoneDef>,
    knee_rear: Option<BreastBoneDef>,
}

#[derive(Clone, Copy)]
struct WristRollRig {
    hand_idx: i32,
    hand_q_def: Quat,
    wrist03: Option<BreastBoneDef>, // 25% forearm twist
    wrist02: Option<BreastBoneDef>, // 50% forearm twist
    wrist01: Option<BreastBoneDef>, // 75% forearm twist
    mh_wrist: Option<BreastBoneDef>, // 50% wrist swing+twist
}

#[derive(Clone, Copy)]
struct FootHelperRig {
    foot_idx: i32,
    foot_q_def: Quat,
    toe0_idx: i32,
    toe0_q_def: Quat,
    bm_toe: Option<BreastBoneDef>,
    ankle_counter: Option<BreastBoneDef>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part1FacialRole {
    Jaw,
    LowerLip,
    UpperLip,
    LipCornerL,
    LipCornerR,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct Part1FacialBone {
    bone_idx: i32,
    parent_idx: i32,
    role: Part1FacialRole,
    q_def: Quat,
    t_def: Vec3,
    s_def: Vec3,
}

#[allow(dead_code)]
struct OralMouthRig {
    head_idx: i32,
    fb_jaw: Option<BreastBoneDef>,
    bm_chin: Option<BreastBoneDef>,
    bm_l_cheek: Option<BreastBoneDef>,
    bm_r_cheek: Option<BreastBoneDef>,
    tongues: Vec<BreastBoneDef>,
    part1_bones: Vec<Part1FacialBone>,
    part1_sample_names: Vec<String>,
}

#[allow(dead_code)]
impl OralMouthRig {
    fn empty() -> Self {
        Self {
            head_idx: -1,
            fb_jaw: None,
            bm_chin: None,
            bm_l_cheek: None,
            bm_r_cheek: None,
            tongues: Vec::new(),
            part1_bones: Vec::new(),
            part1_sample_names: Vec::new(),
        }
    }
}

struct LimbHelperRig {
    shoulders: [Option<ShoulderRollRig>; 2],
    elbows: [Option<ElbowHelperRig>; 2],
    thighs: [Option<ThighRollRig>; 2],
    knees: [Option<KneeHelperRig>; 2],
    wrists: [Option<WristRollRig>; 2],
    feet: [Option<FootHelperRig>; 2],
    reset_helpers: Vec<BreastBoneDef>,
}

/// Resolved `part0` torso/head/limb/surface bones used by runtime arm-vs-torso/head clearance,
/// thigh-vs-torso clearance, full-FK floor/mattress clearance, and wall/backrest plane clearance.
#[derive(Clone, Copy)]
struct ArmClearanceRig {
    pelvis_idx: i32,
    spine2_idx: i32,
    spine3_idx: i32,
    neck0_idx: i32,
    head_idx: i32,
    butt: [i32; 2],        // [L, R] -> BM_L/R_Butt
    hip_side: [i32; 2],    // [L, R] -> MH_L/R_HipSide
    breast_full: [i32; 2], // [L, R] -> SEC_L/R_Full_Breast (fallback BM_L/R_Breast)
    breast_mid: [i32; 2],  // [L, R] -> SEC_L/R_Mid_Breast
    arms: [[i32; 3]; 2],   // [L, R] -> [UpperArm, Forearm, Hand]
    finger20: [i32; 2],    // [L, R] -> SKEL_L/R_Finger20 (true hand/finger direction!)
    finger02: [i32; 2],    // [L, R] -> SKEL_L/R_Finger02 (thumb tip clearance!)
    legs: [[i32; 2]; 2],   // [L, R] -> [Thigh, Calf]
    feet: [[i32; 2]; 2],   // [L, R] -> [Foot, Toe0]
}

struct ActorPoseSlot {
    ped: usize,
    skel: usize,
    clip: ActorClip,
    resolved: Vec<ResolvedBone>,
    prev_clip: Option<ActorClip>,
    prev_resolved: Vec<ResolvedBone>,
    prev_root_offset: Vec3,
    prev_root_yaw: f32,
    penis_bones: Vec<ResolvedPenisBone>,
    breast_rig: [Option<BreastSideRig>; 2],
    butt_rig: ButtRig,
    limb_helpers: LimbHelperRig,
    oral_rig: OralMouthRig,
    /// Resolved `part0` spine/neck chain (`SKEL_Spine0..3`, `SKEL_Neck0`) used for live per-car
    /// cabin headroom adaptation so heads never clip through low coupe/sedan roofs or windshields.
    spine_chain: [i32; 5],
    arm_rig: ArmClearanceRig,
    nudge_xyz: Vec3,
    nudge_yaw: f32,
}

struct DriverState {
    base_anchor: Vec3,
    base_anchor_yaw: f32,
    scene_offset: Vec3,
    scene_yaw_offset: f32,
    anchor: Vec3,
    anchor_yaw: f32,
    /// Smoothly cross-faded vertical floor-clearance lift for lying `.panim` poses whose combined
    /// `root_offset.z + SKEL_ROOT.z` sinks below `-0.76 m` (keeps backs/butts/heads resting on top
    /// of floors/decks/beds instead of clipping underground).
    prev_stage_lift_z: f32,
    stage_lift_z: f32,
    /// Smoothly cross-faded per-stage world anchor offset driven by `car_constraint` (seating
    /// `actor0` squarely on the real car seat cushion, or placing `actor1` cleanly onto the car hood).
    prev_stage_offset: Vec3,
    stage_offset: Vec3,
    car_constraint: Option<CarSceneConstraint>,
    cabin_tuck_rad: [f32; 2],
    /// Live closed-loop vertical drop (`<= 0.0 m`) applied equally to BOTH actors in inside-car
    /// scenes whenever either actor's real `SKEL_Head` crown would still clip the roof/windshield
    /// after natural spine tuck (guarantees 0 cm head clipping on every car while preserving 100%
    /// oral/genital contact between partners and NEVER pushing backward into the leather seatback!).
    cabin_auto_dz: f32,
    cabin_tuck_log_budget: [u8; 2],
    /// Live closed-loop full-FK floor/mattress lift (`>= 0.0 m`) applied equally to BOTH actors
    /// on non-car scenes whenever real posed elbows/hands/calves/heads dip below the surface plane.
    floor_auto_dz: f32,
    /// Live closed-loop outward world push applied equally to BOTH actors when `BackPlane` is active
    /// (Wall / Couch / Chair / Bed headboard / CarSide) so heads/backs/hands never clip behind walls.
    backplane_auto_push: Vec3,
    fps: f32,
    frame_count: u32,
    looping: bool,
    time_secs: f32,
    prev_time_secs: f32,
    blend: f32, // 0..1 cross-fade from prev_clip -> clip
    blend_duration: f32,
    stage_penis_bend_deg: f32,
    penis_bend_deg: f32,
    prev_oral_mouth_open: f32,
    oral_mouth_open: f32,
    oral_role: OralRole,
    contact_mode: ContactMode,
    depth_limit_m: f32,
    last_dt_secs: f32,
    sim_frame: u64,
    breast_phys: BreastPhysicsState,
    butt_phys: ButtPhysicsState,
    actors: [Option<ActorPoseSlot>; 2],
}

impl DriverState {
    #[inline]
    fn effective_anchor(&self, sblend: f32) -> Vec3 {
        let lift_z = self.prev_stage_lift_z + (self.stage_lift_z - self.prev_stage_lift_z) * sblend;
        let stage_off = self.prev_stage_offset.lerp(self.stage_offset, sblend);
        let mut out = self.anchor.add(stage_off).add(Vec3::new(0.0, 0.0, lift_z));
        match self.car_constraint {
            Some(CarSceneConstraint::Cabin(_)) => {
                out.z += self.cabin_auto_dz;
            }
            Some(CarSceneConstraint::Hood(_)) => {}
            Some(CarSceneConstraint::BackPlane(_)) => {
                out = out.add(self.backplane_auto_push);
                out.z += self.floor_auto_dz;
            }
            None => {
                out.z += self.floor_auto_dz;
            }
        }
        out
    }
}

static DRIVER: Mutex<DriverState> = Mutex::new(DriverState {
    base_anchor: Vec3::ZERO,
    base_anchor_yaw: 0.0,
    scene_offset: Vec3::ZERO,
    scene_yaw_offset: 0.0,
    anchor: Vec3::ZERO,
    anchor_yaw: 0.0,
    prev_stage_lift_z: 0.0,
    stage_lift_z: 0.0,
    prev_stage_offset: Vec3::ZERO,
    stage_offset: Vec3::ZERO,
    car_constraint: None,
    cabin_tuck_rad: [0.0, 0.0],
    cabin_auto_dz: 0.0,
    cabin_tuck_log_budget: [0, 0],
    floor_auto_dz: 0.0,
    backplane_auto_push: Vec3::ZERO,
    fps: 30.0,
    frame_count: 1,
    looping: true,
    time_secs: 0.0,
    prev_time_secs: 0.0,
    blend: 1.0,
    blend_duration: 0.35,
    stage_penis_bend_deg: 0.0,
    penis_bend_deg: 0.0,
    prev_oral_mouth_open: 0.0,
    oral_mouth_open: 0.0,
    oral_role: OralRole::None,
    contact_mode: ContactMode::Vaginal,
    depth_limit_m: 0.145,
    last_dt_secs: 0.016,
    sim_frame: 0,
    breast_phys: BreastPhysicsState::new(),
    butt_phys: ButtPhysicsState::new(),
    actors: [None, None],
});

// --- Live body-shape base (preserves VICBBE / OBody / native `LOD0_Body_Shapes_*` morphs) ---
//
// The native body-shape expressions (`gcbreasts`, `gcbutt`, torso/muscle/hip sliders...) are
// evaluated by `crExpressions` into the ped's local pose. VISF used to overwrite the animated
// bone tracks and the `SEC_*_Breast` / `MH_*_Butt` / `BM_pelvisRear` jiggle bones with the
// skeleton's *bind* translation/scale every frame, wiping the user's preset during scenes.
// We now snapshot the live local translation & scale right after RAGE poses each actor
// (`orig PoseAndUpdateFused`) and use it as the base. If RAGE did not repopulate a bone this
// frame (live value == what VISF wrote last frame), the previous base is kept so jiggle offsets
// can never accumulate.

/// Set to `false` to restore the old bind-pose behaviour.
static PRESERVE_BODY_MORPHS: AtomicBool = AtomicBool::new(true);

#[derive(Clone, Copy)]
struct LiveBase {
    t: Vec3,
    s: Vec3,
    written: Option<[u32; 6]>,
}

struct ActorLiveBase {
    skel: usize,
    bones: std::collections::HashMap<i32, LiveBase>,
}

static LIVE_BASE: Mutex<[Option<ActorLiveBase>; 2]> = Mutex::new([None, None]);

#[inline]
fn ts_bits(t: Vec3, s: Vec3) -> [u32; 6] {
    [t.x.to_bits(), t.y.to_bits(), t.z.to_bits(), s.x.to_bits(), s.y.to_bits(), s.z.to_bits()]
}

#[inline]
fn sane_scale(s: Vec3) -> bool {
    [s.x, s.y, s.z].iter().all(|v| v.is_finite() && *v > 0.2 && *v < 5.0)
}

#[inline]
unsafe fn capture_one_live_bone(
    pose_buf: usize,
    total: i32,
    active: i32,
    remap_base: usize,
    map: &mut std::collections::HashMap<i32, LiveBase>,
    bone_idx: i32,
) {
    if bone_idx < 0 || bone_idx >= total {
        return;
    }
    let Some(slot) = (unsafe { rd::<i16>(remap_base + (bone_idx as usize) * 2) }) else {
        return;
    };
    if slot < 0 || (slot as i32) >= active {
        return;
    }
    let p = pose_buf + (slot as usize) * 0x30;
    let (Some(t_raw), Some(s_raw)) = (
        unsafe { rd::<[f32; 3]>(p + 0x10) },
        unsafe { rd::<[f32; 3]>(p + 0x20) },
    ) else {
        return;
    };
    let t = Vec3::new(t_raw[0], t_raw[1], t_raw[2]);
    let s = Vec3::new(s_raw[0], s_raw[1], s_raw[2]);
    if !(t.x.is_finite() && t.y.is_finite() && t.z.is_finite() && sane_scale(s)) {
        return;
    }
    match map.get_mut(&bone_idx) {
        // RAGE left our own write in place: keep the previous base.
        Some(e) if e.written == Some(ts_bits(t, s)) => {}
        Some(e) => {
            e.t = t;
            e.s = s;
            e.written = None;
        }
        None => {
            map.insert(bone_idx, LiveBase { t, s, written: None });
        }
    }
}

/// Snapshots the freshly posed local translation/scale of all driven & jiggle bones on `actor`
/// right after RAGE's `PoseAndUpdateFused` (zero per-frame heap allocation, single mutex lock).
unsafe fn capture_live_base_for_actor(skel: usize, actor_idx: usize, actor: &ActorPoseSlot) {
    if !PRESERVE_BODY_MORPHS.load(Ordering::Relaxed) || actor_idx >= 2 {
        return;
    }
    let (Some(pose_buf), Some(total), Some(active)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total <= 0 || active <= 0 {
        return;
    }
    let remap_base = pose_buf + (active as usize) * 0x60 + 0x30;
    let Ok(mut guard) = LIVE_BASE.lock() else { return };
    let slot = &mut guard[actor_idx];
    if slot.as_ref().map(|a| a.skel) != Some(skel) {
        *slot = Some(ActorLiveBase {
            skel,
            bones: std::collections::HashMap::with_capacity(actor.resolved.len() + 64),
        });
    }
    let Some(entry) = slot.as_mut() else { return };
    let map = &mut entry.bones;
    for rb in &actor.resolved {
        unsafe { capture_one_live_bone(pose_buf, total, active, remap_base, map, rb.bone_idx) };
    }
    // Capture ALL limb helper bones so VICBBE/OBody thigh, hip, glute, calf, shoulder, and arm
    // bone morph scales are 100% preserved when corrective roll/hinge helpers run!
    let mut cap_opt = |opt: Option<BreastBoneDef>| {
        if let Some(b) = opt {
            unsafe { capture_one_live_bone(pose_buf, total, active, remap_base, map, b.bone_idx) };
        }
    };
    for sh in actor.limb_helpers.shoulders.iter().flatten() {
        cap_opt(sh.shoulder01);
        cap_opt(sh.shoulder02);
        cap_opt(sh.shoulder03);
    }
    for el in actor.limb_helpers.elbows.iter().flatten() {
        cap_opt(el.bm_forearm);
        cap_opt(el.elbow_upper);
        cap_opt(el.elbow_lower);
        cap_opt(el.elbow_crease);
        cap_opt(el.outer_elbow);
        cap_opt(el.inner_elbow);
    }
    for th in actor.limb_helpers.thighs.iter().flatten() {
        cap_opt(th.thigh01);
        cap_opt(th.thigh02);
        cap_opt(th.thigh03);
        cap_opt(th.hip);
        cap_opt(th.thigh_roll);
    }
    for kn in actor.limb_helpers.knees.iter().flatten() {
        cap_opt(kn.bm_calf);
        cap_opt(kn.knee);
        cap_opt(kn.knee_crease);
        cap_opt(kn.knee_rear);
    }
    for wr in actor.limb_helpers.wrists.iter().flatten() {
        cap_opt(wr.wrist03);
        cap_opt(wr.wrist02);
        cap_opt(wr.wrist01);
        cap_opt(wr.mh_wrist);
    }
    for ft in actor.limb_helpers.feet.iter().flatten() {
        cap_opt(ft.bm_toe);
        cap_opt(ft.ankle_counter);
    }
    for &b in &actor.limb_helpers.reset_helpers {
        unsafe { capture_one_live_bone(pose_buf, total, active, remap_base, map, b.bone_idx) };
    }
    if actor_idx == 1 {
        for side in actor.breast_rig.iter().flatten() {
            unsafe {
                capture_one_live_bone(pose_buf, total, active, remap_base, map, side.full.bone_idx);
                capture_one_live_bone(pose_buf, total, active, remap_base, map, side.mid.bone_idx);
            }
        }
        for side in actor.butt_rig.sides.iter().flatten() {
            unsafe {
                capture_one_live_bone(pose_buf, total, active, remap_base, map, side.mh.bone_idx);
            }
        }
        if let Some(rear) = actor.butt_rig.rear {
            unsafe {
                capture_one_live_bone(pose_buf, total, active, remap_base, map, rear.bone_idx);
            }
        }
    }
}

#[inline]
fn live_base_from_map(map: Option<&std::collections::HashMap<i32, LiveBase>>, bone_idx: i32) -> Option<(Vec3, Vec3)> {
    map?.get(&bone_idx).map(|e| (e.t, e.s))
}

#[inline]
fn note_written_in_map(
    map: Option<&mut std::collections::HashMap<i32, LiveBase>>,
    bone_idx: i32,
    t: Vec3,
    s: Vec3,
) {
    if let Some(m) = map {
        if let Some(e) = m.get_mut(&bone_idx) {
            e.written = Some(ts_bits(t, s));
        }
    }
}

fn clear_live_base() {
    if let Ok(mut guard) = LIVE_BASE.lock() {
        guard[0] = None;
        guard[1] = None;
    }
}

fn read_bone_default(skel: usize, bone_idx: i32) -> (Quat, Vec3, Vec3) {
    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let bones_ptr = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x28) }.unwrap_or(0) } else { 0 };
    if bone_idx >= 0 && bone_idx < part0_count && is_valid_ptr(bones_ptr) {
        let rec = bones_ptr + (bone_idx as usize) * 0x50;
        let q = unsafe { rd::<[f32; 4]>(rec) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let t = unsafe { rd::<[f32; 3]>(rec + 0x10) }.unwrap_or([0.0, 0.0, 0.0]);
        let s = unsafe { rd::<[f32; 3]>(rec + 0x20) }.unwrap_or([1.0, 1.0, 1.0]);
        (Quat::new(q[0], q[1], q[2], q[3]).normalize(), Vec3::new(t[0], t[1], t[2]), Vec3::new(s[0], s[1], s[2]))
    } else {
        (Quat::IDENTITY, Vec3::ZERO, Vec3::ONE)
    }
}

fn resolve_breast_rig(skel: usize) -> [Option<BreastSideRig>; 2] {
    let resolve_one = |bm_tag: u32, full_tag: u32, mid_tag: u32| -> Option<BreastSideRig> {
        let bm_idx = bone_index_from_tag(skel, bm_tag)?;
        let full_idx = bone_index_from_tag(skel, full_tag)?;
        let mid_idx = bone_index_from_tag(skel, mid_tag)?;
        let (fq, ft, fs) = read_bone_default(skel, full_idx);
        let (mq, mt, ms) = read_bone_default(skel, mid_idx);
        Some(BreastSideRig {
            bm_idx,
            full: BreastBoneDef { bone_idx: full_idx, q_def: fq, t_def: ft, s_def: fs },
            mid: BreastBoneDef { bone_idx: mid_idx, q_def: mq, t_def: mt, s_def: ms },
        })
    };
    [
        resolve_one(BM_L_BREAST_TAG, SEC_L_FULL_BREAST_TAG, SEC_L_MID_BREAST_TAG),
        resolve_one(BM_R_BREAST_TAG, SEC_R_FULL_BREAST_TAG, SEC_R_MID_BREAST_TAG),
    ]
}

fn resolve_butt_rig(skel: usize) -> ButtRig {
    let resolve_one = |bm_tag: u32, mh_tag: u32| -> Option<ButtSideRig> {
        let bm_idx = bone_index_from_tag(skel, bm_tag)?;
        let mh_idx = bone_index_from_tag(skel, mh_tag)?;
        let (mq, mt, ms) = read_bone_default(skel, mh_idx);
        Some(ButtSideRig {
            bm_idx,
            mh: BreastBoneDef { bone_idx: mh_idx, q_def: mq, t_def: mt, s_def: ms },
        })
    };
    let pelvis_idx = bone_index_from_tag(skel, BM_PELVIS_TAG).unwrap_or(-1);
    let rear = bone_index_from_tag(skel, BM_PELVIS_REAR_TAG).map(|idx| {
        let (q, t, s) = read_bone_default(skel, idx);
        BreastBoneDef { bone_idx: idx, q_def: q, t_def: t, s_def: s }
    });
    ButtRig {
        sides: [resolve_one(BM_L_BUTT_TAG, MH_L_BUTT_TAG), resolve_one(BM_R_BUTT_TAG, MH_R_BUTT_TAG)],
        pelvis_idx,
        rear,
    }
}

fn clamp_jiggle_strength(percent: i32) -> u32 {
    percent.clamp(JIGGLE_STRENGTH_MIN, JIGGLE_STRENGTH_MAX) as u32
}

pub fn set_butt_jiggle_strength(percent: i32) {
    BUTT_JIGGLE_STRENGTH.store(clamp_jiggle_strength(percent), Ordering::Relaxed);
}

pub fn butt_jiggle_strength() -> i32 {
    BUTT_JIGGLE_STRENGTH.load(Ordering::Relaxed) as i32
}

fn resolve_bone_def_by_name(skel: usize, name: &str) -> Option<BreastBoneDef> {
    let bone_idx = bone_index_from_tag(skel, joaat32(name))?;
    let (q_def, t_def, s_def) = read_bone_default(skel, bone_idx);
    Some(BreastBoneDef { bone_idx, q_def, t_def, s_def })
}

fn resolve_limb_helpers(skel: usize) -> LimbHelperRig {
    let resolve_shoulder = |side: &str| -> Option<ShoulderRollRig> {
        let upper_arm_idx = bone_index_from_tag(skel, joaat32(&format!("SKEL_{side}_UpperArm")))?;
        let (upper_arm_q_def, _, _) = read_bone_default(skel, upper_arm_idx);
        Some(ShoulderRollRig {
            upper_arm_idx,
            upper_arm_q_def,
            shoulder01: resolve_bone_def_by_name(skel, &format!("RB_{side}_Shoulder01")),
            shoulder02: resolve_bone_def_by_name(skel, &format!("RB_{side}_Shoulder02")),
            shoulder03: resolve_bone_def_by_name(skel, &format!("RB_{side}_Shoulder03")),
        })
    };
    let resolve_elbow = |side: &str| -> Option<ElbowHelperRig> {
        let forearm_idx = bone_index_from_tag(skel, joaat32(&format!("SKEL_{side}_Forearm")))?;
        let (forearm_q_def, _, _) = read_bone_default(skel, forearm_idx);
        Some(ElbowHelperRig {
            forearm_idx,
            forearm_q_def,
            bm_forearm: resolve_bone_def_by_name(skel, &format!("BM_{side}_Forearm")),
            elbow_upper: resolve_bone_def_by_name(skel, &format!("MH_{side}_ElbowUpper")),
            elbow_lower: resolve_bone_def_by_name(skel, &format!("MH_{side}_ElbowLower")),
            elbow_crease: resolve_bone_def_by_name(skel, &format!("MH_{side}_ElbowCrease")),
            outer_elbow: resolve_bone_def_by_name(skel, &format!("MH_{side}_OuterElbow")),
            inner_elbow: resolve_bone_def_by_name(skel, &format!("MH_{side}_InnerElbow")),
        })
    };
    let resolve_thigh = |side: &str| -> Option<ThighRollRig> {
        let thigh_idx = bone_index_from_tag(skel, joaat32(&format!("SKEL_{side}_Thigh")))?;
        let (thigh_q_def, _, _) = read_bone_default(skel, thigh_idx);
        Some(ThighRollRig {
            thigh_idx,
            thigh_q_def,
            thigh01: resolve_bone_def_by_name(skel, &format!("RB_{side}_Thigh01")),
            thigh02: resolve_bone_def_by_name(skel, &format!("RB_{side}_Thigh02")),
            thigh03: resolve_bone_def_by_name(skel, &format!("RB_{side}_Thigh03")),
            hip: resolve_bone_def_by_name(skel, &format!("RB_{side}_Hip")),
            thigh_roll: resolve_bone_def_by_name(skel, &format!("RB_{side}_ThighRoll")),
        })
    };
    let resolve_knee = |side: &str| -> Option<KneeHelperRig> {
        let calf_idx = bone_index_from_tag(skel, joaat32(&format!("SKEL_{side}_Calf")))?;
        let (calf_q_def, _, _) = read_bone_default(skel, calf_idx);
        Some(KneeHelperRig {
            calf_idx,
            calf_q_def,
            bm_calf: resolve_bone_def_by_name(skel, &format!("BM_{side}_Calf")),
            knee: resolve_bone_def_by_name(skel, &format!("MH_{side}_Knee")),
            knee_crease: resolve_bone_def_by_name(skel, &format!("MH_{side}_KneeCrease")),
            knee_rear: resolve_bone_def_by_name(skel, &format!("MH_{side}_KneeRear")),
        })
    };
    let resolve_wrist = |side: &str| -> Option<WristRollRig> {
        let hand_idx = bone_index_from_tag(skel, joaat32(&format!("SKEL_{side}_Hand")))?;
        let (hand_q_def, _, _) = read_bone_default(skel, hand_idx);
        Some(WristRollRig {
            hand_idx,
            hand_q_def,
            wrist03: resolve_bone_def_by_name(skel, &format!("RB_{side}_Wrist03")),
            wrist02: resolve_bone_def_by_name(skel, &format!("RB_{side}_Wrist02")),
            wrist01: resolve_bone_def_by_name(skel, &format!("RB_{side}_Wrist01")),
            mh_wrist: resolve_bone_def_by_name(skel, &format!("MH_{side}_Wrist")),
        })
    };
    let resolve_foot = |side: &str| -> Option<FootHelperRig> {
        let foot_idx = bone_index_from_tag(skel, joaat32(&format!("SKEL_{side}_Foot")))?;
        let toe0_idx = bone_index_from_tag(skel, joaat32(&format!("SKEL_{side}_Toe0")))?;
        let (foot_q_def, _, _) = read_bone_default(skel, foot_idx);
        let (toe0_q_def, _, _) = read_bone_default(skel, toe0_idx);
        Some(FootHelperRig {
            foot_idx,
            foot_q_def,
            toe0_idx,
            toe0_q_def,
            bm_toe: resolve_bone_def_by_name(skel, &format!("BM_{side}_Toe")),
            ankle_counter: resolve_bone_def_by_name(skel, &format!("BM_{side}_AnkleCounter")),
        })
    };
    let mut reset_helpers = Vec::with_capacity(HELPER_RESET_BONES.len());
    for &name in HELPER_RESET_BONES {
        if let Some(def) = resolve_bone_def_by_name(skel, name) {
            reset_helpers.push(def);
        }
    }
    LimbHelperRig {
        shoulders: [resolve_shoulder("L"), resolve_shoulder("R")],
        elbows: [resolve_elbow("L"), resolve_elbow("R")],
        thighs: [resolve_thigh("L"), resolve_thigh("R")],
        knees: [resolve_knee("L"), resolve_knee("R")],
        wrists: [resolve_wrist("L"), resolve_wrist("R")],
        feet: [resolve_foot("L"), resolve_foot("R")],
        reset_helpers,
    }
}

/// Extracts the signed twist angle (radians, `-pi..+pi`) around local `+X` from a unit delta quaternion.
#[inline]
fn extract_twist_x_rad(dq: Quat) -> f32 {
    let (x, w) = if dq.w < 0.0 { (-dq.x, -dq.w) } else { (dq.x, dq.w) };
    2.0 * x.atan2(w)
}

/// Extracts the signed hinge/twist angle (radians, `-pi..+pi`) around local `+Z` from a unit delta quaternion.
#[inline]
fn extract_twist_z_rad(dq: Quat) -> f32 {
    let (z, w) = if dq.w < 0.0 { (-dq.z, -dq.w) } else { (dq.z, dq.w) };
    2.0 * z.atan2(w)
}

/// Clamps the rotation angle of a unit quaternion `q` to at most `max_rad` around its axis.
#[inline]
fn clamp_quat_angle(q: Quat, max_rad: f32) -> Quat {
    let (x, y, z, w) = if q.w < 0.0 { (-q.x, -q.y, -q.z, -q.w) } else { (q.x, q.y, q.z, q.w) };
    let vlen = (x * x + y * y + z * z).sqrt();
    if vlen < 1e-6 {
        return Quat::IDENTITY;
    }
    let half = vlen.atan2(w);
    let max_half = max_rad * 0.5;
    if half <= max_half {
        return Quat::new(x, y, z, w).normalize();
    }
    let s = max_half.sin() / vlen;
    Quat::new(x * s, y * s, z * s, max_half.cos()).normalize()
}

/// Enforces anatomical elbow hinge limits (`-0.48..+2.15 rad` around `+Z`, off-hinge `<= 20 deg`)
/// on a `SKEL_L/R_Forearm` local quaternion. Returns `(clamped_local_q, flex_z, changed)`.
#[inline]
pub(crate) fn clamp_elbow_hinge_local(q_def: Quat, q_local: Quat) -> (Quat, f32, bool) {
    let axis_z = Vec3::new(0.0, 0.0, 1.0);
    let dq = q_def.conj().mul(q_local).normalize();
    let raw_flex_z = extract_twist_z_rad(dq);
    let q_off = dq.mul(Quat::from_axis_angle(axis_z, -raw_flex_z)).normalize();
    let flex_z = raw_flex_z.clamp(-0.48, 2.15);
    let q_off_clamped = clamp_quat_angle(q_off, 0.35);
    let dq_fixed = q_off_clamped.mul(Quat::from_axis_angle(axis_z, flex_z)).normalize();
    let changed = (raw_flex_z - flex_z).abs() > 0.01 || q_off.w.abs() < 0.984;
    (q_def.mul(dq_fixed).normalize(), flex_z, changed)
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn classify_part1_facial_bone(name_lower: &str) -> Option<Part1FacialRole> {
    if name_lower.contains("eyelid") || name_lower.contains("brow") || name_lower.contains("ear") || name_lower.contains("hair") {
        return None;
    }
    if name_lower.contains("corner") || name_lower.contains("modiolus") {
        if name_lower.contains("lip") || name_lower.contains("mouth") || name_lower.contains("facial") {
            if name_lower.contains("_r_") || name_lower.contains("right") || name_lower.ends_with("_r") {
                return Some(Part1FacialRole::LipCornerR);
            }
            return Some(Part1FacialRole::LipCornerL);
        }
    }
    if name_lower.contains("lowerlip")
        || name_lower.contains("liplower")
        || name_lower.contains("lip_low")
        || name_lower.contains("lip_bot")
        || name_lower.contains("lip_d")
        || name_lower.contains("lowlip")
        || name_lower.contains("botlip")
        || name_lower.contains("mentalis")
        || name_lower.contains("chin")
    {
        return Some(Part1FacialRole::LowerLip);
    }
    if name_lower.contains("upperlip")
        || name_lower.contains("lipupper")
        || name_lower.contains("lip_up")
        || name_lower.contains("lip_top")
        || name_lower.contains("lip_u")
        || name_lower.contains("uplip")
        || name_lower.contains("toplip")
    {
        return Some(Part1FacialRole::UpperLip);
    }
    if name_lower.contains("jaw") {
        return Some(Part1FacialRole::Jaw);
    }
    None
}

/// Resolves both `part0` oral bones (`FB_Jaw`, `BM_Chin`, `BM_L/R_Cheek`, `FB_Tongue01..03`)
/// and any attached `part1+` hero-head facial bones (walking `crSkeletonData` parts per `0x1400746E0`).
fn resolve_oral_mouth_rig(skel: usize) -> OralMouthRig {
    let resolve_tag = |tag: u32| -> Option<BreastBoneDef> {
        let bone_idx = bone_index_from_tag(skel, tag)?;
        let (q_def, t_def, s_def) = read_bone_default(skel, bone_idx);
        Some(BreastBoneDef { bone_idx, q_def, t_def, s_def })
    };
    let head_idx = bone_index_from_tag(skel, SKEL_HEAD_TAG).unwrap_or(-1);
    let fb_jaw = resolve_tag(FB_JAW_TAG);
    let fb_jaw_idx = fb_jaw.map(|b| b.bone_idx).unwrap_or(-1);
    let bm_chin = resolve_tag(BM_CHIN_TAG);
    let bm_l_cheek = resolve_tag(BM_L_CHEEK_TAG);
    let bm_r_cheek = resolve_tag(BM_R_CHEEK_TAG);
    let mut tongues = Vec::new();
    for tag in [FB_TONGUE01_TAG, FB_TONGUE02_TAG, FB_TONGUE03_TAG] {
        if let Some(b) = resolve_tag(tag) {
            tongues.push(b);
        }
    }

    let mut part1_bones = Vec::new();
    let mut part1_sample_names = Vec::new();
    let num_parts = unsafe { rd::<i32>(skel + 0x14) }.unwrap_or(0).clamp(0, 16) as usize;
    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let total_bones = unsafe { rd::<i32>(skel + 0x1D4) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0) } else { 0 };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);

    let mut cum_idx = 0i32;
    for p in 0..num_parts {
        let sd = unsafe { rd::<usize>(skel + 0x18 + p * 8) }.unwrap_or(0);
        if !is_valid_ptr(sd) {
            break;
        }
        let cnt = unsafe { rd::<u16>(sd + 0x6C) }.unwrap_or(0) as i32;
        if p >= 1 && cnt > 0 {
            let bones_ptr = unsafe { rd::<usize>(sd + 0x28) }.unwrap_or(0);
            if is_valid_ptr(bones_ptr) {
                for k in 0..cnt {
                    let bone_idx = cum_idx + k;
                    if bone_idx < 0 || bone_idx >= total_bones {
                        break;
                    }
                    let rec = bones_ptr + (k as usize) * 0x50;
                    let name_ptr = unsafe { rd::<usize>(rec + 0x30) }.unwrap_or(0);
                    if !is_valid_ptr(name_ptr) {
                        continue;
                    }
                    let mut buf = [0u8; 64];
                    let mut len = 0usize;
                    while len < buf.len() {
                        let Some(ch) = (unsafe { rd::<u8>(name_ptr + len) }) else { break };
                        if ch == 0 {
                            break;
                        }
                        buf[len] = ch;
                        len += 1;
                    }
                    let Ok(raw_name) = std::str::from_utf8(&buf[..len]) else { continue };
                    let lower = raw_name.to_ascii_lowercase();
                    if part1_sample_names.len() < 28
                        && (lower.contains("jaw")
                            || lower.contains("lip")
                            || lower.contains("mouth")
                            || lower.contains("chin")
                            || lower.contains("cheek")
                            || lower.contains("facial"))
                    {
                        part1_sample_names.push(raw_name.to_owned());
                    }
                    let Some(role) = classify_part1_facial_bone(&lower) else { continue };
                    // Skip any bone that already descends from FB_Jaw (it inherits FB_Jaw's rotation automatically).
                    let mut under_jaw = false;
                    let mut cur = bone_idx;
                    for _ in 0..24 {
                        let par = unsafe { get_bone_parent(cur, part0_count, part0_parents, extra_parents) };
                        if par < 0 || par >= total_bones {
                            break;
                        }
                        if par == fb_jaw_idx {
                            under_jaw = true;
                            break;
                        }
                        cur = par;
                    }
                    if !under_jaw {
                        let parent_idx = unsafe { get_bone_parent(bone_idx, part0_count, part0_parents, extra_parents) };
                        let q_r = unsafe { rd::<[f32; 4]>(rec) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                        let t_r = unsafe { rd::<[f32; 3]>(rec + 0x10) }.unwrap_or([0.0; 3]);
                        let s_r = unsafe { rd::<[f32; 3]>(rec + 0x20) }.unwrap_or([1.0; 3]);
                        let q_def = Quat::new(q_r[0], q_r[1], q_r[2], q_r[3]).normalize();
                        let t_def = Vec3::new(t_r[0], t_r[1], t_r[2]);
                        let s_def = Vec3::new(s_r[0], s_r[1], s_r[2]);
                        part1_bones.push(Part1FacialBone { bone_idx, parent_idx, role, q_def, t_def, s_def });
                    }
                }
            }
        }
        cum_idx += cnt;
    }

    OralMouthRig {
        head_idx,
        fb_jaw,
        bm_chin,
        bm_l_cheek,
        bm_r_cheek,
        tongues,
        part1_bones,
        part1_sample_names,
    }
}

fn resolve_penis_chain(skel: usize) -> Vec<ResolvedPenisBone> {
    let mut out = Vec::with_capacity(PENIS_CHAIN.len());
    for &(hash, lift_deg, scale, takes_bend) in PENIS_CHAIN {
        if let Some(bone_idx) = bone_index_from_tag(skel, hash) {
            out.push(ResolvedPenisBone { bone_idx, lift_deg, scale, takes_bend });
        }
    }
    out
}

pub fn set_erect_enabled(on: bool) {
    ERECT_ENABLED.store(on, Ordering::Relaxed);
}

pub fn erect_enabled() -> bool {
    ERECT_ENABLED.load(Ordering::Relaxed)
}

pub fn set_breast_jiggle_strength(percent: i32) {
    BREAST_JIGGLE_STRENGTH.store(clamp_jiggle_strength(percent), Ordering::Relaxed);
}

pub fn breast_jiggle_strength() -> i32 {
    BREAST_JIGGLE_STRENGTH.load(Ordering::Relaxed) as i32
}

pub fn set_auto_size_align_enabled(on: bool) {
    AUTO_SIZE_ALIGN_ENABLED.store(on, Ordering::Relaxed);
}

pub fn auto_size_align_enabled() -> bool {
    AUTO_SIZE_ALIGN_ENABLED.load(Ordering::Relaxed)
}

/// Live external bone-scale multipliers auto-detected from `vi_body.dll` (VICBBE / OBody):
/// `(penis_len, penis_girth, butt_scale, thigh_scale, waist_scale, breast_scale)`.
pub fn live_external_scales() -> (f32, f32, f32, f32, f32, f32) {
    (
        f32::from_bits(EXT_PENIS_LEN_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_PENIS_GIRTH_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_BUTT_SCALE_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_THIGH_SCALE_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_WAIST_SCALE_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_BREAST_SCALE_BITS.load(Ordering::Relaxed)),
    )
}

/// Adjusts the live erection bend angle (`-35..+45` deg around `+Z`) on Jason's `MH_C_PenisBase`.
pub fn adjust_penis_bend(delta_deg: f32) -> f32 {
    let Ok(mut st) = DRIVER.lock() else { return 0.0 };
    st.penis_bend_deg = (st.penis_bend_deg + delta_deg).clamp(-35.0, 45.0);
    st.penis_bend_deg
}

/// Re-queries attached drawable bones (such as `MH_C_Penis*` after Jason's pants/underwear stream off).
pub fn refresh_attached_bones() {
    let Ok(mut st) = DRIVER.lock() else { return };
    if let Some(slot) = st.actors[0].as_mut() {
        if slot.penis_bones.len() < PENIS_CHAIN.len() && is_ped_live(slot.ped) {
            if let Some(skel) = entity_skeleton(slot.ped) {
                slot.skel = skel;
                ACTOR_SKEL[0].store(skel, Ordering::Release);
                let found = resolve_penis_chain(skel);
                if let Some(first_pb) = found.first() {
                    SCALE_PROBE_IDX[0].store(first_pb.bone_idx, Ordering::Release);
                }
                if found.len() > slot.penis_bones.len() {
                    tracing::info!(
                        "intimacy: resolved {}/{} male genital rig bones (MH_C_PenisBase..Tip)",
                        found.len(),
                        PENIS_CHAIN.len()
                    );
                    slot.penis_bones = found;
                }
            }
        }
    }
}

/// Logs one diagnostic line per actor with resolved track counts, multi-part skeleton totals, and penis bone status.
pub fn log_diagnostics(tag: &str) {
    let Ok(st) = DRIVER.lock() else { return };
    for (idx, opt) in st.actors.iter().enumerate() {
        let Some(slot) = opt.as_ref() else { continue };
        let part0 = unsafe { rd::<i32>(slot.skel + 0x1D0) }.unwrap_or(-1);
        let total = unsafe { rd::<i32>(slot.skel + 0x1D4) }.unwrap_or(-1);
        let active = unsafe { rd::<i32>(slot.skel + 0x1D8) }.unwrap_or(-1);
        let breast_ok = usize::from(slot.breast_rig[0].is_some()) + usize::from(slot.breast_rig[1].is_some());
        let butt_ok = slot.butt_rig.count();
        let (f0, f1) = crate::face::hit_counts();
        tracing::info!(
            "intimacy[diag] {tag} actor{idx}: ped={:#x} skel={:#x} bones=(part0={part0}, total={total}, slots={active}) tracks={}/{} helpers={} penis_bones={}/{} bend={:+.0}deg(stage={:+.0}) breast_rig={breast_ok}/2 butt_rig={butt_ok}/2 oral_rig=(jaw={},part1={}) expr=(hits={},dofs={},face={f0}/{f1}) pose_hits={} upd_hits={} unremapped={} smh_hits={} smh_mismatch={} smh_grooms={}/{} smh_sim_sup={} smh_sim_was_on={} smh_col_clr={} smh_sim_rst={} secmo_sup={} secmo_col_clr={}",
            slot.ped,
            slot.skel,
            slot.resolved.len(),
            slot.clip.tracks.len(),
            slot.limb_helpers.reset_helpers.len(),
            slot.penis_bones.len(),
            PENIS_CHAIN.len(),
            st.penis_bend_deg,
            st.stage_penis_bend_deg,
            usize::from(slot.oral_rig.fb_jaw.is_some()),
            slot.oral_rig.part1_bones.len(),
            EXPR_HITS.load(Ordering::Relaxed),
            EXPR_DOF_MATCHES[idx].load(Ordering::Relaxed),
            POSE_HITS[idx].load(Ordering::Relaxed),
            UPDATE_HITS[idx].load(Ordering::Relaxed),
            UNREMAPPED_PARENTS[idx].load(Ordering::Relaxed),
            SMH_HITS[idx].load(Ordering::Relaxed),
            SMH_MISMATCHES[idx].load(Ordering::Relaxed),
            active_groom_count(idx),
            MAX_GROOMS_PER_ACTOR,
            SMH_SIM_SUPPRESSED[idx].load(Ordering::Relaxed),
            SMH_SIM_WAS_ON[idx].load(Ordering::Relaxed),
            SMH_COL_CLEARED[idx].load(Ordering::Relaxed),
            SMH_SIM_RESETS.load(Ordering::Relaxed),
            SECMO_SUPPRESSED.load(Ordering::Relaxed),
            crate::mandy_sink::secmo_colliders_cleared_count(),
        );
        if idx == 1 && !slot.oral_rig.part1_sample_names.is_empty() {
            tracing::info!(
                "intimacy[diag] {tag} actor1 part1 facial sample ({}): {}",
                slot.oral_rig.part1_sample_names.len(),
                slot.oral_rig.part1_sample_names.join(", ")
            );
        }
    }
}

/// Resolves all track bone hashes in `clip` against `skel` once when a stage starts.
fn resolve_tracks(skel: usize, clip: &ActorClip) -> Vec<ResolvedBone> {
    let mut out = Vec::with_capacity(clip.tracks.len());
    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let bones_ptr = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x28) }.unwrap_or(0) } else { 0 };

    for (ti, tr) in clip.tracks.iter().enumerate() {
        let Some(bone_idx) = bone_index_from_tag(skel, tr.bone_hash) else { continue };
        // Read bone's bind-pose default local transform from `crSkeletonData::m_Bones[bone_idx]` (stride 0x50).
        let (q_def, t_def, s_def) = if bone_idx >= 0 && bone_idx < part0_count && is_valid_ptr(bones_ptr) {
            let rec = bones_ptr + (bone_idx as usize) * 0x50;
            let q = unsafe { rd::<[f32; 4]>(rec) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let t = unsafe { rd::<[f32; 3]>(rec + 0x10) }.unwrap_or([0.0, 0.0, 0.0]);
            let s = unsafe { rd::<[f32; 3]>(rec + 0x20) }.unwrap_or([1.0, 1.0, 1.0]);
            (Quat::new(q[0], q[1], q[2], q[3]).normalize(), Vec3::new(t[0], t[1], t[2]), Vec3::new(s[0], s[1], s[2]))
        } else {
            (Quat::IDENTITY, Vec3::ZERO, Vec3::ONE)
        };
        out.push(ResolvedBone { bone_hash: tr.bone_hash, track_idx: ti, bone_idx, q_def, t_def, s_def });
    }
    out
}

/// Computes the automatic vertical floor-clearance lift (in meters) for a paired `.panim` stage.
///
/// Standing `entity_world_pos.z` sits ~`0.96 m` above the physical floor plane. In lying positions
/// (`Missionary`, `Cowgirl`, `Prone`, `Mating Press`, `Spooning`, etc.), the bottom actor's combined
/// `root_offset.z + min(SKEL_ROOT.z)` reaches `-0.82..-0.92 m`, which leaves only `4..14 cm` above
/// the floor and buries their back, buttocks, shoulders, and head straight into the floor/deck.
/// Lifting the stage smoothly whenever `lowest_root_z < -0.76 m` keeps lying bodies resting cleanly
/// ON TOP of the physical floor/bed surface (`~20 cm` pelvis center clearance), while leaving
/// standing, kneeling, and doggystyle poses (`>= -0.76 m`) at `0.0 m` lift so feet/knees stay planted.
fn compute_stage_floor_lift_z(actor_clips: &[ActorClip]) -> f32 {
    const FLOOR_CLEARANCE_THRESHOLD_Z: f32 = -0.76;
    const MAX_FLOOR_LIFT_Z: f32 = 0.24;
    let h_root = joaat32("SKEL_ROOT");
    let mut lowest_z = 0.0f32;
    let mut found_any = false;
    for clip in actor_clips.iter().take(2) {
        if let Some(tr) = clip.tracks.iter().find(|t| t.bone_hash == h_root) {
            if let Some(trans) = tr.trans.as_ref() {
                for v in trans {
                    let eff = clip.root_offset.z + v.z;
                    if !found_any || eff < lowest_z {
                        lowest_z = eff;
                        found_any = true;
                    }
                }
            }
        }
    }
    if found_any && lowest_z < FLOOR_CLEARANCE_THRESHOLD_Z {
        (FLOOR_CLEARANCE_THRESHOLD_Z - lowest_z).clamp(0.0, MAX_FLOOR_LIFT_Z)
    } else {
        0.0
    }
}

/// Mean anchor-local `SKEL_ROOT` position across all frames of an `ActorClip`.
fn clip_mean_root_local(clip: &ActorClip) -> Vec3 {
    let h_root = joaat32("SKEL_ROOT");
    let mean_t = clip
        .tracks
        .iter()
        .find(|t| t.bone_hash == h_root)
        .and_then(|t| t.trans.as_ref())
        .filter(|v| !v.is_empty())
        .map(|v| {
            let mut sum = Vec3::ZERO;
            for p in v {
                sum = sum.add(*p);
            }
            sum.scale(1.0 / v.len() as f32)
        })
        .unwrap_or(Vec3::ZERO);
    clip.root_offset.add(mean_t.rotate_z(clip.root_yaw))
}

/// Computes the exact per-stage world anchor offset for inside-car (`CarFront` / `CarRear`) and
/// exterior hood/trunk (`CarHood` / `CarTrunk`) scenes so:
/// - **Inside car (`Cabin`):** `actor0`'s `SKEL_Pelvis` lands squarely ON the vehicle's real seated
///   cushion (`cab.seat_pelvis`) across EVERY stage (eliminating the `-0.44..-0.57 m` Z sink and
///   `-0.16..-0.64 m` XY drift), forward-reaching oral stages pull back cleanly within seatback
///   clearance, and tight low-roof cars allow at most a subtle `-0.06 m` cushion compression.
/// - **Car Hood / Trunk (`Hood`):** resting/lying/leaning stages (`a1_root.z > -0.55`) pull `actor1`
///   cleanly INWARD onto the metal hood/trunk surface and lift her hips onto `hood_z + 0.12 m`
///   (while keeping the standing partner against the bumper edge); ground-kneeling oral stages
///   (`a1_root.z <= -0.55`) step cleanly in front of the bumper on the pavement.
pub(crate) fn compute_car_stage_offset(
    anchor: Vec3,
    anchor_yaw: f32,
    actor_clips: &[ActorClip],
    constraint: CarSceneConstraint,
) -> Vec3 {
    if actor_clips.len() < 2 {
        return Vec3::ZERO;
    }
    let a0_root = clip_mean_root_local(&actor_clips[0]);
    let a1_root = clip_mean_root_local(&actor_clips[1]);

    match constraint {
        CarSceneConstraint::Cabin(cab) => {
            // 1. Place actor0's SKEL_Pelvis directly onto the vehicle's real seated cushion!
            let p0_raw_w = anchor.add(a0_root.rotate_z(anchor_yaw));
            let mut delta = cab.seat_pelvis.sub(p0_raw_w);

            // 2. Respect seatback clearance on BOTH ends:
            //    - If actor1 reaches far forward and the profile allows safe recline (`max_recline_back_m > 0`),
            //      recline within that bound (0.0 m on standard seats so actor0 never clips the leather backrest).
            //    - If actor1 sits BEHIND actor0 (`a1_fwd < -0.05`, e.g. `07_car_rear_sideways`), shift both
            //      actors cleanly FORWARD onto the bench cushion so actor1 never clips into the rear seatback!
            let rel_a1_w = a1_root.sub(a0_root).rotate_z(anchor_yaw);
            let a1_fwd = rel_a1_w.x * cab.car_fwd.x + rel_a1_w.y * cab.car_fwd.y;
            if a1_fwd > cab.max_fwd_m && cab.max_recline_back_m > 0.0 {
                let recline = (a1_fwd - cab.max_fwd_m).min(cab.max_recline_back_m);
                delta = delta.sub(cab.car_fwd.scale(recline));
            } else if a1_fwd < -0.05 {
                let push_fwd = (-a1_fwd - 0.05).min(0.28);
                delta = delta.add(cab.car_fwd.scale(push_fwd));
            }

            // 3. On low-roof coupes/sedans where an upright riding pose sits near the headliner,
            //    allow at most a subtle 6 cm cushion compression (he stays solidly ON the seat while
            //    live spine/neck tuck clears any remaining roof overshoot!).
            let a1_above_a0_z = (a1_root.z - a0_root.z).max(0.0);
            if a1_above_a0_z > 0.05 {
                if let Some(ceil_z) = cab.ceiling_at_fwd(0.0) {
                    let est_head_top = cab.seat_pelvis.z + a1_above_a0_z + 0.72;
                    let deficit = (est_head_top - ceil_z).max(0.0);
                    let max_sink = (cab.seat_pelvis.z - (cab.floor_z + 0.28)).clamp(0.0, 0.06);
                    let sink = (deficit * 0.35).clamp(0.0, max_sink);
                    delta.z -= sink;
                }
            }

            Vec3::new(
                delta.x.clamp(-1.20, 1.20),
                delta.y.clamp(-1.20, 1.20),
                delta.z.clamp(-0.65, 0.85),
            )
        }
        CarSceneConstraint::Hood(hood) => {
            let p0_raw_w = anchor.add(a0_root.rotate_z(anchor_yaw));
            let p1_raw_w = anchor.add(a1_root.rotate_z(anchor_yaw));
            let p0_out = (p0_raw_w.x - hood.contact_xy.x) * hood.outward.x
                + (p0_raw_w.y - hood.contact_xy.y) * hood.outward.y;
            let p1_out = (p1_raw_w.x - hood.contact_xy.x) * hood.outward.x
                + (p1_raw_w.y - hood.contact_xy.y) * hood.outward.y;

            if a1_root.z <= -0.55 {
                // Ground-kneeling oral (e.g. `01_table_oral`): keep her kneeling cleanly on pavement
                // 18 cm in front of the bumper instead of inside the radiator grille!
                let shift_out = (0.18 - p1_out).clamp(0.0, 0.55);
                let target_z = hood.floor_z + 0.965;
                let dz = (target_z - anchor.z).clamp(-0.35, 0.35);
                return Vec3::new(
                    hood.outward.x * shift_out,
                    hood.outward.y * shift_out,
                    dz,
                );
            }

            // Hood/trunk-top stages: pull actor1 INWARD so her hips/torso sit squarely ON the hood
            // (`p1_out <= -0.24 m`, or `-0.20 m` on shorter trunks), while ensuring standing actor0
            // stays against the front bumper (`p0_out >= -0.14 m`) instead of buried in the engine!
            let min_inward = if hood.is_trunk { -0.20 } else { -0.24 };
            let mut shift_out = 0.0f32;
            if p1_out > min_inward {
                shift_out = -(p1_out - min_inward).min(0.45);
            }
            if p0_out + shift_out < -0.14 {
                shift_out = (-0.14 - p0_out).min(0.0);
            }
            // Place actor1's pelvis (`anchor.z + dz + a1_root.z`) cleanly at `hood_z + 0.12 m`
            // (butt/back resting ON top of the metal hood), clamped so standing actor0 stays grounded.
            let target_anchor_z =
                (hood.hood_z + 0.12 - a1_root.z).clamp(hood.floor_z + 0.80, hood.floor_z + 1.28);
            let dz = (target_anchor_z - anchor.z).clamp(-0.35, 0.45);
            Vec3::new(
                hood.outward.x * shift_out,
                hood.outward.y * shift_out,
                dz,
            )
        }
        CarSceneConstraint::BackPlane(_) => Vec3::ZERO,
    }
}

/// Converts vertical head-to-headliner overshoot (`meters`) into a smooth total upper-spine + neck
/// forward/inward tuck angle (`radians`, max `58 deg` distributed across 5 vertebrae).
#[inline]
pub(crate) fn compute_headroom_tuck_rad(overshoot_m: f32) -> f32 {
    if overshoot_m <= 0.002 {
        return 0.0;
    }
    let cos_a = (1.0 - overshoot_m / 0.52).clamp(0.18, 1.0);
    cos_a.acos().clamp(0.0, 58.0f32.to_radians())
}

fn resolve_spine_chain(skel: usize) -> [i32; 5] {
    [
        bone_index_from_tag(skel, joaat32("SKEL_Spine0")).unwrap_or(-1),
        bone_index_from_tag(skel, joaat32("SKEL_Spine1")).unwrap_or(-1),
        bone_index_from_tag(skel, joaat32("SKEL_Spine2")).unwrap_or(-1),
        bone_index_from_tag(skel, joaat32("SKEL_Spine3")).unwrap_or(-1),
        bone_index_from_tag(skel, joaat32("SKEL_Neck0")).unwrap_or(-1),
    ]
}

/// Starts or switches the active stage on the Runtime Skeleton Pose Driver.
#[allow(clippy::too_many_arguments)]
pub fn set_stage(
    anchor: Vec3,
    anchor_yaw: f32,
    peds: [usize; 2],
    fps: f32,
    frame_count: u32,
    looping: bool,
    actor_clips: &[ActorClip],
    stage_penis_bend_deg: f32,
    oral_mouth_open: f32,
    oral_role: OralRole,
    contact_mode: ContactMode,
    depth_limit_m: f32,
    car_constraint: Option<CarSceneConstraint>,
    crossfade: bool,
) -> bool {
    if actor_clips.len() < 2 {
        return false;
    }
    let Some(s0) = entity_skeleton(peds[0]) else { return false };
    let Some(s1) = entity_skeleton(peds[1]) else { return false };
    let skels = [s0, s1];

    let Ok(mut st) = DRIVER.lock() else { return false };
    let prev_t = st.time_secs;
    let prev_blend = smoothstep(st.blend);
    let cur_oral = st.prev_oral_mouth_open + (st.oral_mouth_open - st.prev_oral_mouth_open) * prev_blend;
    let cur_lift_z = st.prev_stage_lift_z + (st.stage_lift_z - st.prev_stage_lift_z) * prev_blend;
    let cur_stage_off = st.prev_stage_offset.lerp(st.stage_offset, prev_blend);
    if !crossfade {
        st.base_anchor = anchor;
        st.base_anchor_yaw = anchor_yaw;
        st.scene_offset = Vec3::ZERO;
        st.scene_yaw_offset = 0.0;
        st.car_constraint = car_constraint;
        st.cabin_tuck_rad = [0.0, 0.0];
        st.cabin_auto_dz = 0.0;
        st.cabin_tuck_log_budget = [3, 3];
        st.floor_auto_dz = 0.0;
        st.backplane_auto_push = Vec3::ZERO;
    } else {
        if car_constraint.is_some() {
            st.car_constraint = car_constraint;
        }
        st.cabin_tuck_rad = [0.0, 0.0];
        st.cabin_auto_dz = 0.0;
        st.cabin_tuck_log_budget = [3, 3];
        st.floor_auto_dz = 0.0;
        st.backplane_auto_push = Vec3::ZERO;
    }
    CABIN_AUTO_DIRTY.store(false, Ordering::Release);
    st.anchor = st.base_anchor.add(st.scene_offset);
    st.anchor_yaw = st.base_anchor_yaw + st.scene_yaw_offset;

    // Inside-car and car-hood scenes own their exact surface/seat Z via `compute_car_stage_offset`
    // (never let flat-ground `compute_stage_floor_lift_z` shove inside-car actors into the roof!).
    let (new_lift_z, new_stage_off) = match st.car_constraint {
        Some(cc @ (CarSceneConstraint::Cabin(_) | CarSceneConstraint::Hood(_))) => {
            let off = compute_car_stage_offset(st.anchor, st.anchor_yaw, actor_clips, cc);
            tracing::info!(
                "intimacy[car]: stage offset=({:.3},{:.3},{:.3}) constraint={:?}",
                off.x,
                off.y,
                off.z,
                match cc {
                    CarSceneConstraint::Cabin(c) => if c.is_rear { "CarRear" } else { "CarFront" },
                    CarSceneConstraint::Hood(h) => if h.is_trunk { "CarTrunk" } else { "CarHood" },
                    CarSceneConstraint::BackPlane(_) => "BackPlane",
                }
            );
            if !crossfade {
                if let CarSceneConstraint::Cabin(c) = cc {
                    tracing::info!(
                        "intimacy[car]: cabin profile rear={} seat_pelvis=({:.2},{:.2},{:.2}) floor_z={:.2} ceil=[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}]",
                        c.is_rear,
                        c.seat_pelvis.x,
                        c.seat_pelvis.y,
                        c.seat_pelvis.z,
                        c.floor_z,
                        c.ceiling_z[0],
                        c.ceiling_z[1],
                        c.ceiling_z[2],
                        c.ceiling_z[3],
                        c.ceiling_z[4],
                        c.ceiling_z[5],
                        c.ceiling_z[6],
                    );
                }
            }
            (0.0, off)
        }
        _ => {
            let lift = compute_stage_floor_lift_z(actor_clips);
            if lift > 0.001 {
                tracing::info!("intimacy[floor]: applied stage floor-clearance lift +{lift:.3}m");
            }
            (lift, Vec3::ZERO)
        }
    };
    st.prev_stage_lift_z = if crossfade { cur_lift_z } else { new_lift_z };
    st.stage_lift_z = new_lift_z;
    st.prev_stage_offset = if crossfade { cur_stage_off } else { new_stage_off };
    st.stage_offset = new_stage_off;
    st.fps = fps;
    st.frame_count = frame_count.max(1);
    st.looping = looping;
    st.prev_time_secs = prev_t;
    st.time_secs = 0.0;
    st.stage_penis_bend_deg = stage_penis_bend_deg;
    st.prev_oral_mouth_open = if crossfade { cur_oral } else { oral_mouth_open };
    st.oral_mouth_open = oral_mouth_open;
    st.oral_role = oral_role;
    st.contact_mode = contact_mode;
    st.depth_limit_m = depth_limit_m.clamp(0.06, 0.24);
    st.blend = if crossfade { 0.0 } else { 1.0 };
    let initial_open = if crossfade { cur_oral } else { oral_mouth_open };
    ORAL_MOUTH_OPEN_BITS.store(initial_open.to_bits(), Ordering::Release);
    if oral_mouth_open > 0.005 && oral_role.female_gives_oral() {
        ORAL_LOCK_LOG_BUDGET.store(3, Ordering::Relaxed);
    } else {
        ORAL_MOUTH_TARGET_VALID.store(false, Ordering::Release);
    }
    if oral_mouth_open > 0.005 && oral_role.male_gives_oral() {
        MALE_ORAL_TRACK_LOG_BUDGET.store(3, Ordering::Relaxed);
    } else {
        ORAL_VAGINA_TARGET_VALID.store(false, Ordering::Release);
    }
    if contact_mode.is_pelvic_penetration() {
        VAGINAL_LOCK_LOG_BUDGET.store(3, Ordering::Relaxed);
    } else {
        VAGINAL_TARGET_VALID.store(false, Ordering::Release);
    }
    if !crossfade {
        st.breast_phys.reset();
        st.butt_phys.reset();
        clear_live_base();
    }

    let h_root = joaat32("SKEL_ROOT");
    let mut max_root_jump = 0.0f32;
    for i in 0..2 {
        let clip = actor_clips[i].clone();
        let (prev_clip, prev_res, prev_off, prev_yaw, nudge_xyz, nudge_yaw) =
            if let Some(old) = st.actors[i].take() {
                let cur_off = old.prev_root_offset.lerp(old.clip.root_offset, prev_blend);
                let cur_yaw = old.prev_root_yaw + (old.clip.root_yaw - old.prev_root_yaw) * prev_blend;
                if crossfade {
                    // Measure total root displacement (entity offset + SKEL_ROOT translation) so huge
                    // lying<->standing transitions (e.g. Spooning -> Standing Face-to-Face) glide
                    // gently instead of whipping strand hair at 4+ m/s.
                    let old_root_t = old
                        .clip
                        .tracks
                        .iter()
                        .find(|t| t.bone_hash == h_root)
                        .and_then(|t| t.trans.as_ref())
                        .and_then(|v| v.first().copied())
                        .unwrap_or(Vec3::ZERO);
                    let new_root_t = clip
                        .tracks
                        .iter()
                        .find(|t| t.bone_hash == h_root)
                        .and_then(|t| t.trans.as_ref())
                        .and_then(|v| v.first().copied())
                        .unwrap_or(Vec3::ZERO);
                    let d = cur_off.add(old_root_t).dist(clip.root_offset.add(new_root_t));
                    max_root_jump = max_root_jump.max(d);
                    (Some(old.clip), old.resolved, cur_off, cur_yaw, old.nudge_xyz, old.nudge_yaw)
                } else {
                    (None, Vec::new(), clip.root_offset, clip.root_yaw, old.nudge_xyz, old.nudge_yaw)
                }
            } else {
                (None, Vec::new(), clip.root_offset, clip.root_yaw, Vec3::ZERO, 0.0)
            };
        let resolved = resolve_tracks(skels[i], &clip);
        let penis_bones = if i == 0 { resolve_penis_chain(skels[i]) } else { Vec::new() };
        let breast_rig = if i == 1 { resolve_breast_rig(skels[i]) } else { [None, None] };
        let butt_rig = if i == 1 { resolve_butt_rig(skels[i]) } else { ButtRig::empty() };
        let limb_helpers = resolve_limb_helpers(skels[i]);
        let oral_rig = resolve_oral_mouth_rig(skels[i]);
        let spine_chain = resolve_spine_chain(skels[i]);
        let arm_rig = resolve_arm_clearance_rig(skels[i]);
        st.actors[i] = Some(ActorPoseSlot {
            ped: peds[i],
            skel: skels[i],
            clip,
            resolved,
            prev_clip,
            prev_resolved: prev_res,
            prev_root_offset: prev_off,
            prev_root_yaw: prev_yaw,
            penis_bones,
            breast_rig,
            butt_rig,
            limb_helpers,
            oral_rig,
            spine_chain,
            arm_rig,
            nudge_xyz,
            nudge_yaw,
        });
        ACTOR_PED[i].store(peds[i], Ordering::Release);
        ACTOR_SKEL[i].store(skels[i], Ordering::Release);
        let head_idx = bone_index_from_tag(skels[i], SKEL_HEAD_TAG).unwrap_or(-1);
        ACTOR_HEAD_IDX[i].store(head_idx, Ordering::Release);
        let pelvis_idx = bone_index_from_tag(skels[i], SKEL_PELVIS_TAG).unwrap_or(-1);
        ACTOR_PELVIS_IDX[i].store(pelvis_idx, Ordering::Release);
        if i == 0 {
            let pbase = st.actors[0]
                .as_ref()
                .and_then(|a| a.penis_bones.first())
                .map_or(-1, |pb| pb.bone_idx);
            SCALE_PROBE_IDX[0].store(pbase, Ordering::Release);
            SCALE_PROBE_IDX[9].store(bone_index_from_tag(skels[0], joaat32("BM_L_Pectoralis")).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[10].store(bone_index_from_tag(skels[0], joaat32("BM_L_DeltoidMid")).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[11].store(bone_index_from_tag(skels[0], joaat32("BM_StomachUpper")).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[12].store(bone_index_from_tag(skels[0], joaat32("BM_L_Thigh")).unwrap_or(-1), Ordering::Release);
        } else {
            SCALE_PROBE_IDX[1].store(bone_index_from_tag(skels[1], BM_L_BUTT_TAG).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[2].store(bone_index_from_tag(skels[1], joaat32("BM_L_Thigh")).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[3].store(bone_index_from_tag(skels[1], joaat32("BM_Stomach")).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[4].store(bone_index_from_tag(skels[1], BM_L_BREAST_TAG).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[5].store(bone_index_from_tag(skels[1], joaat32("RB_L_Thigh02")).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[6].store(bone_index_from_tag(skels[1], joaat32("BM_L_Spine0")).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[7].store(bone_index_from_tag(skels[1], SEC_L_FULL_BREAST_TAG).unwrap_or(-1), Ordering::Release);
            SCALE_PROBE_IDX[8].store(bone_index_from_tag(skels[1], joaat32("BM_L_Pelvis")).unwrap_or(-1), Ordering::Release);
        }
    }
    st.blend_duration = if crossfade {
        (0.35 + max_root_jump * 0.45).clamp(0.35, 0.90)
    } else {
        0.35
    };
    BLEND_ACTIVE.store(crossfade, Ordering::Release);
    ARM_CLEARANCE_LOG_BUDGET.store(4, Ordering::Relaxed);
    LEG_CLEARANCE_LOG_BUDGET.store(4, Ordering::Relaxed);
    SURFACE_CLEARANCE_LOG_BUDGET.store(4, Ordering::Relaxed);
    SMH_LOG_BUDGET[0].store(2, Ordering::Relaxed);
    SMH_LOG_BUDGET[1].store(2, Ordering::Relaxed);

    if !crossfade {
        ACTOR_TORSO_VALID[0].store(false, Ordering::Release);
        ACTOR_TORSO_VALID[1].store(false, Ordering::Release);
        if let Ok(mut snaps) = PARTNER_BODY_SNAP.lock() {
            *snaps = [None, None];
        }
        clear_groom_tables();
        POSE_HITS[0].store(0, Ordering::Relaxed);
        POSE_HITS[1].store(0, Ordering::Relaxed);
        UPDATE_HITS[0].store(0, Ordering::Relaxed);
        UPDATE_HITS[1].store(0, Ordering::Relaxed);
        UNREMAPPED_PARENTS[0].store(0, Ordering::Relaxed);
        UNREMAPPED_PARENTS[1].store(0, Ordering::Relaxed);
        SMH_HITS[0].store(0, Ordering::Relaxed);
        SMH_HITS[1].store(0, Ordering::Relaxed);
        SMH_MISMATCHES[0].store(0, Ordering::Relaxed);
        SMH_MISMATCHES[1].store(0, Ordering::Relaxed);
        SMH_SIM_SUPPRESSED[0].store(0, Ordering::Relaxed);
        SMH_SIM_SUPPRESSED[1].store(0, Ordering::Relaxed);
        SMH_SIM_WAS_ON[0].store(0, Ordering::Relaxed);
        SMH_SIM_WAS_ON[1].store(0, Ordering::Relaxed);
        SMH_COL_CLEARED[0].store(0, Ordering::Relaxed);
        SMH_COL_CLEARED[1].store(0, Ordering::Relaxed);
        SMH_SIM_LOG_BUDGET[0].store(2, Ordering::Relaxed);
        SMH_SIM_LOG_BUDGET[1].store(6, Ordering::Relaxed);
        SMH_SIM_RESETS.store(0, Ordering::Relaxed);
        SECMO_SUPPRESSED.store(0, Ordering::Relaxed);
        EXPR_HITS.store(0, Ordering::Relaxed);
        EXPR_DOF_MATCHES[0].store(0, Ordering::Relaxed);
        EXPR_DOF_MATCHES[1].store(0, Ordering::Relaxed);
    }

    ACTIVE.store(true, Ordering::Release);
    true
}

/// Advances the synchronized scene clock and cross-fade timer (called once per frame).
pub fn advance_clock(dt_secs: f32, speed: f32) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(mut st) = DRIVER.try_lock() {
        st.time_secs += dt_secs * speed;
        st.last_dt_secs = dt_secs.clamp(0.004, 0.05);
        st.sim_frame = st.sim_frame.wrapping_add(1);
        if st.blend < 1.0 {
            let dur = st.blend_duration.max(0.15);
            st.blend = (st.blend + dt_secs / dur).min(1.0);
            if st.blend >= 1.0 {
                BLEND_ACTIVE.store(false, Ordering::Release);
            }
        }
        let open = st.prev_oral_mouth_open + (st.oral_mouth_open - st.prev_oral_mouth_open) * smoothstep(st.blend);
        ORAL_MOUTH_OPEN_BITS.store(open.to_bits(), Ordering::Release);
        crate::face::set_anim_time(st.time_secs);
    }
}

/// Returns true while a stage cross-fade is interpolating actor root offsets.
pub fn is_blending() -> bool {
    BLEND_ACTIVE.load(Ordering::Acquire)
}

/// Returns the current world `(ped, pos, yaw_rad)` for `actor_idx` (`0` or `1`) while active.
pub fn actor_world_transform(actor_idx: usize) -> Option<(usize, Vec3, f32)> {
    let Ok(st) = DRIVER.lock() else { return None };
    let actor = st.actors.get(actor_idx)?.as_ref()?;
    let local_off = actor.clip.root_offset.add(actor.nudge_xyz).rotate_z(st.anchor_yaw);
    let world_pos = st.effective_anchor(1.0).add(local_off);
    let world_yaw = st.anchor_yaw + actor.clip.root_yaw + actor.nudge_yaw;
    Some((actor.ped, world_pos, world_yaw))
}

/// Nudges one actor's alignment offset relative to the scene anchor live during playback.
pub fn nudge_actor(actor_idx: usize, dxyz: Vec3, dyaw: f32, reset: bool) -> (Vec3, f32) {
    let Ok(mut st) = DRIVER.lock() else { return (Vec3::ZERO, 0.0) };
    if let Some(slot) = st.actors.get_mut(actor_idx).and_then(|s| s.as_mut()) {
        if reset {
            slot.nudge_xyz = Vec3::ZERO;
            slot.nudge_yaw = 0.0;
        } else {
            slot.nudge_xyz = slot.nudge_xyz.add(dxyz);
            slot.nudge_yaw += dyaw;
        }
        return (slot.nudge_xyz, slot.nudge_yaw);
    }
    (Vec3::ZERO, 0.0)
}

/// Moves and/or rotates the entire paired scene (both actors together) in world space so players
/// can position the couple cleanly onto beds, couches, tables, or away from walls.
/// Returns `(new_anchor, new_anchor_yaw, scene_offset, scene_yaw_offset)`.
pub fn nudge_scene(dxyz_world: Vec3, dyaw: f32, reset: bool) -> Option<(Vec3, f32, Vec3, f32)> {
    let Ok(mut st) = DRIVER.lock() else { return None };
    if st.actors[0].is_none() && st.actors[1].is_none() {
        return None;
    }
    if reset {
        st.scene_offset = Vec3::ZERO;
        st.scene_yaw_offset = 0.0;
    } else {
        // Respect world walls & solid furniture when sliding the scene horizontally (`RB + Stick` / Numpad):
        // probe at waist/hip height with a small clearance margin, falling back to axis-sliding on contact.
        let mut step_xy = Vec3::new(dxyz_world.x, dxyz_world.y, 0.0);
        if step_xy.x != 0.0 || step_xy.y != 0.0 {
            let probe_z = st.anchor.z + st.stage_lift_z - 0.25;
            let cur_xy = Vec3::new(st.anchor.x, st.anchor.y, probe_z);
            let blocked = |dx: f32, dy: f32| -> bool {
                let len = (dx * dx + dy * dy).sqrt();
                if len < 1e-4 {
                    return false;
                }
                let margin = 0.35;
                let ex = cur_xy.x + dx + (dx / len) * margin;
                let ey = cur_xy.y + dy + (dy / len) * margin;
                crate::rva::probe_world_ray(
                    cur_xy,
                    Vec3::new(ex, ey, probe_z),
                    crate::rva::WORLD_PROBE_FLAGS_MAP_AND_PROPS,
                )
                .is_some()
            };
            if blocked(step_xy.x, step_xy.y) {
                let can_x = step_xy.x != 0.0 && !blocked(step_xy.x, 0.0);
                let can_y = step_xy.y != 0.0 && !blocked(0.0, step_xy.y);
                step_xy = Vec3::new(
                    if can_x { step_xy.x } else { 0.0 },
                    if can_y { step_xy.y } else { 0.0 },
                    0.0,
                );
            }
        }
        let next = st.scene_offset.add(Vec3::new(step_xy.x, step_xy.y, dxyz_world.z));
        st.scene_offset = Vec3::new(
            next.x.clamp(-4.0, 4.0),
            next.y.clamp(-4.0, 4.0),
            // Floor guard: never let manual nudge push actors underground below `-0.20 m`.
            next.z.clamp(-0.20, 2.5),
        );
        let pi = std::f32::consts::PI;
        st.scene_yaw_offset = (st.scene_yaw_offset + dyaw + pi).rem_euclid(2.0 * pi) - pi;
    }
    st.anchor = st.base_anchor.add(st.scene_offset);
    st.anchor_yaw = st.base_anchor_yaw + st.scene_yaw_offset;
    Some((st.anchor, st.anchor_yaw, st.scene_offset, st.scene_yaw_offset))
}

/// Returns the current live scene anchor `(world_pos, yaw_rad)` including any user positioning offset.
pub fn current_scene_anchor() -> Option<(Vec3, f32)> {
    let Ok(st) = DRIVER.lock() else { return None };
    if st.actors[0].is_none() && st.actors[1].is_none() {
        return None;
    }
    Some((st.anchor, st.anchor_yaw))
}

static ACTOR_PELVIS_VALID: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
static CABIN_AUTO_DIRTY: AtomicBool = AtomicBool::new(false);

/// Returns `true` once whenever live inside-car headroom adjustment (`cabin_auto_dz`) moved the
/// effective anchor so the caller can sync `undress::update_locked_target` (preventing 150 ms
/// drift-relock snaps back into the car roof).
pub fn take_cabin_auto_dirty() -> bool {
    CABIN_AUTO_DIRTY.swap(false, Ordering::AcqRel)
}
static ACTOR_PELVIS_WORLD: [[AtomicU32; 3]; 2] = [
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
];

/// Returns jitter-free sampled `.panim` pelvis world position for actor `0` or `1`.
pub fn actor_pelvis_world(idx: usize) -> Option<Vec3> {
    if idx >= 2 || !ACTOR_PELVIS_VALID[idx].load(Ordering::Acquire) {
        return None;
    }
    Some(Vec3::new(
        f32::from_bits(ACTOR_PELVIS_WORLD[idx][0].load(Ordering::Relaxed)),
        f32::from_bits(ACTOR_PELVIS_WORLD[idx][1].load(Ordering::Relaxed)),
        f32::from_bits(ACTOR_PELVIS_WORLD[idx][2].load(Ordering::Relaxed)),
    ))
}

/// Returns the jitter-free midpoint of both active actors' sampled `.panim` pelvis world positions
/// (computed directly from `st.anchor`, immune to any `CPed` task/physics drift between frames).
pub fn scene_look_center() -> Option<Vec3> {
    let p0 = ACTOR_PELVIS_VALID[0].load(Ordering::Acquire).then(|| {
        Vec3::new(
            f32::from_bits(ACTOR_PELVIS_WORLD[0][0].load(Ordering::Relaxed)),
            f32::from_bits(ACTOR_PELVIS_WORLD[0][1].load(Ordering::Relaxed)),
            f32::from_bits(ACTOR_PELVIS_WORLD[0][2].load(Ordering::Relaxed)),
        )
    });
    let p1 = ACTOR_PELVIS_VALID[1].load(Ordering::Acquire).then(|| {
        Vec3::new(
            f32::from_bits(ACTOR_PELVIS_WORLD[1][0].load(Ordering::Relaxed)),
            f32::from_bits(ACTOR_PELVIS_WORLD[1][1].load(Ordering::Relaxed)),
            f32::from_bits(ACTOR_PELVIS_WORLD[1][2].load(Ordering::Relaxed)),
        )
    });
    match (p0, p1) {
        (Some(a), Some(b)) => Some(a.lerp(b, 0.5).add(Vec3::new(0.0, 0.0, 0.12))),
        (Some(p), None) | (None, Some(p)) => Some(p.add(Vec3::new(0.0, 0.0, 0.12))),
        (None, None) => None,
    }
}

/// Stops overriding poses immediately and releases both actor skeletons back to vanilla animation.
pub fn clear() {
    ACTIVE.store(false, Ordering::Release);
    arm_post_exit_groom_resets();
    BLEND_ACTIVE.store(false, Ordering::Release);
    ACTOR_PELVIS_VALID[0].store(false, Ordering::Release);
    ACTOR_PELVIS_VALID[1].store(false, Ordering::Release);
    ACTOR_PED[0].store(0, Ordering::Release);
    ACTOR_PED[1].store(0, Ordering::Release);
    ACTOR_SKEL[0].store(0, Ordering::Release);
    ACTOR_SKEL[1].store(0, Ordering::Release);
    ACTOR_HEAD_IDX[0].store(-1, Ordering::Release);
    ACTOR_HEAD_IDX[1].store(-1, Ordering::Release);
    ACTOR_PELVIS_IDX[0].store(-1, Ordering::Release);
    ACTOR_PELVIS_IDX[1].store(-1, Ordering::Release);
    ORAL_MOUTH_OPEN_BITS.store(0, Ordering::Release);
    ORAL_MOUTH_TARGET_VALID.store(false, Ordering::Release);
    ORAL_VAGINA_TARGET_VALID.store(false, Ordering::Release);
    VAGINAL_TARGET_VALID.store(false, Ordering::Release);
    ACTOR_TORSO_VALID[0].store(false, Ordering::Release);
    ACTOR_TORSO_VALID[1].store(false, Ordering::Release);
    MORPH_SEP_SMOOTH_BITS.store(0, Ordering::Release);
    for s in &MORPH_SEP_WORLD_BITS {
        s.store(0, Ordering::Release);
    }
    MORPH_LIFT_Z_BITS.store(0, Ordering::Release);
    LAST_WRITTEN_PENIS_SX_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_PENIS_LEN_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_PENIS_GIRTH_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_BUTT_SCALE_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_HIP_SCALE_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_THIGH_SCALE_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_WAIST_SCALE_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_BREAST_SCALE_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_M_CHEST_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_M_ARM_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_M_WAIST_BITS.store(1.0f32.to_bits(), Ordering::Release);
    EXT_M_THIGH_BITS.store(1.0f32.to_bits(), Ordering::Release);
    for s in &SCALE_PROBE_IDX {
        s.store(-1, Ordering::Release);
    }
    if let Ok(mut st) = DRIVER.lock() {
        st.actors = [None, None];
        st.prev_stage_lift_z = 0.0;
        st.stage_lift_z = 0.0;
        st.prev_stage_offset = Vec3::ZERO;
        st.stage_offset = Vec3::ZERO;
        st.car_constraint = None;
        st.cabin_tuck_rad = [0.0, 0.0];
        st.cabin_auto_dz = 0.0;
        st.cabin_tuck_log_budget = [0, 0];
        st.floor_auto_dz = 0.0;
        st.backplane_auto_push = Vec3::ZERO;
        CABIN_AUTO_DIRTY.store(false, Ordering::Release);
        st.stage_penis_bend_deg = 0.0;
        st.prev_oral_mouth_open = 0.0;
        st.oral_mouth_open = 0.0;
        st.oral_role = OralRole::None;
        st.contact_mode = ContactMode::Vaginal;
        st.depth_limit_m = 0.145;
        st.breast_phys.reset();
        st.butt_phys.reset();
        clear_live_base();
    }
}

/// Writes an actor's world transform matrix into BOTH `CPed` (`+0x40..+0x7F`) AND
/// `[skel + 0x08]` (`crSkeleton::m_Parent` when distinct) so both the entity transform and
/// rendered skeleton stay locked to the shared scene anchor without drifting apart.
unsafe fn anchor_ped_matrix(ped: usize, skel: usize, world_pos: Vec3, world_yaw: f32) {
    if !is_ped_live(ped) {
        return;
    }
    let (s, c) = world_yaw.sin_cos();
    // RAGE Z-up: forward = (-sin(yaw), cos(yaw), 0), right = (cos(yaw), sin(yaw), 0), up = (0, 0, 1)
    let right = [c, s, 0.0f32, 0.0];
    let fwd = [-s, c, 0.0f32, 0.0];
    let up = [0.0f32, 0.0, 1.0, 0.0];
    let packed = pack_world_pos(world_pos);
    unsafe {
        std::ptr::write_unaligned((ped + ENT_RIGHT_OFF) as *mut [f32; 4], right);
        std::ptr::write_unaligned((ped + ENT_FWD_OFF) as *mut [f32; 4], fwd);
        std::ptr::write_unaligned((ped + ENT_UP_OFF) as *mut [f32; 4], up);
        std::ptr::write_unaligned((ped + ENT_POS_OFF) as *mut [u32; 4], packed);

        if let Some(parent_mtx) = rd::<usize>(skel + 0x08) {
            if is_valid_ptr(parent_mtx) && parent_mtx != ped + ENT_RIGHT_OFF {
                std::ptr::write_unaligned(parent_mtx as *mut [f32; 4], right);
                std::ptr::write_unaligned((parent_mtx + 0x10) as *mut [f32; 4], fwd);
                std::ptr::write_unaligned((parent_mtx + 0x20) as *mut [f32; 4], up);
                std::ptr::write_unaligned((parent_mtx + 0x30) as *mut [u32; 4], packed);
            }
        }
    }
}

fn frame_cursor(time_secs: f32, fps: f32, frame_count: u32, looping: bool) -> (usize, usize, f32) {
    let fc = frame_count.max(1) as usize;
    if fc == 1 || fps <= 0.0 {
        return (0, 0, 0.0);
    }
    let f = if looping {
        (time_secs * fps).rem_euclid(fc as f32)
    } else {
        (time_secs * fps).clamp(0.0, (fc - 1) as f32)
    };
    let f0 = (f.floor() as usize) % fc;
    let f1 = if looping { (f0 + 1) % fc } else { (f0 + 1).min(fc - 1) };
    (f0, f1, f - f.floor())
}

/// Exact translation of `0x144DA5A50(skel, bone_idx)`: reads the skeletonData parent index
/// for both `part0` (`bone_idx < part0_count`) and attached `part1+` (`[skel + 0x198]`).
#[inline]
unsafe fn get_bone_parent(bone_idx: i32, part0_count: i32, part0_parents: usize, extra_parents: usize) -> i32 {
    if bone_idx < part0_count {
        if is_valid_ptr(part0_parents) {
            unsafe { rd::<i16>(part0_parents + (bone_idx as usize) * 2).unwrap_or(-1) as i32 }
        } else {
            -1
        }
    } else if is_valid_ptr(extra_parents) {
        let rel = (bone_idx - part0_count) as usize;
        unsafe { rd::<i16>(extra_parents + rel * 2).unwrap_or(-1) as i32 }
    } else {
        -1
    }
}

/// Exact replica of `0x144DA5740`'s object-matrix rebuild pass over `start_bone..end_bone`.
/// Unlike `0x144DA4DB0` (`crSkeleton::Update`), this uses `0x144DA5A50` parent indices and
/// properly handles `parent_slot == -1` via `RVA_COMPUTE_BONE_OBJ` (`0x144DA5AE0`) so no
/// facial/eye/hair/attachment bones ever snap to entity origin `(0, 0, 0)`.
/// Splitting `0..part0_count` and `part0_count..total_bones` lets `part1+` clothing/drawable bones
/// parented under `SEC_*_Breast` or `MH_*_Butt` inherit live jiggle transforms cleanly.
unsafe fn rebuild_object_matrices_range(skel: usize, start_bone: i32, end_bone: i32) -> u64 {
    let (Some(pose_buf), Some(part0_count), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D0) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return 0;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return 0;
    }
    let start = start_bone.clamp(0, total_bones);
    let end = end_bone.clamp(start, total_bones);
    if start >= end {
        return 0;
    }
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0) } else { 0 };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);

    let n = active_slots as usize;
    let root_obj_ptr = pose_buf + n * 0x30;
    let obj_base = root_obj_ptr + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;

    let b = base();
    let compute_unremapped: Option<unsafe extern "system" fn(usize, *mut [f32; 12], i32)> = if b != 0 {
        Some(unsafe { std::mem::transmute(b + RVA_COMPUTE_BONE_OBJ) })
    } else {
        None
    };

    #[repr(C, align(16))]
    struct Aligned12([f32; 12]);

    let mut unremapped_cnt = 0u64;
    for bone_idx in start..end {
        let slot = unsafe { rd::<i16>(remap_base + (bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            continue;
        }
        let local_ptr = pose_buf + (slot as usize) * 0x30;
        let lq_r = unsafe { rd::<[f32; 4]>(local_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let lt_r = unsafe { rd::<[f32; 4]>(local_ptr + 0x10) }.unwrap_or([0.0; 4]);
        let ls_r = unsafe { rd::<[f32; 4]>(local_ptr + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
        let lq = Quat::new(lq_r[0], lq_r[1], lq_r[2], lq_r[3]);
        let lt = Vec3::new(lt_r[0], lt_r[1], lt_r[2]);
        let ls = Vec3::new(ls_r[0], ls_r[1], ls_r[2]);

        let parent_idx = unsafe { get_bone_parent(bone_idx, part0_count, part0_parents, extra_parents) };
        let (pq, pt, ps) = if parent_idx < 0 || parent_idx >= total_bones {
            let p0 = unsafe { rd::<[f32; 4]>(root_obj_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let p1 = unsafe { rd::<[f32; 4]>(root_obj_ptr + 0x10) }.unwrap_or([0.0; 4]);
            let p2 = unsafe { rd::<[f32; 4]>(root_obj_ptr + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
            (Quat::new(p0[0], p0[1], p0[2], p0[3]), Vec3::new(p1[0], p1[1], p1[2]), Vec3::new(p2[0], p2[1], p2[2]))
        } else {
            let pslot = unsafe { rd::<i16>(remap_base + (parent_idx as usize) * 2) }.unwrap_or(-1);
            if pslot >= 0 && (pslot as i32) < active_slots {
                let pp = obj_base + (pslot as usize) * 0x30;
                let p0 = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let p1 = unsafe { rd::<[f32; 4]>(pp + 0x10) }.unwrap_or([0.0; 4]);
                let p2 = unsafe { rd::<[f32; 4]>(pp + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
                (Quat::new(p0[0], p0[1], p0[2], p0[3]), Vec3::new(p1[0], p1[1], p1[2]), Vec3::new(p2[0], p2[1], p2[2]))
            } else {
                unremapped_cnt += 1;
                if let Some(f) = compute_unremapped {
                    let mut tmp = Aligned12([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
                    unsafe { f(skel, &mut tmp.0, parent_idx) };
                    (
                        Quat::new(tmp.0[0], tmp.0[1], tmp.0[2], tmp.0[3]),
                        Vec3::new(tmp.0[4], tmp.0[5], tmp.0[6]),
                        Vec3::new(tmp.0[8], tmp.0[9], tmp.0[10]),
                    )
                } else {
                    (Quat::IDENTITY, Vec3::ZERO, Vec3::ONE)
                }
            }
        };

        let oq = pq.mul(lq);
        let scaled_lt = Vec3::new(ps.x * lt.x, ps.y * lt.y, ps.z * lt.z);
        let ot = pt.add(pq.rotate_vec(scaled_lt));
        let os = Vec3::new(ps.x * ls.x, ps.y * ls.y, ps.z * ls.z);

        let dst = obj_base + (slot as usize) * 0x30;
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [oq.x, oq.y, oq.z, oq.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [ot.x, ot.y, ot.z, 0.0]);
            std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [os.x, os.y, os.z, 0.0]);
        }
    }
    unremapped_cnt
}

/// Live per-car, per-frame closed-loop headroom solver inside `rebuild_skeleton_with_physics`:
/// 1. Reads the actor's exact posed `SKEL_Head` & `SKEL_Spine0` world positions against the car's
///    7-station probed inner headliner / sloped-windshield curve (`CarCabinProfile`).
/// 2. Computes a **guaranteed-downward** natural spine/neck lean (strictly checking
///    `(axis_w × torso_w).z < -0.10` AND post-rebuild `head_after_z < head_w.z`, capped at `36 deg`
///    so posture always looks natural and NEVER straightens a forward-leaning torso upward!).
/// 3. Feeds any remaining roof or sloped-windshield overshoot into closed-loop `cabin_auto_recline`
///    (pulling back away from sloped windshields) and `cabin_auto_dz` (lowering both actors
///    together cleanly so oral/genital contact stays 100% locked while heads stay 0 cm inside!).
unsafe fn apply_cabin_headroom_tuck(
    skel: usize,
    idx: usize,
    st: &mut DriverState,
    split: i32,
) {
    let Some(CarSceneConstraint::Cabin(cab)) = st.car_constraint else {
        return;
    };
    let Some(actor) = st.actors.get(idx).and_then(|a| a.as_ref()) else {
        return;
    };
    if actor.skel != skel {
        return;
    }
    let head_idx = ACTOR_HEAD_IDX[idx].load(Ordering::Relaxed);
    if head_idx < 0 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || head_idx >= total_bones || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot_of = |bidx: i32| -> Option<usize> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s >= 0 && (s as i32) < active_slots { Some(s as usize) } else { None }
    };
    let Some(head_slot) = slot_of(head_idx) else { return };

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw));
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;

    let hp = obj_base + head_slot * 0x30;
    let ht_r = unsafe { rd::<[f32; 3]>(hp + 0x10) }.unwrap_or([0.0; 3]);
    let head_w = world_pos.add(Vec3::new(ht_r[0], ht_r[1], ht_r[2]).rotate_z(world_yaw));
    if !head_w.x.is_finite() || !head_w.y.is_finite() || !head_w.z.is_finite() {
        return;
    }

    let head_rel = head_w.sub(cab.seat_pelvis);
    let head_fwd = head_rel.x * cab.car_fwd.x + head_rel.y * cab.car_fwd.y;
    let Some(ceiling_z) = cab.ceiling_at_fwd(head_fwd) else {
        st.cabin_tuck_rad[idx] *= 0.80;
        return;
    };

    // 16 cm skull crown + hair clearance above `SKEL_Head` joint.
    const HEAD_CROWN_MARGIN_M: f32 = 0.16;
    let head_top_z = head_w.z + HEAD_CROWN_MARGIN_M;
    let overshoot = (head_top_z - ceiling_z).max(0.0);

    // Measure actual torso vector `head_w - spine0_w` so we know which horizontal bend direction
    // strictly LOWERS `head_w.z` (NEVER straightening a forward-leaning torso upward!).
    let spine_chain = actor.spine_chain;
    let spine0_w = slot_of(spine_chain[0])
        .and_then(|s| unsafe { rd::<[f32; 3]>(obj_base + s * 0x30 + 0x10) })
        .map(|t| world_pos.add(Vec3::new(t[0], t[1], t[2]).rotate_z(world_yaw)))
        .unwrap_or(Vec3::new(head_w.x, head_w.y, head_w.z - 0.50));
    let torso_w = head_w.sub(spine0_w);
    let torso_horiz = Vec3::new(torso_w.x, torso_w.y, 0.0);
    let torso_horiz_len = torso_horiz.len_sq().sqrt();

    // If the torso already leans forward (`>= 8 cm`), bend FURTHER in that same horizontal lean
    // direction (never opposite, which lifts the head!). If nearly vertical, bend toward the
    // cabin's higher-ceiling side (away from sloped windshields).
    let mut lean_dir_w = if torso_horiz_len >= 0.08 {
        torso_horiz.scale(1.0 / torso_horiz_len)
    } else if idx == 1 {
        let to_seat = Vec3::new(
            cab.seat_pelvis.x - head_w.x,
            cab.seat_pelvis.y - head_w.y,
            0.0,
        );
        if to_seat.len_sq() > 0.01 {
            to_seat.normalize()
        } else {
            cab.car_fwd.scale(-1.0)
        }
    } else {
        cab.car_fwd
    };
    if torso_horiz_len < 0.08 {
        let lean_fwd = lean_dir_w.x * cab.car_fwd.x + lean_dir_w.y * cab.car_fwd.y;
        let c_pos = cab.ceiling_at_fwd(head_fwd + 0.22 * lean_fwd).unwrap_or(ceiling_z);
        let c_neg = cab.ceiling_at_fwd(head_fwd - 0.22 * lean_fwd).unwrap_or(ceiling_z);
        if c_pos < c_neg - 0.08 {
            lean_dir_w = lean_dir_w.scale(-1.0);
        }
    }

    // `axis_w = up × lean_dir_w`; verify derivative `(axis_w × torso_w).z < 0` so `+tuck` strictly
    // drops `head_z`. If torso is already leaning steeply forward into the windshield (`head_fwd > 0.50`
    // and leaning forward), skip spine tuck and let closed-loop recline + Z-drop handle it cleanly.
    let lean_into_windshield = {
        let lf = lean_dir_w.x * cab.car_fwd.x + lean_dir_w.y * cab.car_fwd.y;
        head_fwd > 0.48 && lf > 0.35
    };
    let mut axis_w = Vec3::new(-lean_dir_w.y, lean_dir_w.x, 0.0);
    let dz_dtheta = axis_w.x * torso_w.y - axis_w.y * torso_w.x;
    if dz_dtheta > 0.0 {
        axis_w = axis_w.scale(-1.0);
    }
    let can_tuck = !lean_into_windshield && axis_w.len_sq() >= 1e-4;

    // Cap natural spine tuck at 36 deg (subtle, realistic slouch); any remaining roof overshoot is
    // absorbed cleanly by closed-loop `cabin_auto_dz` + `cabin_auto_recline`.
    let target_tuck = if can_tuck {
        compute_headroom_tuck_rad(overshoot).min(36.0f32.to_radians())
    } else {
        0.0
    };
    let cur_tuck = st.cabin_tuck_rad[idx];
    let alpha = if target_tuck > cur_tuck { 0.45 } else { 0.18 };
    let tuck = cur_tuck + (target_tuck - cur_tuck) * alpha;
    st.cabin_tuck_rad[idx] = tuck;

    let mut head_after_z = head_w.z;
    if tuck > 0.008 && can_tuck {
        let axis_obj = axis_w.normalize().rotate_z(-world_yaw);
        let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
        let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
        let part0_parents = if is_valid_ptr(sd0) {
            unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0)
        } else {
            0
        };
        let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);

        const WEIGHTS: [f32; 5] = [0.14, 0.24, 0.26, 0.20, 0.16];
        let mut saved_quats: [(usize, [f32; 4]); 5] = [(0, [0.0, 0.0, 0.0, 1.0]); 5];
        let mut saved_len = 0usize;

        for (&bidx, &w) in spine_chain.iter().zip(WEIGHTS.iter()) {
            let Some(bslot) = slot_of(bidx) else { continue };
            let pidx = unsafe { get_bone_parent(bidx, part0_count, part0_parents, extra_parents) };
            let Some(pslot) = slot_of(pidx) else { continue };
            let pp = obj_base + pslot * 0x30;
            let pq_r = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let pq = Quat::new(pq_r[0], pq_r[1], pq_r[2], pq_r[3]).normalize();

            let dq_obj = Quat::from_axis_angle(axis_obj, tuck * w);
            let dq_parent = pq.conj().mul(dq_obj).mul(pq).normalize();

            let loc_ptr = pose_buf + bslot * 0x30;
            let lq_r = unsafe { rd::<[f32; 4]>(loc_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
            saved_quats[saved_len] = (loc_ptr, lq_r);
            saved_len += 1;
            let lq_old = Quat::new(lq_r[0], lq_r[1], lq_r[2], lq_r[3]).normalize();
            let lq_new = dq_parent.mul(lq_old).normalize();
            unsafe {
                std::ptr::write_unaligned(
                    loc_ptr as *mut [f32; 4],
                    [lq_new.x, lq_new.y, lq_new.z, lq_new.w],
                );
            }
        }

        if saved_len > 0 {
            let _ = unsafe { rebuild_object_matrices_range(skel, 0, split) };
            let ht_after = unsafe { rd::<[f32; 3]>(hp + 0x10) }.unwrap_or(ht_r);
            head_after_z =
                world_pos.z + Vec3::new(ht_after[0], ht_after[1], ht_after[2]).rotate_z(world_yaw).z;
            // Strict closed-loop safety guard: if spine tuck EVER failed to lower `head_z`,
            // revert immediately so we never bend a head upward into the roof!
            if head_after_z > head_w.z - 0.003 {
                for &(loc_ptr, orig_q) in &saved_quats[..saved_len] {
                    unsafe { std::ptr::write_unaligned(loc_ptr as *mut [f32; 4], orig_q) };
                }
                let _ = unsafe { rebuild_object_matrices_range(skel, 0, split) };
                head_after_z = head_w.z;
                st.cabin_tuck_rad[idx] = 0.0;
            }
        }
    }

    // Closed-loop residual windshield/roof clearance: if `head_after_top_z` STILL exceeds `ceiling_z`
    // (e.g. sloped front windshield on Lap Ride, or ultra-low coupe roof on Cowgirl), lower both
    // actors together cleanly via `cabin_auto_dz` (NEVER pushing backward into the leather seatback!).
    let head_after_top = head_after_z + HEAD_CROWN_MARGIN_M;
    let residual = head_after_top - ceiling_z;
    if residual > 0.005 {
        // Keep pelvis cleanly above the vehicle floorpan/chassis (`floor_z + 0.34 m`).
        let max_drop = (cab.seat_pelvis.z - (cab.floor_z + 0.34)).clamp(0.14, 0.28);
        let new_dz = (st.cabin_auto_dz - residual * 0.55).clamp(-max_drop, 0.0);
        if (new_dz - st.cabin_auto_dz).abs() > 0.002 {
            st.cabin_auto_dz = new_dz;
            CABIN_AUTO_DIRTY.store(true, Ordering::Release);
        }
    }

    if (overshoot > 0.005 || residual > 0.005) && st.cabin_tuck_log_budget[idx] > 0 {
        st.cabin_tuck_log_budget[idx] -= 1;
        tracing::info!(
            "intimacy[cabin]: actor{idx} tuck={:.1}deg head_top {:.2}->{:.2} vs ceiling={:.2} (fwd={:.2}m, auto_dz={:+.3}m)",
            st.cabin_tuck_rad[idx].to_degrees(),
            head_top_z,
            head_after_top,
            ceiling_z,
            head_fwd,
            st.cabin_auto_dz,
        );
    }
}

/// Live closed-loop full-FK floor/mattress clearance (`floor_auto_dz`) and vertical back-plane
/// clearance (`backplane_auto_push` for Wall, Couch/Chair backrest, Bed headboard, and CarSide).
/// Reads real posed world bone positions after `part0` rebuild and smoothly shifts BOTH actors
/// together so partner contact stays 100% locked while elbows, hands, calves, heads, and backs
/// never sink into floors/mattresses or penetrate behind walls/backrests.
unsafe fn apply_live_surface_clearance(skel: usize, idx: usize, st: &mut DriverState) {
    if st.blend < 0.90
        || matches!(st.car_constraint, Some(CarSceneConstraint::Cabin(_) | CarSceneConstraint::Hood(_)))
    {
        return;
    }
    let Some(actor) = st.actors.get(idx).and_then(|a| a.as_ref()) else {
        return;
    };
    if actor.skel != skel {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let read_obj_pos = |bidx: i32| -> Option<Vec3> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s < 0 || (s as i32) >= active_slots {
            return None;
        }
        let t = unsafe { rd::<[f32; 3]>(obj_base + (s as usize) * 0x30 + 0x10) }?;
        let v = Vec3::new(t[0], t[1], t[2]);
        (v.x.is_finite() && v.y.is_finite() && v.z.is_finite()).then_some(v)
    };

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let morph_sep_w = actor_morph_offset_world(idx);
    let world_pos = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(morph_sep_w);
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;

    let rig = actor.arm_rig;
    // 1) Full-FK floor/mattress clearance against physical floor surface (`anchor.z - 0.965 m`).
    //    Uses real-mesh measured flesh radii per bone (`SKEL_Foot` ankle = 6.8 cm above sole,
    //    `SKEL_Toe0` = 3.2 cm, `SKEL_Pelvis` = 10.5 cm + butt morph) so standing feet stay planted
    //    while lying backs, glutes, elbows, knees, and heads never sink into floors/mattresses.
    let floor_z = st.anchor.z - 0.965;
    let (_, _, butt_s, _, _, _) = live_external_scales();
    let butt_extra = if idx == 1 { ((butt_s - 1.0).max(0.0) * 0.025).min(0.030) } else { 0.0 };
    let floor_probes: [(i32, f32); 14] = [
        (rig.head_idx, 0.102),
        (rig.spine2_idx, 0.098),
        (rig.spine3_idx, 0.100),
        (rig.pelvis_idx, 0.105 + butt_extra),
        (rig.arms[0][1], 0.058), // L_Forearm
        (rig.arms[1][1], 0.058), // R_Forearm
        (rig.arms[0][2], 0.045), // L_Hand
        (rig.arms[1][2], 0.045), // R_Hand
        (rig.legs[0][1], 0.068), // L_Calf
        (rig.legs[1][1], 0.068), // R_Calf
        (rig.feet[0][0], 0.068), // L_Foot (ankle-to-sole)
        (rig.feet[1][0], 0.068), // R_Foot
        (rig.feet[0][1], 0.032), // L_Toe0
        (rig.feet[1][1], 0.032), // R_Toe0
    ];
    let mut max_sink = 0.0f32;
    for (bidx, margin) in floor_probes {
        if let Some(p_obj) = read_obj_pos(bidx) {
            let p_w = world_pos.add(p_obj.rotate_z(world_yaw));
            let sink = (floor_z + margin) - p_w.z;
            if sink > max_sink {
                max_sink = sink;
            }
        }
    }
    if max_sink > 0.008 {
        let new_dz = (st.floor_auto_dz + max_sink * 0.45).clamp(0.0, 0.28);
        if (new_dz - st.floor_auto_dz).abs() > 0.002 {
            st.floor_auto_dz = new_dz;
            CABIN_AUTO_DIRTY.store(true, Ordering::Release);
            if SURFACE_CLEARANCE_LOG_BUDGET
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_sub(1))
                .is_ok()
            {
                tracing::info!(
                    "intimacy[surface] actor{idx} full-FK floor lift +{new_dz:.3}m (sink={max_sink:.3}m)"
                );
            }
        }
    }

    // 2) Live BackPlane (Wall / Couch / Chair backrest / Bed headboard / CarSide door) clearance.
    if let Some(CarSceneConstraint::BackPlane(bp)) = st.car_constraint {
        let wall_probes: [(i32, f32); 5] = [
            (rig.head_idx, bp.margin_m),
            (rig.spine2_idx, bp.margin_m),
            (rig.pelvis_idx, bp.margin_m),
            (rig.arms[0][2], (bp.margin_m * 0.45).max(0.04)),
            (rig.arms[1][2], (bp.margin_m * 0.45).max(0.04)),
        ];
        let mut max_pen = 0.0f32;
        for (bidx, margin) in wall_probes {
            if let Some(p_obj) = read_obj_pos(bidx) {
                let p_w = world_pos.add(p_obj.rotate_z(world_yaw));
                let pen = compute_backplane_penetration(p_w, bp, margin);
                if pen > max_pen {
                    max_pen = pen;
                }
            }
        }
        if max_pen > 0.006 {
            let cur_push = st.backplane_auto_push.x * bp.outward.x + st.backplane_auto_push.y * bp.outward.y;
            let next_push = (cur_push + max_pen * 0.50).clamp(0.0, bp.max_push_m);
            if (next_push - cur_push).abs() > 0.002 {
                st.backplane_auto_push = Vec3::new(bp.outward.x * next_push, bp.outward.y * next_push, 0.0);
                CABIN_AUTO_DIRTY.store(true, Ordering::Release);
                if SURFACE_CLEARANCE_LOG_BUDGET
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_sub(1))
                    .is_ok()
                {
                    tracing::info!(
                        "intimacy[surface] actor{idx} back-plane push +{next_push:.3}m (pen={max_pen:.3}m)"
                    );
                }
            }
        }
    }
}

/// Pure helper returning how far `point_w` penetrates behind a `BackPlaneProfile` (meters, `>= 0`).
#[inline]
pub(crate) fn compute_backplane_penetration(point_w: Vec3, bp: BackPlaneProfile, margin_m: f32) -> f32 {
    let rel = point_w.sub(bp.plane_point);
    let signed_dist = rel.x * bp.outward.x + rel.y * bp.outward.y;
    (margin_m - signed_dist).max(0.0)
}

/// Rebuilds `part0` base body bones, runs per-car headroom / full-FK surface adaptation, body-to-body
/// arm/head/leg clearance, live breast/butt jiggle physics + vaginal/oral target publication, then
/// rebuilds `part1+` attached drawable/clothing/facial/genital bones in lockstep.
unsafe fn rebuild_skeleton_with_physics(skel: usize, idx: usize) {
    let part0 = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let total = unsafe { rd::<i32>(skel + 0x1D4) }.unwrap_or(0);
    let split = part0.clamp(0, total);
    let u0 = unsafe { rebuild_object_matrices_range(skel, 0, split) };
    if let Ok(mut st) = DRIVER.lock() {
        if matches!(st.car_constraint, Some(CarSceneConstraint::Cabin(_))) {
            unsafe { apply_cabin_headroom_tuck(skel, idx, &mut st, split) };
        } else {
            unsafe { apply_live_surface_clearance(skel, idx, &mut st) };
        }
        unsafe { publish_actor_torso_capsule(skel, idx, &st) };
        // Baked `.panim` clips (v2) already contain periodic C-infinity zero-spaghetti keyframe
        // fixes for arms and legs, so skip Round 4's per-frame arm/leg flinging to match verified
        // `BakedPlayback` 1:1 with zero runtime pose distortion or shoulder spaghetti!
        let _ = (apply_arm_torso_clearance as unsafe fn(usize, usize, &DriverState, i32), split);
        if idx == 1 {
            unsafe { publish_vaginal_target(skel, &st) };
            if st.oral_role.female_gives_oral() {
                unsafe { publish_oral_mouth_target(skel, &st) };
            } else {
                ORAL_MOUTH_TARGET_VALID.store(false, Ordering::Release);
            }
            if st.oral_role.male_gives_oral() {
                unsafe { publish_oral_vagina_target(skel, &st) };
            } else {
                ORAL_VAGINA_TARGET_VALID.store(false, Ordering::Release);
            }
            if BREAST_JIGGLE_STRENGTH.load(Ordering::Relaxed) > 0
                || BUTT_JIGGLE_STRENGTH.load(Ordering::Relaxed) > 0
            {
                unsafe { apply_breast_physics(skel, &mut st) };
                unsafe { apply_butt_physics(skel, &mut st) };
            }
        } else if idx == 0 && ORAL_VAGINA_TARGET_VALID.load(Ordering::Acquire) {
            if st.oral_role.male_gives_oral() {
                unsafe { apply_male_oral_head_track(skel, &st, split) };
            }
        }
    }
    let u1 = unsafe { rebuild_object_matrices_range(skel, split, total) };
    let unremapped_total = u0 + u1;
    if unremapped_total > 0 {
        UNREMAPPED_PARENTS[idx].store(unremapped_total, Ordering::Relaxed);
    }
    if idx == 0 {
        if let Ok(st) = DRIVER.lock() {
            if st.oral_role.female_gives_oral() && ORAL_MOUTH_TARGET_VALID.load(Ordering::Acquire) {
                unsafe { apply_oral_penis_lock(skel, &st) };
            } else if st.contact_mode.is_pelvic_penetration() && VAGINAL_TARGET_VALID.load(Ordering::Acquire) {
                unsafe { apply_live_vaginal_penis_lock(skel, &st) };
            } else if matches!(st.contact_mode, ContactMode::Foreplay | ContactMode::None)
                && ACTOR_TORSO_VALID[1].load(Ordering::Acquire)
            {
                unsafe { apply_foreplay_penis_tuck(skel, &st) };
            }
        }
    }
}

/// Samples one resolved bone track with C1 cubic smoothing and optional cross-fade from `prev_clip`.
fn sample_resolved_bone(
    actor: &ActorPoseSlot,
    rb: &ResolvedBone,
    f0: usize,
    f1: usize,
    alpha: f32,
    looping: bool,
    blend: f32,
    prev_time_secs: f32,
    fps: f32,
) -> (Option<Quat>, Option<Vec3>) {
    let tr = &actor.clip.tracks[rb.track_idx];
    let (mut q_tgt, mut t_tgt) = tr.sample_smooth(f0, f1, alpha, looping);

    if blend < 0.999 {
        if let Some(prev) = actor.prev_clip.as_ref() {
            if let Some(prb) = actor.prev_resolved.iter().find(|p| p.bone_idx == rb.bone_idx) {
                let pfc = prev.tracks[prb.track_idx].rot.as_ref().map_or(1, |v| v.len() as u32);
                let (pf0, pf1, palpha) = frame_cursor(prev_time_secs, fps, pfc, true);
                let (pq, pt) = prev.tracks[prb.track_idx].sample_smooth(pf0, pf1, palpha, true);
                if let (Some(a), Some(b)) = (pq, q_tgt) {
                    q_tgt = Some(a.slerp(b, blend));
                }
                if let (Some(a), Some(b)) = (pt, t_tgt) {
                    t_tgt = Some(a.lerp(b, blend));
                }
            }
        }
    }
    (q_tgt, t_tgt)
}

/// Applies the sampled `.panim` absolute local bone transforms directly into `skel`'s local pose
/// buffer (`pose_buf + slot*0x30`, verified from `0x144DA5740` & `0x144DA50B0`).
/// Keeps `SKEL_ROOT` (`idx 0`) at its vanilla bind pose and transfers root motion onto its only
/// two children (`SKEL_Pelvis` + `SKEL_Spine_Root`) so `SKEL_ROOT`-referenced systems never detach.
unsafe fn apply_pose_to_skeleton(skel: usize, st: &DriverState, actor_idx: usize, from_fresh_pose: bool) {
    let Some(actor) = st.actors[actor_idx].as_ref() else { return };
    if actor.skel != skel || !is_ped_live(actor.ped) {
        return;
    }

    // Keep entity & skeleton parent matrix synced smoothly across stage cross-fades so switching
    // stages never applies an instantaneous multi-cm teleport impulse to strand hair simulation.
    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let local_off = interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw);
    let morph_sep_w = if actor_idx == 0 {
        compute_morph_separation_world(st)
    } else {
        actor_morph_offset_world(actor_idx)
    };
    let world_pos = st.effective_anchor(sblend).add(local_off).add(morph_sep_w);
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;
    unsafe { anchor_ped_matrix(actor.ped, skel, world_pos, world_yaw) };

    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }

    let remap_base = pose_buf + (active_slots as usize) * 0x60 + 0x30;
    let (f0, f1, alpha) = frame_cursor(st.time_secs, st.fps, st.frame_count, st.looping);
    let blend = sblend;

    let h_root = joaat32("SKEL_ROOT");
    let h_pelvis = joaat32("SKEL_Pelvis");
    let h_spine_root = joaat32("SKEL_Spine_Root");
    let h_spine2 = joaat32("SKEL_Spine2");
    let h_spine3 = joaat32("SKEL_Spine3");

    // Subtle organic breathing micro-motion (~0.28 Hz, <=1.1 deg) on upper spine so slower & foreplay
    // poses feel alive instead of stiffly frozen between keyframes.
    let breath_amp = match st.contact_mode {
        ContactMode::Foreplay | ContactMode::None => 0.019f32,
        ContactMode::Oral => 0.014f32,
        ContactMode::Vaginal | ContactMode::Anal => 0.010f32,
    };
    let phase_off = if actor_idx == 0 { 0.0f32 } else { 1.45f32 };
    let breath_rad = (st.time_secs * 1.75 + phase_off).sin() * breath_amp;

    // Pre-extract SKEL_ROOT's relative motion so SKEL_ROOT stays at vanilla bind pose while
    // SKEL_Pelvis & SKEL_Spine_Root inherit the exact mathematically equivalent world transform.
    let mut root_q_rel = Quat::IDENTITY;
    let mut root_t_rel = Vec3::ZERO;
    let mut root_q_def = Quat::IDENTITY;
    let mut root_t_def = Vec3::ZERO;
    if let Some(root_rb) = actor.resolved.iter().find(|r| r.bone_hash == h_root) {
        let (rq, rt) = sample_resolved_bone(actor, root_rb, f0, f1, alpha, st.looping, blend, st.prev_time_secs, st.fps);
        let q_anim = rq.unwrap_or(root_rb.q_def).normalize();
        let t_anim = rt.unwrap_or(root_rb.t_def);
        root_q_def = root_rb.q_def.normalize();
        root_t_def = root_rb.t_def;
        let q_def_inv = root_q_def.conj();
        root_q_rel = q_def_inv.mul(q_anim).normalize();
        root_t_rel = q_def_inv.rotate_vec(t_anim.sub(root_t_def));
    }

    let preserve_morphs = PRESERVE_BODY_MORPHS.load(Ordering::Relaxed) && actor_idx < 2;
    let mut live_guard = if preserve_morphs { LIVE_BASE.lock().ok() } else { None };
    let mut live_map = live_guard
        .as_mut()
        .and_then(|g| g[actor_idx].as_mut().filter(|a| a.skel == skel))
        .map(|a| &mut a.bones);

    let axis_z = Vec3::new(0.0, 0.0, 1.0);
    for rb in &actor.resolved {
        if rb.bone_idx < 0 || rb.bone_idx >= total_bones {
            continue;
        }
        let slot = unsafe { rd::<i16>(remap_base + (rb.bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            continue;
        }

        let (mut q_final, t_final) = if rb.bone_hash == h_root {
            // Keep SKEL_ROOT at exact vanilla bind pose!
            (rb.q_def.normalize(), rb.t_def)
        } else {
            let (q_tgt, t_tgt) = sample_resolved_bone(actor, rb, f0, f1, alpha, st.looping, blend, st.prev_time_secs, st.fps);
            let q_base = q_tgt.unwrap_or(rb.q_def).normalize();
            // Untranslated tracks keep the live (morphed) translation instead of the bind pose,
            // as long as it stays within 5 cm of bind (body-shape offsets are small).
            let t_live = if rb.bone_hash != h_pelvis && rb.bone_hash != h_spine_root {
                live_base_from_map(live_map.as_deref(), rb.bone_idx)
                    .map(|(t, _)| t)
                    .filter(|t| t.sub(rb.t_def).len_sq() < 0.0025)
            } else {
                None
            };
            let t_base = t_tgt.or(t_live).unwrap_or(rb.t_def);
            if rb.bone_hash == h_pelvis || rb.bone_hash == h_spine_root {
                (root_q_rel.mul(q_base).normalize(), root_t_rel.add(root_q_rel.rotate_vec(t_base)))
            } else {
                (q_base, t_base)
            }
        };

        if rb.bone_hash == h_spine2 {
            q_final = q_final.mul(Quat::from_axis_angle(axis_z, breath_rad * 0.55)).normalize();
        } else if rb.bone_hash == h_spine3 {
            q_final = q_final.mul(Quat::from_axis_angle(axis_z, breath_rad * 0.45)).normalize();
        }

        if rb.bone_hash == h_pelvis && actor_idx < 2 {
            // `t_final` is in `SKEL_ROOT`-rotated local space; transform through `SKEL_ROOT`'s
            // bind pose `(root_q_def, root_t_def)` into actor Z-up object space first!
            let pelv_obj = root_t_def.add(root_q_def.rotate_vec(t_final));
            let pelv_w = world_pos.add(pelv_obj.rotate_z(world_yaw));
            if pelv_w.x.is_finite() && pelv_w.y.is_finite() && pelv_w.z.is_finite() {
                ACTOR_PELVIS_WORLD[actor_idx][0].store(pelv_w.x.to_bits(), Ordering::Relaxed);
                ACTOR_PELVIS_WORLD[actor_idx][1].store(pelv_w.y.to_bits(), Ordering::Relaxed);
                ACTOR_PELVIS_WORLD[actor_idx][2].store(pelv_w.z.to_bits(), Ordering::Relaxed);
                ACTOR_PELVIS_VALID[actor_idx].store(true, Ordering::Release);
            }
        }

        // Cleanly collapse the POV actor's own head/jaw/teeth/tongue/hair to 0.001 scale while
        // preserving SKEL_Head's exact joint pivot and keeping torso/abs/arms/pelvis 100% visible!
        let pov_hide_head = rb.bone_hash == SKEL_HEAD_TAG
            && ((actor_idx == 0 && crate::camera::is_actor0_pov_active())
                || (actor_idx == 1 && crate::camera::is_actor1_pov_active()));
        // Keep the live (morphed) bone scale from the user's body preset (except SKEL_ROOT & POV head hide).
        let s_out = if pov_hide_head {
            Vec3::new(0.001, 0.001, 0.001)
        } else if rb.bone_hash == h_root {
            rb.s_def
        } else {
            live_base_from_map(live_map.as_deref(), rb.bone_idx)
                .map(|(_, s)| s)
                .unwrap_or(rb.s_def)
        };
        let dst = pose_buf + (slot as usize) * 0x30;
        let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
        let s_w = unsafe { rd::<f32>(dst + 0x2C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [q_final.x, q_final.y, q_final.z, q_final.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_final.x, t_final.y, t_final.z, t_w]);
            std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [s_out.x, s_out.y, s_out.z, s_w]);
        }
        note_written_in_map(live_map.as_deref_mut(), rb.bone_idx, t_final, s_out);
    }

    // Drive full limb corrective rigs (shoulder/thigh twist roll, elbow/knee hinge guards + volume
    // helpers, wrist roll, foot/toe helpers) while preserving every live VICBBE/OBody morph scale!
    unsafe {
        apply_limb_helpers(
            actor,
            pose_buf,
            remap_base,
            total_bones,
            active_slots,
            live_map.as_deref_mut(),
        );
    }
    drop(live_guard);

    // Fallback jaw/chin pose ONLY for generic peds without FaceEngine `FacialTranslation` DOFs.
    // For Mandy & hero peds, `hook_expr_process_all` (`0x14011B580`) drives Rockstar's native
    // `FaceEngine` expressions (`FacialTranslation` -> lips, jaw, teeth, tongue, AND GPU MorphShapes)
    // directly so bones and morph blendshapes stay 100% synchronized.
    let actor_giving_oral = (actor_idx == 1 && st.oral_role.female_gives_oral())
        || (actor_idx == 0 && st.oral_role.male_gives_oral());
    if actor_giving_oral && EXPR_DOF_MATCHES[actor_idx].load(Ordering::Relaxed) == 0 {
        let mouth_open = st.prev_oral_mouth_open + (st.oral_mouth_open - st.prev_oral_mouth_open) * smoothstep(blend);
        if mouth_open > 0.005 {
            unsafe {
                apply_oral_mouth_pose(
                    actor,
                    mouth_open,
                    actor_idx == 0 && st.oral_role.male_gives_oral(),
                    st.time_secs,
                    pose_buf,
                    remap_base,
                    total_bones,
                    active_slots,
                );
            }
        }
    }

    // Apply male erection pose directly onto attached drawable `MH_C_PenisBase..Tip` part bones:
    // right after `0x144DA5740` fills `[pose_buf + slot*0x30]` with `bodygenitalsgen_mr1`'s fresh
    // bind pose, rotate each shaft bone around sagittal `+Z` and apply length/girth scale.
    if from_fresh_pose && actor_idx == 0 && ERECT_ENABLED.load(Ordering::Relaxed) && !actor.penis_bones.is_empty() {
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        for (pi, pb) in actor.penis_bones.iter().enumerate() {
            if pb.bone_idx < 0 || pb.bone_idx >= total_bones {
                continue;
            }
            let slot = unsafe { rd::<i16>(remap_base + (pb.bone_idx as usize) * 2) }.unwrap_or(-1);
            if slot < 0 || (slot as i32) >= active_slots {
                continue;
            }
            let dst = pose_buf + (slot as usize) * 0x30;
            let q_cur_raw = unsafe { rd::<[f32; 4]>(dst) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let s_cur_raw = unsafe { rd::<[f32; 4]>(dst + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
            let q_cur = Quat::new(q_cur_raw[0], q_cur_raw[1], q_cur_raw[2], q_cur_raw[3]).normalize();
            let total_bend = (st.stage_penis_bend_deg + st.penis_bend_deg).clamp(-45.0, 55.0);
            let deg = pb.lift_deg + if pb.takes_bend { total_bend } else { 0.0 };
            let q_erect = q_cur.mul(Quat::from_axis_angle(z_axis, deg.to_radians())).normalize();
            let written_sx = s_cur_raw[0] * pb.scale[0];
            if pi == 0 && written_sx.is_finite() && written_sx > 0.25 {
                LAST_WRITTEN_PENIS_SX_BITS.store(written_sx.to_bits(), Ordering::Release);
            }
            unsafe {
                std::ptr::write_unaligned(dst as *mut [f32; 4], [q_erect.x, q_erect.y, q_erect.z, q_erect.w]);
                std::ptr::write_unaligned(
                    (dst + 0x20) as *mut [f32; 4],
                    [
                        written_sx,
                        s_cur_raw[1] * pb.scale[1],
                        s_cur_raw[2] * pb.scale[2],
                        0.0,
                    ],
                );
            }
        }
    } else if from_fresh_pose && actor_idx == 0 {
        LAST_WRITTEN_PENIS_SX_BITS.store(1.0f32.to_bits(), Ordering::Release);
    }
}

/// Fallback `part0` jaw/chin/tongue pose used ONLY if a generic NPC has no FaceEngine expression DOFs.
unsafe fn apply_oral_mouth_pose(
    actor: &ActorPoseSlot,
    open: f32,
    is_male_oral: bool,
    anim_t: f32,
    pose_buf: usize,
    remap_base: usize,
    total_bones: i32,
    active_slots: i32,
) {
    let rig = &actor.oral_rig;
    let w = open.clamp(0.0, 1.5);

    let slot_of = |bone_idx: i32| -> Option<usize> {
        if bone_idx < 0 || bone_idx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bone_idx as usize) * 2) }.unwrap_or(-1);
        if s >= 0 && (s as i32) < active_slots { Some(s as usize) } else { None }
    };

    // 1) Primary jaw hinge: `FB_Jaw` (`0x067C_5ECA`). Verified from `packs.rpf @ 0x45417010`.
    if let Some(jaw) = rig.fb_jaw {
        if let Some(slot) = slot_of(jaw.bone_idx) {
            let dst = pose_buf + slot * 0x30;
            let q_open = jaw.q_def.mul(Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), (28.0 * w).to_radians())).normalize();
            let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
            unsafe {
                std::ptr::write_unaligned(dst as *mut [f32; 4], [q_open.x, q_open.y, q_open.z, q_open.w]);
                std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [jaw.t_def.x, jaw.t_def.y, jaw.t_def.z, t_w]);
            }
        }
    }

    // 2) `BM_Chin` drop.
    if let Some(chin) = rig.bm_chin {
        if let Some(slot) = slot_of(chin.bone_idx) {
            let dst = pose_buf + slot * 0x30;
            let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
            let t_new = chin.t_def.add(Vec3::new(-0.026 * w, -0.008 * w, 0.0));
            unsafe {
                std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_new.x, t_new.y, t_new.z, t_w]);
            }
        }
    }

    // 3) Subtle sucked-in cheek contour (`BM_L/R_Cheek`).
    for (cheek_opt, z_sign) in [(rig.bm_l_cheek, -1.0f32), (rig.bm_r_cheek, 1.0f32)] {
        if let Some(ch) = cheek_opt {
            if let Some(slot) = slot_of(ch.bone_idx) {
                let dst = pose_buf + slot * 0x30;
                let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
                let t_new = ch.t_def.add(Vec3::new(-0.004 * w, 0.004 * w, z_sign * 0.006 * w));
                unsafe {
                    std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_new.x, t_new.y, t_new.z, t_w]);
                }
            }
        }
    }

    // 4) Position tongue (`FB_Tongue01..03`): relax downward during female-to-male oral,
    //    or pulse rhythmically forward (+Y) during male-to-female cunnilingus / facesitting.
    let lick_fwd = if is_male_oral {
        (0.004 + 0.007 * (0.5 + 0.5 * (anim_t * 7.5).sin())) * w
    } else {
        0.0
    };
    for tg in &rig.tongues {
        if let Some(slot) = slot_of(tg.bone_idx) {
            let dst = pose_buf + slot * 0x30;
            let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
            let t_new = tg.t_def.add(Vec3::new(-0.004 * w, lick_fwd, 0.0));
            unsafe {
                std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_new.x, t_new.y, t_new.z, t_w]);
            }
        }
    }
}

/// Detour of `crExpressions::ProcessAll(exprs, frame_proxy, ctx, scratch, mode_tag, extra)` (`0x14011B580`).
/// Lock-free hot path: injects verified `FaceEngine` `FacialTranslation` (`0x364D_3BDB`) DOFs into
/// BOTH Jason's (`ACTOR_SKEL[0]`) and Mandy's (`ACTOR_SKEL[1]`) live `crFrame` (`[frame_proxy + 0x20]`),
/// then lets Rockstar's native `FaceEngine` evaluate all eyelids, brows, lips, cheeks, jaw, teeth,
/// tongue, wrinkles, and GPU `MorphShape` blendshapes automatically.
pub extern "system" fn hook_expr_process_all(
    exprs: usize,
    frame_proxy: usize,
    ctx: usize,
    scratch: usize,
    mode_tag: u32,
    extra: usize,
) -> usize {
    if ACTIVE.load(Ordering::Acquire) && is_valid_ptr(frame_proxy) {
        let skel = unsafe { rd::<usize>(frame_proxy + 0x08) }.unwrap_or(0);
        if skel != 0 {
            let a0 = ACTOR_SKEL[0].load(Ordering::Relaxed);
            let a1 = ACTOR_SKEL[1].load(Ordering::Relaxed);
            if skel == a0 {
                let now = crate::now_ms();
                let hits = unsafe { crate::face::inject_actor_facial_dofs(frame_proxy, 0, now) };
                if hits > 0 {
                    EXPR_DOF_MATCHES[0].fetch_add(hits as u64, Ordering::Relaxed);
                }
            } else if skel == a1 {
                let now = crate::now_ms();
                let hits = unsafe { crate::face::inject_actor_facial_dofs(frame_proxy, 1, now) };
                EXPR_HITS.fetch_add(1, Ordering::Relaxed);
                if hits > 0 {
                    EXPR_DOF_MATCHES[1].fetch_add(hits as u64, Ordering::Relaxed);
                }
            }
        }
    }

    let orig_addr = ORIG_EXPR_PROCESS_ALL.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "system" fn(usize, usize, usize, usize, u32, usize) -> usize =
            unsafe { std::mem::transmute(orig_addr) };
        orig(exprs, frame_proxy, ctx, scratch, mode_tag, extra)
    } else {
        0
    }
}

/// Drives shoulder twist distribution (`RB_L/R_Shoulder01..03`), elbow hinge volume preservation
/// & anatomical joint-limit clamping (`SKEL_L/R_Forearm`, `MH_L/R_Elbow*`, `BM_L/R_Forearm`),
/// thigh/hip twist (`RB_L/R_Thigh01..03`, `RB_L/R_Hip`, `RB_L/R_ThighRoll`), knee hinge helpers
/// & anti-hyperextension (`SKEL_L/R_Calf`, `MH_L/R_Knee*`, `BM_L/R_Calf`), forearm/wrist twist
/// (`RB_L/R_Wrist03..01`, `MH_L/R_Wrist`), toe/ankle helpers, and resets stale footwear/hand helpers
/// — while preserving every live VICBBE / OBody bone morph scale from `live_map`.
unsafe fn apply_limb_helpers(
    actor: &ActorPoseSlot,
    pose_buf: usize,
    remap_base: usize,
    total_bones: i32,
    active_slots: i32,
    mut live_map: Option<&mut std::collections::HashMap<i32, LiveBase>>,
) {
    let mut write_local_qt = |def: BreastBoneDef, q: Quat, t_delta: Vec3| {
        if def.bone_idx < 0 || def.bone_idx >= total_bones {
            return;
        }
        let slot = unsafe { rd::<i16>(remap_base + (def.bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            return;
        }
        let (base_t, base_s) = live_base_from_map(live_map.as_deref(), def.bone_idx)
            .map(|(t, s)| {
                let t_ok = if t.sub(def.t_def).len_sq() < 0.0025 { t } else { def.t_def };
                (t_ok, s)
            })
            .unwrap_or((def.t_def, def.s_def));
        let t_out = base_t.add(t_delta);
        let s_out = base_s;
        let dst = pose_buf + (slot as usize) * 0x30;
        let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
        let s_w = unsafe { rd::<f32>(dst + 0x2C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [q.x, q.y, q.z, q.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_out.x, t_out.y, t_out.z, t_w]);
            std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [s_out.x, s_out.y, s_out.z, s_w]);
        }
        note_written_in_map(live_map.as_deref_mut(), def.bone_idx, t_out, s_out);
    };

    let write_bone_q = |bone_idx: i32, q: Quat| {
        if bone_idx < 0 || bone_idx >= total_bones {
            return;
        }
        let slot = unsafe { rd::<i16>(remap_base + (bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            return;
        }
        let dst = pose_buf + (slot as usize) * 0x30;
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [q.x, q.y, q.z, q.w]);
        }
    };

    let read_local_q = |bone_idx: i32| -> Option<Quat> {
        if bone_idx < 0 || bone_idx >= total_bones {
            return None;
        }
        let slot = unsafe { rd::<i16>(remap_base + (bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            return None;
        }
        let raw = unsafe { rd::<[f32; 4]>(pose_buf + (slot as usize) * 0x30)? };
        Some(Quat::new(raw[0], raw[1], raw[2], raw[3]).normalize())
    };

    // 1) Reset stale vanilla footwear/heel/phone/idle helper bones to clean bind pose (preserving morph scale).
    for &def in &actor.limb_helpers.reset_helpers {
        write_local_qt(def, def.q_def, Vec3::ZERO);
    }

    let axis_x = Vec3::new(1.0, 0.0, 0.0);
    let axis_z = Vec3::new(0.0, 0.0, 1.0);

    // 2) Upper-arm shoulder twist distribution (`RB_L/R_Shoulder01..03`).
    for sh_opt in &actor.limb_helpers.shoulders {
        let Some(sh) = sh_opt else { continue };
        let Some(q_ua) = read_local_q(sh.upper_arm_idx) else { continue };
        let dq_ua = sh.upper_arm_q_def.conj().mul(q_ua).normalize();
        let twist_x = extract_twist_x_rad(dq_ua).clamp(-2.35, 2.35);
        let q_tw = Quat::from_axis_angle(axis_x, twist_x);
        let q_swing = dq_ua.mul(q_tw.conj()).normalize();
        let q_deltoid_pre = Quat::IDENTITY.slerp(q_swing.conj(), 0.18);
        let q_deltoid_post = q_tw.conj().mul(q_deltoid_pre).mul(q_tw).normalize();
        if let Some(b) = sh.shoulder01 {
            let q = b.q_def.mul(q_deltoid_post).mul(Quat::from_axis_angle(axis_x, -0.75 * twist_x)).normalize();
            write_local_qt(b, q, Vec3::ZERO);
        }
        if let Some(b) = sh.shoulder02 {
            let q = b.q_def.mul(Quat::from_axis_angle(axis_x, -0.50 * twist_x)).normalize();
            write_local_qt(b, q, Vec3::ZERO);
        }
        if let Some(b) = sh.shoulder03 {
            let q = b.q_def.mul(Quat::from_axis_angle(axis_x, -0.25 * twist_x)).normalize();
            write_local_qt(b, q, Vec3::ZERO);
        }
    }

    // 3) Elbow anatomical hinge guard (`SKEL_L/R_Forearm`) + half-angle volume preservation (`MH_*_Elbow*`).
    for el_opt in &actor.limb_helpers.elbows {
        let Some(el) = el_opt else { continue };
        let Some(q_fa) = read_local_q(el.forearm_idx) else { continue };
        let (q_fa_fixed, flex_z, changed) = clamp_elbow_hinge_local(el.forearm_q_def, q_fa);
        if changed {
            write_bone_q(el.forearm_idx, q_fa_fixed);
        }
        let flex_pos = (flex_z / 1.80).clamp(0.0, 1.0);
        if let Some(b) = el.bm_forearm {
            write_local_qt(b, b.q_def, Vec3::ZERO);
        }
        if let Some(b) = el.elbow_upper {
            let q = b.q_def.mul(Quat::from_axis_angle(axis_z, 0.45 * flex_z)).normalize();
            write_local_qt(b, q, Vec3::new(0.0, -0.006 * flex_pos, 0.0));
        }
        if let Some(b) = el.elbow_crease {
            let q = b.q_def.mul(Quat::from_axis_angle(axis_z, 0.50 * flex_z)).normalize();
            write_local_qt(b, q, Vec3::new(0.0, 0.005 * flex_pos, 0.0));
        }
        if let Some(b) = el.elbow_lower {
            let q = b.q_def.mul(Quat::from_axis_angle(axis_z, -0.38 * flex_z)).normalize();
            write_local_qt(b, q, Vec3::ZERO);
        }
        if let Some(b) = el.outer_elbow {
            let q = b.q_def.mul(Quat::from_axis_angle(axis_z, -0.45 * flex_z)).normalize();
            write_local_qt(b, q, Vec3::ZERO);
        }
        if let Some(b) = el.inner_elbow {
            let q = b.q_def.mul(Quat::from_axis_angle(axis_z, -0.45 * flex_z)).normalize();
            write_local_qt(b, q, Vec3::ZERO);
        }
    }

    // 4) Thigh/hip axial twist distribution (`RB_L/R_Thigh01..03`, `RB_L/R_Hip`, `RB_L/R_ThighRoll`).
    for th_opt in &actor.limb_helpers.thighs {
        let Some(th) = th_opt else { continue };
        let Some(q_th) = read_local_q(th.thigh_idx) else { continue };
        let dq_th = th.thigh_q_def.conj().mul(q_th).normalize();
        let twist_x = extract_twist_x_rad(dq_th).clamp(-1.90, 1.90);
        let q_tw = Quat::from_axis_angle(axis_x, twist_x);
        let q_swing = dq_th.mul(q_tw.conj()).normalize();
        let q_hip_pre = Quat::IDENTITY.slerp(q_swing.conj(), 0.22);
        let q_hip_post = q_tw.conj().mul(q_hip_pre).mul(q_tw).normalize();
        if let Some(b) = th.thigh01 {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_x, -0.75 * twist_x)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = th.thigh_roll {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_x, -0.75 * twist_x)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = th.hip {
            let q = b.q_def.mul(q_hip_post).mul(Quat::from_axis_angle(axis_x, -0.75 * twist_x)).normalize();
            write_local_qt(b, q, Vec3::ZERO);
        }
        if let Some(b) = th.thigh02 {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_x, -0.50 * twist_x)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = th.thigh03 {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_x, -0.25 * twist_x)).normalize(), Vec3::ZERO);
        }
    }

    // 5) Knee anatomical hinge guard (`SKEL_L/R_Calf`) + half-angle patella/crease helpers.
    for kn_opt in &actor.limb_helpers.knees {
        let Some(kn) = kn_opt else { continue };
        let Some(q_cf) = read_local_q(kn.calf_idx) else { continue };
        let dq_cf = kn.calf_q_def.conj().mul(q_cf).normalize();
        let raw_flex_z = extract_twist_z_rad(dq_cf);
        let q_off = dq_cf.mul(Quat::from_axis_angle(axis_z, -raw_flex_z)).normalize();
        let flex_z = raw_flex_z.clamp(-2.50, 0.12);
        let q_off_clamped = clamp_quat_angle(q_off, 0.26);
        let dq_fixed = q_off_clamped.mul(Quat::from_axis_angle(axis_z, flex_z)).normalize();
        if (raw_flex_z - flex_z).abs() > 0.01 || q_off.w.abs() < 0.991 {
            write_bone_q(kn.calf_idx, kn.calf_q_def.mul(dq_fixed).normalize());
        }
        if let Some(b) = kn.bm_calf {
            write_local_qt(b, b.q_def, Vec3::ZERO);
        }
        if let Some(b) = kn.knee {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_z, -0.50 * flex_z)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = kn.knee_crease {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_z, -0.35 * flex_z)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = kn.knee_rear {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_z, 0.45 * flex_z)).normalize(), Vec3::ZERO);
        }
    }

    // 6) Distribute SKEL_L/R_Hand forearm pronation/supination twist across RB_*_Wrist03..01 & MH_*_Wrist.
    for w_opt in &actor.limb_helpers.wrists {
        let Some(w) = w_opt else { continue };
        let Some(q_hand) = read_local_q(w.hand_idx) else { continue };
        let dq = w.hand_q_def.conj().mul(q_hand).normalize();
        let twist = extract_twist_x_rad(dq);
        if let Some(b) = w.wrist03 {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_x, twist * 0.25)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = w.wrist02 {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_x, twist * 0.50)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = w.wrist01 {
            write_local_qt(b, b.q_def.mul(Quat::from_axis_angle(axis_x, twist * 0.75)).normalize(), Vec3::ZERO);
        }
        if let Some(b) = w.mh_wrist {
            write_local_qt(b, b.q_def.mul(Quat::IDENTITY.slerp(dq, 0.50)).normalize(), Vec3::ZERO);
        }
    }

    // 7) Sync sibling BM_L/R_Toe with SKEL_L/R_Toe0 and blend BM_L/R_AnkleCounter with SKEL_L/R_Foot.
    for f_opt in &actor.limb_helpers.feet {
        let Some(f) = f_opt else { continue };
        if let (Some(bm_toe), Some(q_toe0)) = (f.bm_toe, read_local_q(f.toe0_idx)) {
            let dq_toe = f.toe0_q_def.conj().mul(q_toe0).normalize();
            write_local_qt(bm_toe, bm_toe.q_def.mul(dq_toe).normalize(), Vec3::ZERO);
        }
        if let (Some(ankle_c), Some(q_foot)) = (f.ankle_counter, read_local_q(f.foot_idx)) {
            let dq_foot = f.foot_q_def.conj().mul(q_foot).normalize();
            write_local_qt(ankle_c, ankle_c.q_def.mul(Quat::IDENTITY.slerp(dq_foot, 0.50)).normalize(), Vec3::ZERO);
        }
    }
}

/// Lock-free pre-`orig` probe reading post-`vi_body.dll` (VICBBE / OBody) external bone multipliers
/// right before `crSkeleton::PoseAndUpdateFused` resets `pose_buf` for the new frame.
unsafe fn capture_external_body_scales(skel: usize, actor_idx: usize) {
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let remap_base = pose_buf + (active_slots as usize) * 0x60 + 0x30;
    let read_scale = |bone_idx: i32| -> Option<[f32; 3]> {
        if bone_idx < 0 || bone_idx >= total_bones {
            return None;
        }
        let slot = unsafe { rd::<i16>(remap_base + (bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            return None;
        }
        let s = unsafe { rd::<[f32; 3]>(pose_buf + (slot as usize) * 0x30 + 0x20)? };
        if s.iter().all(|v| v.is_finite() && *v >= 0.20 && *v <= 5.0) {
            Some(s)
        } else {
            None
        }
    };
    let smooth_store = |slot: &AtomicU32, sample: f32, lo: f32, hi: f32| {
        let clamped = sample.clamp(lo, hi);
        let prev = f32::from_bits(slot.load(Ordering::Relaxed));
        let next = if prev.is_finite() && prev >= lo && prev <= hi {
            prev * 0.75 + clamped * 0.25
        } else {
            clamped
        };
        slot.store(next.to_bits(), Ordering::Relaxed);
    };

    if actor_idx == 0 {
        let pbase = SCALE_PROBE_IDX[0].load(Ordering::Acquire);
        if let Some(s) = read_scale(pbase) {
            let written_sx = f32::from_bits(LAST_WRITTEN_PENIS_SX_BITS.load(Ordering::Acquire)).max(0.25);
            let base_girth = if ERECT_ENABLED.load(Ordering::Relaxed) { 1.15 } else { 1.0 };
            smooth_store(&EXT_PENIS_LEN_BITS, s[0] / written_sx, 0.45, 3.0);
            smooth_store(&EXT_PENIS_GIRTH_BITS, s[1].max(s[2]) / base_girth, 0.50, 2.5);
        }
        if let Some(s) = read_scale(SCALE_PROBE_IDX[9].load(Ordering::Acquire)) {
            smooth_store(&EXT_M_CHEST_BITS, s[0].max(s[1]).max(s[2]), 0.65, 2.20);
        }
        if let Some(s) = read_scale(SCALE_PROBE_IDX[10].load(Ordering::Acquire)) {
            smooth_store(&EXT_M_ARM_BITS, s[0].max(s[1]).max(s[2]), 0.75, 1.80);
        }
        if let Some(s) = read_scale(SCALE_PROBE_IDX[11].load(Ordering::Acquire)) {
            smooth_store(&EXT_M_WAIST_BITS, s[1].max(s[2]), 0.65, 2.20);
        }
        if let Some(s) = read_scale(SCALE_PROBE_IDX[12].load(Ordering::Acquire)) {
            smooth_store(&EXT_M_THIGH_BITS, s[1].max(s[2]), 0.65, 2.20);
        }
    } else if actor_idx == 1 {
        // Read radial/max axes (`max(s[1], s[2])` / `max(s[0], s[1], s[2])`) so GTA 6 `RIG0`
        // presets (`CBBE Curvy`, `Bombshell`, `Thick`, etc.) are captured accurately even when
        // `s[0]` stays ~1.0 or shrinks on `BM_L_Thigh`!
        if let Some(s) = read_scale(SCALE_PROBE_IDX[1].load(Ordering::Acquire)) {
            smooth_store(&EXT_BUTT_SCALE_BITS, s[0].max(s[1]).max(s[2]), 0.60, 2.50);
        }
        let th_a = read_scale(SCALE_PROBE_IDX[2].load(Ordering::Acquire)).map(|s| s[1].max(s[2]));
        let th_b = read_scale(SCALE_PROBE_IDX[5].load(Ordering::Acquire)).map(|s| s[1].max(s[2]));
        if let Some(th) = match (th_a, th_b) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        } {
            smooth_store(&EXT_THIGH_SCALE_BITS, th, 0.60, 2.50);
        }
        let w_a = read_scale(SCALE_PROBE_IDX[3].load(Ordering::Acquire)).map(|s| s[1].max(s[2]));
        let w_b = read_scale(SCALE_PROBE_IDX[6].load(Ordering::Acquire)).map(|s| s[1].max(s[2]));
        if let Some(w) = match (w_a, w_b) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        } {
            smooth_store(&EXT_WAIST_SCALE_BITS, w, 0.60, 2.50);
        }
        let br_a = read_scale(SCALE_PROBE_IDX[4].load(Ordering::Acquire)).map(|s| s[0].max(s[1]).max(s[2]));
        let br_b = read_scale(SCALE_PROBE_IDX[7].load(Ordering::Acquire)).map(|s| s[0].max(s[1]).max(s[2]));
        if let Some(br) = match (br_a, br_b) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        } {
            smooth_store(&EXT_BREAST_SCALE_BITS, br, 0.60, 2.50);
        }
        if let Some(s) = read_scale(SCALE_PROBE_IDX[8].load(Ordering::Acquire)) {
            smooth_store(&EXT_HIP_SCALE_BITS, s[1].max(s[2]), 0.60, 2.50);
        }
    }
}

/// Live `RIG0` + `vi_body` extended scales `(hip_f, m_chest, m_arm, m_waist, m_thigh)`.
#[inline]
fn live_extended_body_scales() -> (f32, f32, f32, f32, f32) {
    (
        f32::from_bits(EXT_HIP_SCALE_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_M_CHEST_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_M_ARM_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_M_WAIST_BITS.load(Ordering::Relaxed)),
        f32::from_bits(EXT_M_THIGH_BITS.load(Ordering::Relaxed)),
    )
}

/// Computes a smooth world-space clearance separation applied to `actor0` (and straddling vertical
/// lift on `actor1`) when GTA 6 `RIG0` or `vi_body` enlarges either actor's chest/breasts, hips,
/// glutes, thighs, waist, or penis — active across ALL modes including Foreplay (prevents chest-in-chest
/// squishing on Standing Kiss / Standing Face-to-Face and thigh sinking on Cowgirl!).
fn compute_morph_separation_world(st: &DriverState) -> Vec3 {
    if !AUTO_SIZE_ALIGN_ENABLED.load(Ordering::Relaxed) {
        MORPH_SEP_SMOOTH_BITS.store(0, Ordering::Relaxed);
        MORPH_LIFT_Z_BITS.store(0, Ordering::Relaxed);
        for s in &MORPH_SEP_WORLD_BITS {
            s.store(0, Ordering::Relaxed);
        }
        return Vec3::ZERO;
    }
    let (Some(p0), Some(p1)) = (actor_pelvis_world(0), actor_pelvis_world(1)) else {
        return Vec3::ZERO;
    };
    let (penis_len, _girth, butt, thigh, waist, breast) = live_external_scales();
    let (hip_f, m_chest, _m_arm, m_waist, m_thigh) = live_extended_body_scales();
    let in_cabin = matches!(st.car_constraint, Some(CarSceneConstraint::Cabin(_)));

    let raw_sep = if matches!(st.contact_mode, ContactMode::Foreplay | ContactMode::None) {
        (breast - 1.0).max(0.0) * 0.026
            + (m_chest - 1.0).max(0.0) * 0.020
            + (waist - 1.0).max(0.0) * 0.012
    } else if st.oral_role.female_gives_oral() || st.contact_mode == ContactMode::Oral {
        (breast - 1.0).max(0.0) * 0.008 + (penis_len - 1.0).max(0.0) * 0.008
    } else {
        (butt - 1.0).max(0.0) * 0.018
            + (thigh - 1.0).max(0.0) * 0.014
            + (waist - 1.0).max(0.0) * 0.010
            + (penis_len - 1.0).max(0.0) * 0.008
    };
    let cap = if in_cabin {
        0.020
    } else if st.oral_role.female_gives_oral() || st.contact_mode == ContactMode::Oral {
        0.012
    } else if matches!(st.contact_mode, ContactMode::Foreplay | ContactMode::None) {
        0.040
    } else {
        0.032
    };
    let target_sep = raw_sep.clamp(0.0, cap);

    // Smooth vertical straddling lift on Actor 1 when riding on top of Actor 0 (`p1.z > p0.z + 0.04`,
    // e.g. Cowgirl / Reverse Cowgirl) matching `BakedPlayback` so thicker thighs/glutes rest ON TOP
    // of his lap without detaching pelvic contact!
    let _ = (hip_f, m_waist, m_thigh);
    let d_xy_sq = (p0.x - p1.x).powi(2) + (p0.y - p1.y).powi(2);
    let target_lift_z = if !in_cabin && (p1.z - p0.z) > 0.04 && d_xy_sq < 0.09 {
        ((butt - 1.0).max(0.0) * 0.016 + (thigh - 1.0).max(0.0) * 0.016).clamp(0.0, 0.028)
    } else {
        0.0
    };
    let prev_lz = f32::from_bits(MORPH_LIFT_Z_BITS.load(Ordering::Relaxed));
    let lift_z = if prev_lz.is_finite() { prev_lz * 0.85 + target_lift_z * 0.15 } else { target_lift_z };
    MORPH_LIFT_Z_BITS.store(lift_z.to_bits(), Ordering::Relaxed);

    let prev = f32::from_bits(MORPH_SEP_SMOOTH_BITS.load(Ordering::Relaxed));
    let sep = if prev.is_finite() { prev * 0.85 + target_sep * 0.15 } else { target_sep };
    MORPH_SEP_SMOOTH_BITS.store(sep.to_bits(), Ordering::Relaxed);
    if sep < 0.0015 {
        for s in &MORPH_SEP_WORLD_BITS {
            s.store(0, Ordering::Relaxed);
        }
        return Vec3::ZERO;
    }

    let mut dir = Vec3::new(p0.x - p1.x, p0.y - p1.y, 0.0);
    let len_sq = dir.len_sq();
    if len_sq < 0.000225 {
        return Vec3::ZERO;
    }
    dir = dir.scale(sep / len_sq.sqrt());
    MORPH_SEP_WORLD_BITS[0].store(dir.x.to_bits(), Ordering::Relaxed);
    MORPH_SEP_WORLD_BITS[1].store(dir.y.to_bits(), Ordering::Relaxed);
    MORPH_SEP_WORLD_BITS[2].store(dir.z.to_bits(), Ordering::Relaxed);
    dir
}

#[inline]
fn cached_morph_separation_world() -> Vec3 {
    Vec3::new(
        f32::from_bits(MORPH_SEP_WORLD_BITS[0].load(Ordering::Relaxed)),
        f32::from_bits(MORPH_SEP_WORLD_BITS[1].load(Ordering::Relaxed)),
        f32::from_bits(MORPH_SEP_WORLD_BITS[2].load(Ordering::Relaxed)),
    )
}

#[inline]
fn actor_morph_offset_world(actor_idx: usize) -> Vec3 {
    if actor_idx == 0 {
        cached_morph_separation_world()
    } else {
        let lz = f32::from_bits(MORPH_LIFT_Z_BITS.load(Ordering::Relaxed));
        Vec3::new(0.0, 0.0, if lz.is_finite() { lz } else { 0.0 })
    }
}

/// Real-time 3D coupled spring-damper breast physics for actor 1 (`SEC_L/R_Full_Breast` + `SEC_L/R_Mid_Breast`).
/// Runs immediately after `rebuild_object_matrices_exact` so it reads live posed `obj[BM_L/R_Breast]`
/// orientation/position, integrates inertial thrust acceleration + posture gravity delta once per frame,
/// and updates both local `pose_buf` and `obj_base` for the 4 `SEC_*_Breast` bones.
unsafe fn apply_breast_physics(skel: usize, st: &mut DriverState) {
    let strength = BREAST_JIGGLE_STRENGTH.load(Ordering::Relaxed) as f32 * 0.01;
    if strength <= 0.0 {
        return;
    }
    let breast_rig = match st.actors[1].as_ref() {
        Some(a) if a.skel == skel => a.breast_rig,
        _ => return,
    };
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }

    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let dt = st.last_dt_secs.clamp(0.004, 0.05);
    let sim_frame = st.sim_frame;

    // Slight natural L/R frequency asymmetry so both breasts don't move identically in lockstep.
    let params = [(14.5f32, 0.23f32, 18.5f32, 0.20f32), (15.3f32, 0.22f32, 19.2f32, 0.19f32)];
    let axis_x = Vec3::new(1.0, 0.0, 0.0);
    let axis_z = Vec3::new(0.0, 0.0, 1.0);
    let world_g = Vec3::new(0.0, 0.0, -9.81);
    let rest_g_local = Vec3::new(-9.81, 0.0, 0.0);
    let preserve_morphs = PRESERVE_BODY_MORPHS.load(Ordering::Relaxed);
    let mut live_guard = if preserve_morphs { LIVE_BASE.lock().ok() } else { None };
    let mut live_map = live_guard
        .as_mut()
        .and_then(|g| g[1].as_mut().filter(|a| a.skel == skel))
        .map(|a| &mut a.bones);

    for side_idx in 0..2 {
        let Some(rig) = breast_rig[side_idx] else { continue };
        if rig.bm_idx < 0
            || rig.bm_idx >= total_bones
            || rig.full.bone_idx < 0
            || rig.full.bone_idx >= total_bones
            || rig.mid.bone_idx < 0
            || rig.mid.bone_idx >= total_bones
        {
            continue;
        }
        let bm_slot = unsafe { rd::<i16>(remap_base + (rig.bm_idx as usize) * 2) }.unwrap_or(-1);
        let full_slot = unsafe { rd::<i16>(remap_base + (rig.full.bone_idx as usize) * 2) }.unwrap_or(-1);
        let mid_slot = unsafe { rd::<i16>(remap_base + (rig.mid.bone_idx as usize) * 2) }.unwrap_or(-1);
        if bm_slot < 0
            || full_slot < 0
            || mid_slot < 0
            || (bm_slot as i32) >= active_slots
            || (full_slot as i32) >= active_slots
            || (mid_slot as i32) >= active_slots
        {
            continue;
        }

        let bm_ptr = obj_base + (bm_slot as usize) * 0x30;
        let bq_r = unsafe { rd::<[f32; 4]>(bm_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let bt_r = unsafe { rd::<[f32; 4]>(bm_ptr + 0x10) }.unwrap_or([0.0; 4]);
        let bs_r = unsafe { rd::<[f32; 4]>(bm_ptr + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
        let q_bm = Quat::new(bq_r[0], bq_r[1], bq_r[2], bq_r[3]).normalize();
        let t_bm = Vec3::new(bt_r[0], bt_r[1], bt_r[2]);
        let s_bm = Vec3::new(bs_r[0], bs_r[1], bs_r[2]);
        if !t_bm.x.is_finite() || !t_bm.y.is_finite() || !t_bm.z.is_finite() {
            continue;
        }

        let spring = &mut st.breast_phys.sides[side_idx];
        if !spring.initialized {
            spring.initialized = true;
            spring.last_sim_frame = sim_frame;
            spring.prev_pos = t_bm;
            spring.prev_vel = Vec3::ZERO;
            spring.acc_filt = Vec3::ZERO;
        } else if spring.last_sim_frame != sim_frame {
            spring.last_sim_frame = sim_frame;
            let dp = t_bm.sub(spring.prev_pos);
            spring.prev_pos = t_bm;
            if dp.len_sq() > 0.09 {
                // Stage switch or teleport — zero transient velocity spike cleanly.
                spring.prev_vel = Vec3::ZERO;
                spring.acc_filt = spring.acc_filt.scale(0.3);
            } else {
                let raw_vel = dp.scale(1.0 / dt);
                let mut raw_acc = raw_vel.sub(spring.prev_vel).scale(1.0 / dt);
                let acc_mag = raw_acc.len_sq().sqrt();
                if acc_mag > 42.0 {
                    raw_acc = raw_acc.scale(42.0 / acc_mag);
                }
                spring.prev_vel = raw_vel;
                spring.acc_filt = spring.acc_filt.lerp(raw_acc, 0.55);
            }

            let q_bm_inv = q_bm.conj();
            let a_inert_local = q_bm_inv.rotate_vec(spring.acc_filt.scale(-1.0));
            let dg_local = q_bm_inv.rotate_vec(world_g).sub(rest_g_local);
            let drive_local = a_inert_local.scale(1.65).add(dg_local.scale(0.18));
            let (wf, zf, wm, zm) = params[side_idx];
            spring.step(drive_local, dt, wf, zf, wm, zm);
        }

        let df = spring.full_x.scale(strength);
        let dm = spring.mid_x.scale(strength);

        // Verified right-handed `SEC_*_Breast` axes: +X = UP, +Y = OUTWARD (nipple), +Z = LATERAL.
        // Bounce UP (+dx) rotates around -Z; lateral sway (+dz) rotates around +X.
        let mut write_bone = |def: BreastBoneDef,
                              slot: usize,
                              d: Vec3,
                              rot_z_gain: f32,
                              rot_x_gain: f32,
                              max_rot_z: f32,
                              max_rot_x: f32,
                              t_gain: f32,
                              pq: Quat,
                              pt: Vec3,
                              ps: Vec3|
         -> (Quat, Vec3, Vec3) {
            let pitch_z = (-d.x * rot_z_gain).clamp(-max_rot_z, max_rot_z);
            let yaw_x = (d.z * rot_x_gain).clamp(-max_rot_x, max_rot_x);
            let q_delta = Quat::from_axis_angle(axis_z, pitch_z)
                .mul(Quat::from_axis_angle(axis_x, yaw_x))
                .normalize();
            let lq = def.q_def.mul(q_delta).normalize();
            // Base = live morphed translation/scale (VICBBE / OBody breast shape), not the bind pose.
            let (base_t, base_s) =
                live_base_from_map(live_map.as_deref(), def.bone_idx).unwrap_or((def.t_def, def.s_def));
            let lt = base_t.add(Vec3::new(d.x * t_gain, d.y * t_gain, d.z * (t_gain * 0.85)));
            let ls = base_s;
            note_written_in_map(live_map.as_deref_mut(), def.bone_idx, lt, ls);

            let local_ptr = pose_buf + slot * 0x30;
            let t_w = unsafe { rd::<f32>(local_ptr + 0x1C) }.unwrap_or(0.0);
            let s_w = unsafe { rd::<f32>(local_ptr + 0x2C) }.unwrap_or(0.0);
            unsafe {
                std::ptr::write_unaligned(local_ptr as *mut [f32; 4], [lq.x, lq.y, lq.z, lq.w]);
                std::ptr::write_unaligned((local_ptr + 0x10) as *mut [f32; 4], [lt.x, lt.y, lt.z, t_w]);
                std::ptr::write_unaligned((local_ptr + 0x20) as *mut [f32; 4], [ls.x, ls.y, ls.z, s_w]);
            }

            let oq = pq.mul(lq).normalize();
            let scaled_lt = Vec3::new(ps.x * lt.x, ps.y * lt.y, ps.z * lt.z);
            let ot = pt.add(pq.rotate_vec(scaled_lt));
            let os = Vec3::new(ps.x * ls.x, ps.y * ls.y, ps.z * ls.z);
            let dst = obj_base + slot * 0x30;
            unsafe {
                std::ptr::write_unaligned(dst as *mut [f32; 4], [oq.x, oq.y, oq.z, oq.w]);
                std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [ot.x, ot.y, ot.z, 0.0]);
                std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [os.x, os.y, os.z, 0.0]);
            }
            (oq, ot, os)
        };

        let (fq, ft, fs) = write_bone(
            rig.full,
            full_slot as usize,
            df,
            16.0,
            14.0,
            0.34 * strength, // ~19.5 deg max pitch at 100%
            0.28 * strength, // ~16.0 deg max sway at 100%
            0.45,
            q_bm,
            t_bm,
            s_bm,
        );
        let _ = write_bone(
            rig.mid,
            mid_slot as usize,
            dm,
            14.0,
            12.0,
            0.24 * strength, // ~13.8 deg max secondary ripple at 100%
            0.20 * strength,
            0.35,
            fq,
            ft,
            fs,
        );
    }
}

/// Real-time 3D spring-damper booty jiggle physics for actor 1 (`MH_L_Butt`, `MH_R_Butt`, plus
/// sympathetic `BM_pelvisRear`). Driven by live posed `obj[BM_L/R_Butt]` pelvic thrust acceleration
/// and posture gravity delta (`+X` = DOWN, `+Y` = FORWARD so `-Y` = backward cheek, `+Z` = RIGHT).
unsafe fn apply_butt_physics(skel: usize, st: &mut DriverState) {
    let strength = BUTT_JIGGLE_STRENGTH.load(Ordering::Relaxed) as f32 * 0.01;
    if strength <= 0.0 {
        return;
    }
    let butt_rig = match st.actors[1].as_ref() {
        Some(a) if a.skel == skel => a.butt_rig,
        _ => return,
    };
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }

    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let dt = st.last_dt_secs.clamp(0.004, 0.05);
    let sim_frame = st.sim_frame;
    let now_ms = crate::now_ms();

    // Detect hip-to-butt bottom-out impact on penetrative stages so BOTH glutes receive a crisp
    // elastic shockwave impulse even when actor 1's torso is braced still on a bed/table.
    let mut impact_strength = 0.0f32;
    if st.contact_mode.is_pelvic_penetration() {
        if let (Some(p0), Some(p1)) = (actor_pelvis_world(0), actor_pelvis_world(1)) {
            let d = p0.sub(p1).len_sq().sqrt();
            if let Some(s) = st.butt_phys.thrust.step(d, dt, sim_frame, now_ms) {
                impact_strength = s;
                LAST_THRUST_IMPACT_STRENGTH_BITS.store(s.to_bits(), Ordering::Relaxed);
                LAST_THRUST_IMPACT_MS.store(now_ms, Ordering::Release);
            }
        }
    }
    let since_impact_ms = now_ms.saturating_sub(LAST_THRUST_IMPACT_MS.load(Ordering::Acquire));
    let impact_squash = if since_impact_ms < 220 {
        let t = (since_impact_ms as f32) * 0.001;
        let s = f32::from_bits(LAST_THRUST_IMPACT_STRENGTH_BITS.load(Ordering::Relaxed));
        (-t * 14.0).exp() * (t * 28.0).sin() * 0.045 * s * strength
    } else {
        0.0
    };

    // Slight natural L/R asymmetry (~2.1-2.2 Hz resonant bounce for glutes).
    let params = [(13.4f32, 0.24f32), (14.1f32, 0.23f32)];
    let axis_x = Vec3::new(1.0, 0.0, 0.0);
    let axis_z = Vec3::new(0.0, 0.0, 1.0);
    let world_g = Vec3::new(0.0, 0.0, -9.81);
    // In `BM_L/R_Butt` standing bind pose, local `+X` points DOWN (`-Z_world`), so bind gravity is `(+9.81, 0, 0)`.
    let rest_g_local = Vec3::new(9.81, 0.0, 0.0);
    let mut avg_disp = Vec3::ZERO;
    let mut active_sides = 0.0f32;
    let preserve_morphs = PRESERVE_BODY_MORPHS.load(Ordering::Relaxed);
    let mut live_guard = if preserve_morphs { LIVE_BASE.lock().ok() } else { None };
    let mut live_map = live_guard
        .as_mut()
        .and_then(|g| g[1].as_mut().filter(|a| a.skel == skel))
        .map(|a| &mut a.bones);

    for side_idx in 0..2 {
        let Some(rig) = butt_rig.sides[side_idx] else { continue };
        if rig.bm_idx < 0 || rig.bm_idx >= total_bones || rig.mh.bone_idx < 0 || rig.mh.bone_idx >= total_bones {
            continue;
        }
        let bm_slot = unsafe { rd::<i16>(remap_base + (rig.bm_idx as usize) * 2) }.unwrap_or(-1);
        let mh_slot = unsafe { rd::<i16>(remap_base + (rig.mh.bone_idx as usize) * 2) }.unwrap_or(-1);
        if bm_slot < 0 || mh_slot < 0 || (bm_slot as i32) >= active_slots || (mh_slot as i32) >= active_slots {
            continue;
        }

        let bm_ptr = obj_base + (bm_slot as usize) * 0x30;
        let bq_r = unsafe { rd::<[f32; 4]>(bm_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let bt_r = unsafe { rd::<[f32; 4]>(bm_ptr + 0x10) }.unwrap_or([0.0; 4]);
        let bs_r = unsafe { rd::<[f32; 4]>(bm_ptr + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
        let q_bm = Quat::new(bq_r[0], bq_r[1], bq_r[2], bq_r[3]).normalize();
        let t_bm = Vec3::new(bt_r[0], bt_r[1], bt_r[2]);
        let s_bm = Vec3::new(bs_r[0], bs_r[1], bs_r[2]);
        if !t_bm.x.is_finite() || !t_bm.y.is_finite() || !t_bm.z.is_finite() {
            continue;
        }

        let spring = &mut st.butt_phys.sides[side_idx];
        if !spring.initialized {
            spring.initialized = true;
            spring.last_sim_frame = sim_frame;
            spring.prev_pos = t_bm;
            spring.prev_vel = Vec3::ZERO;
            spring.acc_filt = Vec3::ZERO;
        } else if spring.last_sim_frame != sim_frame {
            spring.last_sim_frame = sim_frame;
            let dp = t_bm.sub(spring.prev_pos);
            spring.prev_pos = t_bm;
            if dp.len_sq() > 0.09 {
                spring.prev_vel = Vec3::ZERO;
                spring.acc_filt = spring.acc_filt.scale(0.3);
            } else {
                let raw_vel = dp.scale(1.0 / dt);
                let mut raw_acc = raw_vel.sub(spring.prev_vel).scale(1.0 / dt);
                let acc_mag = raw_acc.len_sq().sqrt();
                if acc_mag > 45.0 {
                    raw_acc = raw_acc.scale(45.0 / acc_mag);
                }
                spring.prev_vel = raw_vel;
                spring.acc_filt = spring.acc_filt.lerp(raw_acc, 0.58);
            }

            let q_bm_inv = q_bm.conj();
            let a_inert_local = q_bm_inv.rotate_vec(spring.acc_filt.scale(-1.0));
            let dg_local = q_bm_inv.rotate_vec(world_g).sub(rest_g_local);
            // Add subtle outward lateral spread on forward/backward thrust slap (`a_inert_local.y`).
            let spread_sign = if side_idx == 0 { -1.0f32 } else { 1.0f32 }; // Left cheek = -Z, Right cheek = +Z
            let slap_spread = spread_sign * a_inert_local.y * 0.28;
            let impact_push_y = -impact_strength * 20.0;
            let impact_spread_z = spread_sign * impact_strength * 9.5;
            let drive_local = Vec3::new(
                a_inert_local.x * 1.85 + dg_local.x * 0.16,
                a_inert_local.y * 1.85 + dg_local.y * 0.16 + impact_push_y,
                a_inert_local.z * 1.70 + dg_local.z * 0.14 + slap_spread + impact_spread_z,
            );
            let (w, z) = params[side_idx];
            spring.step(drive_local, dt, w, z);
        }

        let d = spring.x.scale(strength);
        avg_disp = avg_disp.add(d);
        active_sides += 1.0;

        // Verified right-handed `MH_L/R_Butt` axes: +X = DOWN, -Y = BACKWARD cheek, +Z = RIGHT.
        // Moving backward cheek DOWN (+dx) rotates around +Z; moving RIGHT (+dz) rotates around -X.
        let pitch_z = (d.x * 12.0).clamp(-0.24 * strength, 0.24 * strength);
        let yaw_x = (-d.z * 10.0).clamp(-0.20 * strength, 0.20 * strength);
        let q_delta = Quat::from_axis_angle(axis_z, pitch_z)
            .mul(Quat::from_axis_angle(axis_x, yaw_x))
            .normalize();
        let lq = rig.mh.q_def.mul(q_delta).normalize();
        // Base = live morphed translation/scale (VICBBE / OBody glute shape), not the bind pose.
        let (base_t, base_s) =
            live_base_from_map(live_map.as_deref(), rig.mh.bone_idx).unwrap_or((rig.mh.t_def, rig.mh.s_def));
        let lt = base_t.add(Vec3::new(d.x * 0.65, d.y * 0.70, d.z * 0.55));
        let ls = Vec3::new(
            base_s.x * (1.0 + impact_squash * 0.45),
            base_s.y * (1.0 - impact_squash * 0.85),
            base_s.z * (1.0 + impact_squash * 0.70),
        );
        note_written_in_map(live_map.as_deref_mut(), rig.mh.bone_idx, lt, ls);

        let local_ptr = pose_buf + (mh_slot as usize) * 0x30;
        let t_w = unsafe { rd::<f32>(local_ptr + 0x1C) }.unwrap_or(0.0);
        let s_w = unsafe { rd::<f32>(local_ptr + 0x2C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(local_ptr as *mut [f32; 4], [lq.x, lq.y, lq.z, lq.w]);
            std::ptr::write_unaligned((local_ptr + 0x10) as *mut [f32; 4], [lt.x, lt.y, lt.z, t_w]);
            std::ptr::write_unaligned((local_ptr + 0x20) as *mut [f32; 4], [ls.x, ls.y, ls.z, s_w]);
        }

        let oq = q_bm.mul(lq).normalize();
        let scaled_lt = Vec3::new(s_bm.x * lt.x, s_bm.y * lt.y, s_bm.z * lt.z);
        let ot = t_bm.add(q_bm.rotate_vec(scaled_lt));
        let os = Vec3::new(s_bm.x * ls.x, s_bm.y * ls.y, s_bm.z * ls.z);
        let dst = obj_base + (mh_slot as usize) * 0x30;
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [oq.x, oq.y, oq.z, oq.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [ot.x, ot.y, ot.z, 0.0]);
            std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [os.x, os.y, os.z, 0.0]);
        }
    }

    // Subtle sympathetic follow-through on `BM_pelvisRear` so the upper glute crest blends smoothly.
    if active_sides > 0.0 && butt_rig.pelvis_idx >= 0 && butt_rig.pelvis_idx < total_bones {
        if let Some(rear) = butt_rig.rear {
            let p_slot = unsafe { rd::<i16>(remap_base + (butt_rig.pelvis_idx as usize) * 2) }.unwrap_or(-1);
            let r_slot = unsafe { rd::<i16>(remap_base + (rear.bone_idx as usize) * 2) }.unwrap_or(-1);
            if p_slot >= 0 && r_slot >= 0 && (p_slot as i32) < active_slots && (r_slot as i32) < active_slots {
                let p_ptr = obj_base + (p_slot as usize) * 0x30;
                let pq_r = unsafe { rd::<[f32; 4]>(p_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let pt_r = unsafe { rd::<[f32; 4]>(p_ptr + 0x10) }.unwrap_or([0.0; 4]);
                let ps_r = unsafe { rd::<[f32; 4]>(p_ptr + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
                let pq = Quat::new(pq_r[0], pq_r[1], pq_r[2], pq_r[3]).normalize();
                let pt = Vec3::new(pt_r[0], pt_r[1], pt_r[2]);
                let ps = Vec3::new(ps_r[0], ps_r[1], ps_r[2]);

                let d = avg_disp.scale(0.35 / active_sides);
                let lq = rear.q_def
                    .mul(Quat::from_axis_angle(axis_z, (d.x * 6.0).clamp(-0.10 * strength, 0.10 * strength)))
                    .normalize();
                let (base_t, base_s) =
                    live_base_from_map(live_map.as_deref(), rear.bone_idx).unwrap_or((rear.t_def, rear.s_def));
                let lt = base_t.add(Vec3::new(d.x * 0.45, d.y * 0.45, d.z * 0.35));
                let ls = base_s;
                note_written_in_map(live_map.as_deref_mut(), rear.bone_idx, lt, ls);
                let local_ptr = pose_buf + (r_slot as usize) * 0x30;
                let t_w = unsafe { rd::<f32>(local_ptr + 0x1C) }.unwrap_or(0.0);
                let s_w = unsafe { rd::<f32>(local_ptr + 0x2C) }.unwrap_or(0.0);
                unsafe {
                    std::ptr::write_unaligned(local_ptr as *mut [f32; 4], [lq.x, lq.y, lq.z, lq.w]);
                    std::ptr::write_unaligned((local_ptr + 0x10) as *mut [f32; 4], [lt.x, lt.y, lt.z, t_w]);
                    std::ptr::write_unaligned((local_ptr + 0x20) as *mut [f32; 4], [ls.x, ls.y, ls.z, s_w]);
                }
                let oq = pq.mul(lq).normalize();
                let scaled_lt = Vec3::new(ps.x * lt.x, ps.y * lt.y, ps.z * lt.z);
                let ot = pt.add(pq.rotate_vec(scaled_lt));
                let os = Vec3::new(ps.x * ls.x, ps.y * ls.y, ps.z * ls.z);
                let dst = obj_base + (r_slot as usize) * 0x30;
                unsafe {
                    std::ptr::write_unaligned(dst as *mut [f32; 4], [oq.x, oq.y, oq.z, oq.w]);
                    std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [ot.x, ot.y, ot.z, 0.0]);
                    std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [os.x, os.y, os.z, 0.0]);
                }
            }
        }
    }
}

/// Minimum-arc unit quaternion rotating unit vector `from` onto unit vector `to`,
/// with rotation angle clamped to `max_rad` so stage cross-fades stay smooth.
fn quat_from_to_clamped(from: Vec3, to: Vec3, max_rad: f32) -> Quat {
    let u = from.normalize();
    let v = to.normalize();
    let dot = (u.x * v.x + u.y * v.y + u.z * v.z).clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        return Quat::IDENTITY;
    }
    let cross = u.cross(v);
    let clen = cross.len_sq().sqrt();
    if clen < 1e-6 {
        return Quat::IDENTITY;
    }
    let axis = cross.scale(1.0 / clen);
    let angle = dot.acos().min(max_rad);
    Quat::from_axis_angle(axis, angle).normalize()
}

/// Computes actor 1's (Mandy's) live world-space open-mouth center (`SKEL_Head` local `(-0.022, +0.088, 0.0)`)
/// right after `rebuild_object_matrices_exact` and publishes it lock-free so actor 0's penis shaft locks
/// straight into her mouth on every frame of the bobbing cycle.
unsafe fn publish_oral_mouth_target(skel: usize, st: &DriverState) {
    let open = f32::from_bits(ORAL_MOUTH_OPEN_BITS.load(Ordering::Relaxed));
    if open <= 0.005 {
        ORAL_MOUTH_TARGET_VALID.store(false, Ordering::Release);
        return;
    }
    let Some(actor) = st.actors[1].as_ref() else { return };
    if actor.skel != skel {
        return;
    }
    let head_idx = ACTOR_HEAD_IDX[1].load(Ordering::Relaxed);
    if head_idx < 0 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || head_idx >= total_bones || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot = unsafe { rd::<i16>(remap_base + (head_idx as usize) * 2) }.unwrap_or(-1);
    if slot < 0 || (slot as i32) >= active_slots {
        return;
    }
    let hp = obj_base + (slot as usize) * 0x30;
    let hq_r = unsafe { rd::<[f32; 4]>(hp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let ht_r = unsafe { rd::<[f32; 3]>(hp + 0x10) }.unwrap_or([0.0; 3]);
    let hq = Quat::new(hq_r[0], hq_r[1], hq_r[2], hq_r[3]).normalize();
    let ht = Vec3::new(ht_r[0], ht_r[1], ht_r[2]);
    // Exact real GTA 6 `sixng-core` lip midpoint (`FB_Retargeting_C_LipUpper` + `LipLower` in `SKEL_Head`).
    let mouth_obj = ht.add(hq.rotate_vec(Vec3::new(-0.019, 0.098, 0.0)));

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(actor_morph_offset_world(1));
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;
    let mouth_w = world_pos.add(mouth_obj.rotate_z(world_yaw));
    if mouth_w.x.is_finite() && mouth_w.y.is_finite() && mouth_w.z.is_finite() {
        ORAL_MOUTH_TARGET_W[0].store(mouth_w.x.to_bits(), Ordering::Relaxed);
        ORAL_MOUTH_TARGET_W[1].store(mouth_w.y.to_bits(), Ordering::Relaxed);
        ORAL_MOUTH_TARGET_W[2].store(mouth_w.z.to_bits(), Ordering::Relaxed);
        ORAL_MOUTH_TARGET_VALID.store(true, Ordering::Release);
    }
}

/// Locks Jason's erect penis chain (`MH_C_PenisBase..Tip`) onto Mandy's live world-space open-mouth
/// target every frame during oral stages (`0.0 mm` vertical/lateral error across the full bobbing cycle).
/// Runs immediately after `rebuild_object_matrices_exact(skel, 0)` so `obj[MH_C_PenisBase..Tip]` are fresh.
unsafe fn apply_oral_penis_lock(skel: usize, st: &DriverState) {
    if !ERECT_ENABLED.load(Ordering::Relaxed) || !ORAL_MOUTH_TARGET_VALID.load(Ordering::Acquire) {
        return;
    }
    let open = f32::from_bits(ORAL_MOUTH_OPEN_BITS.load(Ordering::Relaxed));
    if open <= 0.005 {
        return;
    }
    let Some(actor) = st.actors[0].as_ref() else { return };
    if actor.skel != skel || actor.penis_bones.len() < 2 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;

    let slot_of = |bidx: i32| -> Option<usize> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s >= 0 && (s as i32) < active_slots { Some(s as usize) } else { None }
    };

    let base_pb = actor.penis_bones[0];
    let tip_pb = *actor.penis_bones.last().unwrap();
    let (Some(base_slot), Some(tip_slot)) = (slot_of(base_pb.bone_idx), slot_of(tip_pb.bone_idx)) else {
        return;
    };

    let base_obj_ptr = obj_base + base_slot * 0x30;
    let tip_obj_ptr = obj_base + tip_slot * 0x30;
    let b_t_r = unsafe { rd::<[f32; 3]>(base_obj_ptr + 0x10) }.unwrap_or([0.0; 3]);
    let t_t_r = unsafe { rd::<[f32; 3]>(tip_obj_ptr + 0x10) }.unwrap_or([0.0; 3]);
    let base_obj = Vec3::new(b_t_r[0], b_t_r[1], b_t_r[2]);
    let tip_obj = Vec3::new(t_t_r[0], t_t_r[1], t_t_r[2]);
    let shaft_obj = tip_obj.sub(base_obj);
    if shaft_obj.len_sq() < 1e-4 {
        return;
    }

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos0 = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(cached_morph_separation_world());
    let world_yaw0 = st.anchor_yaw + interp_yaw + actor.nudge_yaw;

    let mouth_w = Vec3::new(
        f32::from_bits(ORAL_MOUTH_TARGET_W[0].load(Ordering::Relaxed)),
        f32::from_bits(ORAL_MOUTH_TARGET_W[1].load(Ordering::Relaxed)),
        f32::from_bits(ORAL_MOUTH_TARGET_W[2].load(Ordering::Relaxed)),
    );
    let base_w = world_pos0.add(base_obj.rotate_z(world_yaw0));
    let target_w = mouth_w.sub(base_w);
    let dist_sq = target_w.len_sq();
    // Only lock when Mandy's mouth is within plausible oral proximity (4 cm .. 38 cm of base).
    if !(0.0016..=0.1444).contains(&dist_sq) {
        return;
    }

    let dist = dist_sq.sqrt();
    let shaft_visf_len = shaft_obj.len_sq().sqrt();
    let (ext_penis_len, _, _, _, _, _) = live_external_scales();
    let (p1_scale_x, distal_scale_x) = compute_penis_canal_scales(
        shaft_visf_len * ext_penis_len,
        dist + st.depth_limit_m.min(0.072),
        AUTO_SIZE_ALIGN_ENABLED.load(Ordering::Relaxed),
    );

    let target_obj = target_w.rotate_z(-world_yaw0).normalize();
    let cur_dir_obj = shaft_obj.normalize();
    let w_blend = open.clamp(0.0, 1.0);
    let dq_obj = Quat::IDENTITY.slerp(
        quat_from_to_clamped(cur_dir_obj, target_obj, 30.0f32.to_radians()),
        w_blend,
    );

    // Resolve MH_C_PenisBase parent (`SKEL_Pelvis`) object rotation so we also keep local `pose_buf` in sync.
    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0) } else { 0 };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);
    let parent_idx = unsafe { get_bone_parent(base_pb.bone_idx, part0_count, part0_parents, extra_parents) };
    let (pq, pt, ps) = if let Some(pslot) = slot_of(parent_idx) {
        let pp = obj_base + pslot * 0x30;
        let q = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let t = unsafe { rd::<[f32; 3]>(pp + 0x10) }.unwrap_or([0.0; 3]);
        let s = unsafe { rd::<[f32; 3]>(pp + 0x20) }.unwrap_or([1.0; 3]);
        (Quat::new(q[0], q[1], q[2], q[3]).normalize(), Vec3::new(t[0], t[1], t[2]), Vec3::new(s[0], s[1], s[2]))
    } else {
        return;
    };

    // Apply `dq_obj` to `MH_C_PenisBase`'s local quaternion (`pq * lq_new = dq_obj * (pq * lq_old)`),
    // then propagate exact forward kinematics down the 6-bone `MH_C_PenisBase..Tip` chain.
    let base_loc_ptr = pose_buf + base_slot * 0x30;
    let blq_r = unsafe { rd::<[f32; 4]>(base_loc_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let blq_old = Quat::new(blq_r[0], blq_r[1], blq_r[2], blq_r[3]).normalize();
    let dq_parent = pq.conj().mul(dq_obj).mul(pq).normalize();
    let blq_new = dq_parent.mul(blq_old).normalize();
    unsafe {
        std::ptr::write_unaligned(base_loc_ptr as *mut [f32; 4], [blq_new.x, blq_new.y, blq_new.z, blq_new.w]);
    }

    let mut cur_pq = pq;
    let mut cur_pt = pt;
    let mut cur_ps = ps;
    for (pi, pb) in actor.penis_bones.iter().enumerate() {
        let Some(sl) = slot_of(pb.bone_idx) else { break };
        let lp = pose_buf + sl * 0x30;
        let lq_r = unsafe { rd::<[f32; 4]>(lp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let lt_r = unsafe { rd::<[f32; 3]>(lp + 0x10) }.unwrap_or([0.0; 3]);
        let mut ls_r = unsafe { rd::<[f32; 4]>(lp + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
        if pi == 1 && p1_scale_x < 0.999 {
            ls_r[0] *= p1_scale_x;
            unsafe { std::ptr::write_unaligned((lp + 0x20) as *mut [f32; 4], ls_r) };
        }
        if pi == 2 && distal_scale_x < 0.999 {
            ls_r[0] *= distal_scale_x;
            unsafe { std::ptr::write_unaligned((lp + 0x20) as *mut [f32; 4], ls_r) };
        }
        let lq = Quat::new(lq_r[0], lq_r[1], lq_r[2], lq_r[3]).normalize();
        let lt = Vec3::new(lt_r[0], lt_r[1], lt_r[2]);
        let ls = Vec3::new(ls_r[0], ls_r[1], ls_r[2]);

        let oq = cur_pq.mul(lq).normalize();
        let scaled_lt = Vec3::new(cur_ps.x * lt.x, cur_ps.y * lt.y, cur_ps.z * lt.z);
        let ot = cur_pt.add(cur_pq.rotate_vec(scaled_lt));
        let os = Vec3::new(cur_ps.x * ls.x, cur_ps.y * ls.y, cur_ps.z * ls.z);
        let dst = obj_base + sl * 0x30;
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [oq.x, oq.y, oq.z, oq.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [ot.x, ot.y, ot.z, 0.0]);
            std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [os.x, os.y, os.z, 0.0]);
        }
        cur_pq = oq;
        cur_pt = ot;
        cur_ps = os;
    }

    let should_log = ORAL_LOCK_LOG_BUDGET
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_sub(1))
        .is_ok();
    if should_log {
        let corr_deg = 2.0 * dq_obj.w.abs().min(1.0).acos().to_degrees();
        tracing::info!(
            "intimacy[oral_lock] locked shaft -> mouth (dist={:.3}m, corr={:.1}deg, ext_len={:.2}x, distal={:.2}, open={:.2})",
            dist,
            corr_deg,
            ext_penis_len,
            distal_scale_x,
            open
        );
    }
}

/// Pure helper computing buried distal segment X-scale (`Penis02..Tip`) so enlarged shafts never
/// protrude out the partner's belly, lower back, or skull while keeping exposed shaft 100% full scale.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn compute_distal_penis_scale_x(true_len: f32, max_allowed_len: f32, enabled: bool) -> f32 {
    if !enabled || true_len <= max_allowed_len + 0.004 || true_len <= 0.02 {
        return 1.0;
    }
    let l_prox = 0.45 * true_len;
    let l_dist = (0.55 * true_len).max(0.01);
    ((max_allowed_len - l_prox).max(0.18 * l_dist) / l_dist).clamp(0.22, 1.0)
}

/// Round 3 progressive anti-belly/skull-protrusion shaft scales `(penis01_sx, penis02_sx)`.
/// Compresses distal `Penis02..Tip` down to `0.16` first, then mildly eases `Penis01` (`0.45..0.92`)
/// when an enlarged (`1.35x..2.0x`) shaft would otherwise poke straight out her lower abdomen!
#[inline]
pub(crate) fn compute_penis_canal_scales(true_len: f32, max_allowed_len: f32, enabled: bool) -> (f32, f32) {
    if !enabled || true_len <= max_allowed_len + 0.004 || true_len <= 0.02 {
        return (1.0, 1.0);
    }
    let l_prox = 0.42 * true_len;
    let l_dist = (0.58 * true_len).max(0.01);
    let needed_dist = (max_allowed_len - l_prox) / l_dist;
    if needed_dist < 0.16 {
        let p1_s = (max_allowed_len / true_len).clamp(0.45, 0.92);
        (p1_s, 0.18)
    } else {
        (1.0, needed_dist.clamp(0.16, 1.0))
    }
}

/// Publishes actor 1's live world-space vaginal entrance (`VAGINAL_ENTRY_W`) and deep canal point
/// (`VAGINAL_DEEP_W`) from `obj[SKEL_Pelvis]` (adjusted gently for live `vi_body` glute scale)
/// so actor 0's penis shaft aims cleanly and clamps buried over-penetration on any body size.
unsafe fn publish_vaginal_target(skel: usize, st: &DriverState) {
    let Some(actor) = st.actors[1].as_ref() else { return };
    if actor.skel != skel {
        return;
    }
    let pelvis_idx = ACTOR_PELVIS_IDX[1].load(Ordering::Relaxed);
    if pelvis_idx < 0 {
        VAGINAL_TARGET_VALID.store(false, Ordering::Release);
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || pelvis_idx >= total_bones || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot = unsafe { rd::<i16>(remap_base + (pelvis_idx as usize) * 2) }.unwrap_or(-1);
    if slot < 0 || (slot as i32) >= active_slots {
        return;
    }
    let pp = obj_base + (slot as usize) * 0x30;
    let pq_r = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let pt_r = unsafe { rd::<[f32; 3]>(pp + 0x10) }.unwrap_or([0.0; 3]);
    let pq = Quat::new(pq_r[0], pq_r[1], pq_r[2], pq_r[3]).normalize();
    let pt = Vec3::new(pt_r[0], pt_r[1], pt_r[2]);

    let (_, _, butt_scale, _, _, _) = live_external_scales();
    let butt_shift_y = -((butt_scale - 1.0).max(0.0) * 0.014).min(0.018);
    let entry_base = if st.contact_mode == ContactMode::Anal {
        FR1_ANAL_IN_PELVIS
    } else {
        FR1_VAGINA_IN_PELVIS
    };
    let entry_local = entry_base.add(Vec3::new(0.0, butt_shift_y, 0.0));
    let entry_obj = pt.add(pq.rotate_vec(entry_local));
    let deep_obj = pt.add(pq.rotate_vec(FR1_CANAL_DEEP_IN_PELVIS));

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(actor_morph_offset_world(1));
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;
    let entry_w = world_pos.add(entry_obj.rotate_z(world_yaw));
    let deep_w = world_pos.add(deep_obj.rotate_z(world_yaw));
    if entry_w.x.is_finite() && entry_w.y.is_finite() && entry_w.z.is_finite() && deep_w.x.is_finite() {
        VAGINAL_ENTRY_W[0].store(entry_w.x.to_bits(), Ordering::Relaxed);
        VAGINAL_ENTRY_W[1].store(entry_w.y.to_bits(), Ordering::Relaxed);
        VAGINAL_ENTRY_W[2].store(entry_w.z.to_bits(), Ordering::Relaxed);
        VAGINAL_DEEP_W[0].store(deep_w.x.to_bits(), Ordering::Relaxed);
        VAGINAL_DEEP_W[1].store(deep_w.y.to_bits(), Ordering::Relaxed);
        VAGINAL_DEEP_W[2].store(deep_w.z.to_bits(), Ordering::Relaxed);
        VAGINAL_TARGET_VALID.store(true, Ordering::Release);
    }
}

/// Live size- & morph-aware vaginal/anal penetration aiming + anti-belly/back-protrusion guard.
/// Smoothly aims `MH_C_PenisBase` along actor 1's real pelvic canal regardless of NPC height or
/// VICBBE/OBody presets, and softly compresses ONLY the buried distal segments (`Penis02..Tip`)
/// when an enlarged shaft would otherwise protrude out her abdomen or lower back.
unsafe fn apply_live_vaginal_penis_lock(skel: usize, st: &DriverState) {
    if !ERECT_ENABLED.load(Ordering::Relaxed)
        || !AUTO_SIZE_ALIGN_ENABLED.load(Ordering::Relaxed)
        || !VAGINAL_TARGET_VALID.load(Ordering::Acquire)
    {
        return;
    }
    let Some(actor) = st.actors[0].as_ref() else { return };
    if actor.skel != skel || actor.penis_bones.len() < 3 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot_of = |bidx: i32| -> Option<usize> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s >= 0 && (s as i32) < active_slots { Some(s as usize) } else { None }
    };

    let base_pb = actor.penis_bones[0];
    let tip_pb = *actor.penis_bones.last().unwrap();
    let (Some(base_slot), Some(tip_slot)) = (slot_of(base_pb.bone_idx), slot_of(tip_pb.bone_idx)) else {
        return;
    };

    let base_obj_ptr = obj_base + base_slot * 0x30;
    let tip_obj_ptr = obj_base + tip_slot * 0x30;
    let b_t_r = unsafe { rd::<[f32; 3]>(base_obj_ptr + 0x10) }.unwrap_or([0.0; 3]);
    let t_t_r = unsafe { rd::<[f32; 3]>(tip_obj_ptr + 0x10) }.unwrap_or([0.0; 3]);
    let base_obj = Vec3::new(b_t_r[0], b_t_r[1], b_t_r[2]);
    let tip_obj = Vec3::new(t_t_r[0], t_t_r[1], t_t_r[2]);
    let shaft_obj = tip_obj.sub(base_obj);
    let shaft_len = shaft_obj.len_sq().sqrt();
    if shaft_len < 0.02 {
        return;
    }

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos0 = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(cached_morph_separation_world());
    let world_yaw0 = st.anchor_yaw + interp_yaw + actor.nudge_yaw;

    let entry_w = Vec3::new(
        f32::from_bits(VAGINAL_ENTRY_W[0].load(Ordering::Relaxed)),
        f32::from_bits(VAGINAL_ENTRY_W[1].load(Ordering::Relaxed)),
        f32::from_bits(VAGINAL_ENTRY_W[2].load(Ordering::Relaxed)),
    );
    let deep_w = Vec3::new(
        f32::from_bits(VAGINAL_DEEP_W[0].load(Ordering::Relaxed)),
        f32::from_bits(VAGINAL_DEEP_W[1].load(Ordering::Relaxed)),
        f32::from_bits(VAGINAL_DEEP_W[2].load(Ordering::Relaxed)),
    );
    let base_w = world_pos0.add(base_obj.rotate_z(world_yaw0));
    let to_entry = entry_w.sub(base_w);
    let entry_dist = to_entry.len_sq().sqrt();
    // Only engage within real pelvic penetration range (1.0 cm .. 34 cm).
    if !(0.010..=0.34).contains(&entry_dist) {
        return;
    }
    let aim_point_w = entry_w.lerp(deep_w, 0.55);
    let target_w = aim_point_w.sub(base_w);
    if target_w.len_sq() < 1e-4 {
        return;
    }

    let (ext_penis_len, _, _, _, _, _) = live_external_scales();
    let (p1_scale_x, distal_scale_x) = compute_penis_canal_scales(
        shaft_len * ext_penis_len,
        entry_dist + st.depth_limit_m.min(0.068),
        true,
    );

    let target_obj = target_w.rotate_z(-world_yaw0).normalize();
    let cur_dir_obj = shaft_obj.normalize();
    let dq_obj = quat_from_to_clamped(cur_dir_obj, target_obj, 44.0f32.to_radians());

    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0) } else { 0 };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);
    let parent_idx = unsafe { get_bone_parent(base_pb.bone_idx, part0_count, part0_parents, extra_parents) };
    let (pq, pt, ps) = if let Some(pslot) = slot_of(parent_idx) {
        let pp = obj_base + pslot * 0x30;
        let q = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let t = unsafe { rd::<[f32; 3]>(pp + 0x10) }.unwrap_or([0.0; 3]);
        let s = unsafe { rd::<[f32; 3]>(pp + 0x20) }.unwrap_or([1.0; 3]);
        (Quat::new(q[0], q[1], q[2], q[3]).normalize(), Vec3::new(t[0], t[1], t[2]), Vec3::new(s[0], s[1], s[2]))
    } else {
        return;
    };

    let base_loc_ptr = pose_buf + base_slot * 0x30;
    let blq_r = unsafe { rd::<[f32; 4]>(base_loc_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let blq_old = Quat::new(blq_r[0], blq_r[1], blq_r[2], blq_r[3]).normalize();
    let dq_parent = pq.conj().mul(dq_obj).mul(pq).normalize();
    let blq_new = dq_parent.mul(blq_old).normalize();
    unsafe {
        std::ptr::write_unaligned(base_loc_ptr as *mut [f32; 4], [blq_new.x, blq_new.y, blq_new.z, blq_new.w]);
    }

    let mut cur_pq = pq;
    let mut cur_pt = pt;
    let mut cur_ps = ps;
    for (pi, pb) in actor.penis_bones.iter().enumerate() {
        let Some(sl) = slot_of(pb.bone_idx) else { break };
        let lp = pose_buf + sl * 0x30;
        let lq_r = unsafe { rd::<[f32; 4]>(lp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let lt_r = unsafe { rd::<[f32; 3]>(lp + 0x10) }.unwrap_or([0.0; 3]);
        let mut ls_r = unsafe { rd::<[f32; 4]>(lp + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
        if pi == 1 && p1_scale_x < 0.999 {
            ls_r[0] *= p1_scale_x;
            unsafe { std::ptr::write_unaligned((lp + 0x20) as *mut [f32; 4], ls_r) };
        }
        if pi == 2 && distal_scale_x < 0.999 {
            ls_r[0] *= distal_scale_x;
            unsafe { std::ptr::write_unaligned((lp + 0x20) as *mut [f32; 4], ls_r) };
        }
        let lq = Quat::new(lq_r[0], lq_r[1], lq_r[2], lq_r[3]).normalize();
        let lt = Vec3::new(lt_r[0], lt_r[1], lt_r[2]);
        let ls = Vec3::new(ls_r[0], ls_r[1], ls_r[2]);

        let oq = cur_pq.mul(lq).normalize();
        let scaled_lt = Vec3::new(cur_ps.x * lt.x, cur_ps.y * lt.y, cur_ps.z * lt.z);
        let ot = cur_pt.add(cur_pq.rotate_vec(scaled_lt));
        let os = Vec3::new(cur_ps.x * ls.x, cur_ps.y * ls.y, cur_ps.z * ls.z);
        let dst = obj_base + sl * 0x30;
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [oq.x, oq.y, oq.z, oq.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [ot.x, ot.y, ot.z, 0.0]);
            std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [os.x, os.y, os.z, 0.0]);
        }
        cur_pq = oq;
        cur_pt = ot;
        cur_ps = os;
    }

    let should_log = VAGINAL_LOCK_LOG_BUDGET
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_sub(1))
        .is_ok();
    if should_log {
        let corr_deg = 2.0 * dq_obj.w.abs().min(1.0).acos().to_degrees();
        tracing::info!(
            "intimacy[vaginal_lock] aimed shaft -> canal (dist={:.3}m, corr={:.1}deg, ext_len={:.2}x, p1={:.2}, distal={:.2})",
            entry_dist,
            corr_deg,
            ext_penis_len,
            p1_scale_x,
            distal_scale_x,
        );
    }
}

/// Pure helper deciding whether an erect penis during `ContactMode::Foreplay` / `None`
/// (standing kiss, cuddle, caress) would impale the partner's pelvis/abdomen/thighs.
#[inline]
pub(crate) fn should_tuck_foreplay_penis(base_w: Vec3, tip_w: Vec3, p_pel: Vec3, p_s3: Vec3) -> bool {
    let ab = p_s3.sub(p_pel);
    let ab_len_sq = ab.len_sq().max(1e-6);
    let mut best_d_sq = f32::MAX;
    for step in 0..=6 {
        let t = (step as f32) / 6.0;
        let p = base_w.lerp(tip_w, t);
        let u = (p.sub(p_pel).dot(ab) / ab_len_sq).clamp(-0.35, 0.85);
        let ps = p_pel.add(ab.scale(u));
        let d_sq = p.sub(ps).len_sq();
        if d_sq < best_d_sq {
            best_d_sq = d_sq;
        }
    }
    best_d_sq < 0.28 * 0.28
}

/// Prevents actor 0's erect penis from impaling actor 1's stomach/pubis/thighs during standing
/// kisses, cuddles, or non-penetrative foreplay by smoothly tucking `MH_C_PenisBase` upward
/// along actor 0's own abdomen (`+48 deg` local `+Z`) and easing distal length slightly.
unsafe fn apply_foreplay_penis_tuck(skel: usize, st: &DriverState) {
    if !ERECT_ENABLED.load(Ordering::Relaxed) || !AUTO_SIZE_ALIGN_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(actor) = st.actors[0].as_ref() else { return };
    if actor.skel != skel || actor.penis_bones.len() < 3 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot_of = |bidx: i32| -> Option<usize> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s >= 0 && (s as i32) < active_slots { Some(s as usize) } else { None }
    };

    let base_pb = actor.penis_bones[0];
    let tip_pb = *actor.penis_bones.last().unwrap();
    let (Some(base_slot), Some(tip_slot)) = (slot_of(base_pb.bone_idx), slot_of(tip_pb.bone_idx)) else {
        return;
    };
    let b_t_r = unsafe { rd::<[f32; 3]>(obj_base + base_slot * 0x30 + 0x10) }.unwrap_or([0.0; 3]);
    let t_t_r = unsafe { rd::<[f32; 3]>(obj_base + tip_slot * 0x30 + 0x10) }.unwrap_or([0.0; 3]);
    let base_obj = Vec3::new(b_t_r[0], b_t_r[1], b_t_r[2]);
    let tip_obj = Vec3::new(t_t_r[0], t_t_r[1], t_t_r[2]);

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos0 = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(actor_morph_offset_world(0));
    let world_yaw0 = st.anchor_yaw + interp_yaw + actor.nudge_yaw;
    let base_w = world_pos0.add(base_obj.rotate_z(world_yaw0));
    let tip_w = world_pos0.add(tip_obj.rotate_z(world_yaw0));

    let p1_pel = Vec3::new(
        f32::from_bits(ACTOR_TORSO_A_W[1][0].load(Ordering::Relaxed)),
        f32::from_bits(ACTOR_TORSO_A_W[1][1].load(Ordering::Relaxed)),
        f32::from_bits(ACTOR_TORSO_A_W[1][2].load(Ordering::Relaxed)),
    );
    let p1_s3 = Vec3::new(
        f32::from_bits(ACTOR_TORSO_B_W[1][0].load(Ordering::Relaxed)),
        f32::from_bits(ACTOR_TORSO_B_W[1][1].load(Ordering::Relaxed)),
        f32::from_bits(ACTOR_TORSO_B_W[1][2].load(Ordering::Relaxed)),
    );
    if !should_tuck_foreplay_penis(base_w, tip_w, p1_pel, p1_s3) {
        return;
    }

    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0) } else { 0 };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);
    let parent_idx = unsafe { get_bone_parent(base_pb.bone_idx, part0_count, part0_parents, extra_parents) };
    let Some(pslot) = slot_of(parent_idx) else { return };
    let pp = obj_base + pslot * 0x30;
    let pq_r = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let pt_r = unsafe { rd::<[f32; 3]>(pp + 0x10) }.unwrap_or([0.0; 3]);
    let ps_r = unsafe { rd::<[f32; 3]>(pp + 0x20) }.unwrap_or([1.0; 3]);
    let mut cur_pq = Quat::new(pq_r[0], pq_r[1], pq_r[2], pq_r[3]).normalize();
    let mut cur_pt = Vec3::new(pt_r[0], pt_r[1], pt_r[2]);
    let mut cur_ps = Vec3::new(ps_r[0], ps_r[1], ps_r[2]);

    // Dynamically pick +58 deg vs -58 deg local +Z so the tip ALWAYS tucks UPWARD toward
    // actor 0's own belly (`SKEL_Spine2`) regardless of pelvis pitch!
    let sp2_obj = slot_of(actor.arm_rig.spine2_idx)
        .and_then(|s| unsafe { rd::<[f32; 3]>(obj_base + s * 0x30 + 0x10) })
        .map(|t| Vec3::new(t[0], t[1], t[2]))
        .unwrap_or_else(|| base_obj.add(Vec3::new(0.0, 0.0, 0.35)));
    let base_loc_ptr = pose_buf + base_slot * 0x30;
    let blq_r = unsafe { rd::<[f32; 4]>(base_loc_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let blq_old = Quat::new(blq_r[0], blq_r[1], blq_r[2], blq_r[3]).normalize();
    let shaft_local_dir = cur_pq.mul(blq_old).conj().rotate_vec(tip_obj.sub(base_obj));
    let mut best_deg = 58.0f32;
    let mut best_d_sq = f32::MAX;
    for deg in [58.0f32, -58.0f32] {
        let q_test = cur_pq.mul(blq_old.mul(Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), deg.to_radians())).normalize());
        let tip_est = base_obj.add(q_test.rotate_vec(shaft_local_dir));
        let d_sq = tip_est.sub(sp2_obj).len_sq();
        if d_sq < best_d_sq {
            best_d_sq = d_sq;
            best_deg = deg;
        }
    }
    let blq_new = blq_old
        .mul(Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), best_deg.to_radians()))
        .normalize();
    unsafe {
        std::ptr::write_unaligned(base_loc_ptr as *mut [f32; 4], [blq_new.x, blq_new.y, blq_new.z, blq_new.w]);
    }

    for (pi, pb) in actor.penis_bones.iter().enumerate() {
        let Some(sl) = slot_of(pb.bone_idx) else { break };
        let lp = pose_buf + sl * 0x30;
        let lq_r = unsafe { rd::<[f32; 4]>(lp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let lt_r = unsafe { rd::<[f32; 3]>(lp + 0x10) }.unwrap_or([0.0; 3]);
        let mut ls_r = unsafe { rd::<[f32; 4]>(lp + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
        if pi == 2 {
            ls_r[0] *= 0.62;
            unsafe { std::ptr::write_unaligned((lp + 0x20) as *mut [f32; 4], ls_r) };
        }
        let lq = Quat::new(lq_r[0], lq_r[1], lq_r[2], lq_r[3]).normalize();
        let lt = Vec3::new(lt_r[0], lt_r[1], lt_r[2]);
        let ls = Vec3::new(ls_r[0], ls_r[1], ls_r[2]);
        let oq = cur_pq.mul(lq).normalize();
        let scaled_lt = Vec3::new(cur_ps.x * lt.x, cur_ps.y * lt.y, cur_ps.z * lt.z);
        let ot = cur_pt.add(cur_pq.rotate_vec(scaled_lt));
        let os = Vec3::new(cur_ps.x * ls.x, cur_ps.y * ls.y, cur_ps.z * ls.z);
        let dst = obj_base + sl * 0x30;
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [oq.x, oq.y, oq.z, oq.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [ot.x, ot.y, ot.z, 0.0]);
            std::ptr::write_unaligned((dst + 0x20) as *mut [f32; 4], [os.x, os.y, os.z, 0.0]);
        }
        cur_pq = oq;
        cur_pt = ot;
        cur_ps = os;
    }
}

/// Computes actor 1's (female / Lucia's) live world-space vaginal entrance (`FR1_VAGINA_IN_PELVIS` in
/// `SKEL_Pelvis` local space, verified from `core_restofworld.rpf @ 0xb01010`) and publishes it lock-free
/// so actor 0's head gently tracks toward it during cunnilingus / facesitting / mutual 69.
unsafe fn publish_oral_vagina_target(skel: usize, st: &DriverState) {
    let open = f32::from_bits(ORAL_MOUTH_OPEN_BITS.load(Ordering::Relaxed));
    if open <= 0.005 {
        ORAL_VAGINA_TARGET_VALID.store(false, Ordering::Release);
        return;
    }
    let Some(actor) = st.actors[1].as_ref() else { return };
    if actor.skel != skel {
        return;
    }
    let pelvis_idx = ACTOR_PELVIS_IDX[1].load(Ordering::Relaxed);
    if pelvis_idx < 0 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || pelvis_idx >= total_bones || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot = unsafe { rd::<i16>(remap_base + (pelvis_idx as usize) * 2) }.unwrap_or(-1);
    if slot < 0 || (slot as i32) >= active_slots {
        return;
    }
    let pp = obj_base + (slot as usize) * 0x30;
    let pq_r = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let pt_r = unsafe { rd::<[f32; 3]>(pp + 0x10) }.unwrap_or([0.0; 3]);
    let pq = Quat::new(pq_r[0], pq_r[1], pq_r[2], pq_r[3]).normalize();
    let pt = Vec3::new(pt_r[0], pt_r[1], pt_r[2]);
    let vag_obj = pt.add(pq.rotate_vec(FR1_VAGINA_IN_PELVIS));

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(actor_morph_offset_world(1));
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;
    let vag_w = world_pos.add(vag_obj.rotate_z(world_yaw));
    if vag_w.x.is_finite() && vag_w.y.is_finite() && vag_w.z.is_finite() {
        ORAL_VAGINA_TARGET_W[0].store(vag_w.x.to_bits(), Ordering::Relaxed);
        ORAL_VAGINA_TARGET_W[1].store(vag_w.y.to_bits(), Ordering::Relaxed);
        ORAL_VAGINA_TARGET_W[2].store(vag_w.z.to_bits(), Ordering::Relaxed);
        ORAL_VAGINA_TARGET_VALID.store(true, Ordering::Release);
    }
}

/// Gently aims actor 0's (male partner's) `SKEL_Head` face (+Y) toward actor 1's live `FR1_VAGINA_IN_PELVIS`
/// target during `OralRole::MaleToFemale` / `Mutual69` stages (clamped to ±22 deg so neck anatomy stays
/// completely natural). Runs right before `part1+` rebuild so all facial/jaw/tongue/eye/hair bones follow
/// in lockstep with zero lag.
unsafe fn apply_male_oral_head_track(skel: usize, st: &DriverState, part0_split: i32) {
    if !ORAL_VAGINA_TARGET_VALID.load(Ordering::Acquire) {
        return;
    }
    let open = f32::from_bits(ORAL_MOUTH_OPEN_BITS.load(Ordering::Relaxed));
    if open <= 0.005 {
        return;
    }
    let Some(actor) = st.actors[0].as_ref() else { return };
    if actor.skel != skel {
        return;
    }
    let head_idx = ACTOR_HEAD_IDX[0].load(Ordering::Relaxed);
    if head_idx < 0 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || head_idx >= total_bones || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot_of = |bidx: i32| -> Option<usize> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s >= 0 && (s as i32) < active_slots { Some(s as usize) } else { None }
    };
    let Some(head_slot) = slot_of(head_idx) else { return };

    let hp = obj_base + head_slot * 0x30;
    let hq_r = unsafe { rd::<[f32; 4]>(hp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let ht_r = unsafe { rd::<[f32; 3]>(hp + 0x10) }.unwrap_or([0.0; 3]);
    let hq = Quat::new(hq_r[0], hq_r[1], hq_r[2], hq_r[3]).normalize();
    let ht = Vec3::new(ht_r[0], ht_r[1], ht_r[2]);

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let world_pos0 = st.effective_anchor(sblend).add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw));
    let world_yaw0 = st.anchor_yaw + interp_yaw + actor.nudge_yaw;

    let vag_w = Vec3::new(
        f32::from_bits(ORAL_VAGINA_TARGET_W[0].load(Ordering::Relaxed)),
        f32::from_bits(ORAL_VAGINA_TARGET_W[1].load(Ordering::Relaxed)),
        f32::from_bits(ORAL_VAGINA_TARGET_W[2].load(Ordering::Relaxed)),
    );
    let head_w = world_pos0.add(ht.rotate_z(world_yaw0));
    let target_w = vag_w.sub(head_w);
    let dist_sq = target_w.len_sq();
    // Only engage when actor0's head is within plausible cunnilingus / facesitting proximity (5 cm .. 45 cm).
    if !(0.0025..=0.2025).contains(&dist_sq) {
        return;
    }

    let target_dir_obj = target_w.rotate_z(-world_yaw0).normalize();
    let cur_fwd_obj = hq.rotate_vec(Vec3::new(0.0, 1.0, 0.0)).normalize();
    let w_blend = (open.clamp(0.0, 1.0) * 0.85).clamp(0.0, 0.85);
    let dq_obj = Quat::IDENTITY.slerp(
        quat_from_to_clamped(cur_fwd_obj, target_dir_obj, 22.0f32.to_radians()),
        w_blend,
    );

    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0) } else { 0 };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);
    let parent_idx = unsafe { get_bone_parent(head_idx, part0_count, part0_parents, extra_parents) };
    let Some(pslot) = slot_of(parent_idx) else { return };
    let pp = obj_base + pslot * 0x30;
    let pq_r = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let pq = Quat::new(pq_r[0], pq_r[1], pq_r[2], pq_r[3]).normalize();

    let head_loc_ptr = pose_buf + head_slot * 0x30;
    let hlq_r = unsafe { rd::<[f32; 4]>(head_loc_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let hlq_old = Quat::new(hlq_r[0], hlq_r[1], hlq_r[2], hlq_r[3]).normalize();
    let dq_parent = pq.conj().mul(dq_obj).mul(pq).normalize();
    let hlq_new = dq_parent.mul(hlq_old).normalize();
    let oq_new = pq.mul(hlq_new).normalize();
    unsafe {
        std::ptr::write_unaligned(head_loc_ptr as *mut [f32; 4], [hlq_new.x, hlq_new.y, hlq_new.z, hlq_new.w]);
        std::ptr::write_unaligned(hp as *mut [f32; 4], [oq_new.x, oq_new.y, oq_new.z, oq_new.w]);
        if head_idx + 1 < part0_split {
            let _ = rebuild_object_matrices_range(skel, head_idx + 1, part0_split);
        }
    }

    let should_log = MALE_ORAL_TRACK_LOG_BUDGET
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_sub(1))
        .is_ok();
    if should_log {
        let corr_deg = 2.0 * dq_obj.w.abs().min(1.0).acos().to_degrees();
        tracing::info!(
            "intimacy[male_oral] tracking actor0 head -> FR1_VAGINA_IN_PELVIS (dist={:.3}m, corr={:.1}deg, open={:.2})",
            dist_sq.sqrt(),
            corr_deg,
            open
        );
    }
}

/// Resolves `part0` torso endpoints (`SKEL_Pelvis`, `SKEL_Spine3`) and L/R arm chains
/// (`SKEL_{L,R}_UpperArm`, `SKEL_{L,R}_Forearm`, `SKEL_{L,R}_Hand`) for runtime arm clearance.
fn resolve_arm_clearance_rig(skel: usize) -> ArmClearanceRig {
    let idx = |name: &str| bone_index_from_tag(skel, joaat32(name)).unwrap_or(-1);
    let idx_or = |a: &str, b: &str| {
        bone_index_from_tag(skel, joaat32(a))
            .or_else(|| bone_index_from_tag(skel, joaat32(b)))
            .unwrap_or(-1)
    };
    ArmClearanceRig {
        pelvis_idx: idx("SKEL_Pelvis"),
        spine2_idx: idx("SKEL_Spine2"),
        spine3_idx: idx("SKEL_Spine3"),
        neck0_idx: idx("SKEL_Neck0"),
        head_idx: idx("SKEL_Head"),
        butt: [idx("BM_L_Butt"), idx("BM_R_Butt")],
        hip_side: [idx("MH_L_HipSide"), idx("MH_R_HipSide")],
        breast_full: [
            idx_or("SEC_L_Full_Breast", "BM_L_Breast"),
            idx_or("SEC_R_Full_Breast", "BM_R_Breast"),
        ],
        breast_mid: [idx("SEC_L_Mid_Breast"), idx("SEC_R_Mid_Breast")],
        arms: [
            [idx("SKEL_L_UpperArm"), idx("SKEL_L_Forearm"), idx("SKEL_L_Hand")],
            [idx("SKEL_R_UpperArm"), idx("SKEL_R_Forearm"), idx("SKEL_R_Hand")],
        ],
        finger20: [idx("SKEL_L_Finger20"), idx("SKEL_R_Finger20")],
        finger02: [idx("SKEL_L_Finger02"), idx("SKEL_R_Finger02")],
        legs: [
            [idx("SKEL_L_Thigh"), idx("SKEL_L_Calf")],
            [idx("SKEL_R_Thigh"), idx("SKEL_R_Calf")],
        ],
        feet: [
            [idx("SKEL_L_Foot"), idx("SKEL_L_Toe0")],
            [idx("SKEL_R_Foot"), idx("SKEL_R_Toe0")],
        ],
    }
}

/// Base partner torso cylinder radius (meters) around `SKEL_Pelvis..SKEL_Spine3`, dynamically
/// scaled up by live VICBBE / OBody breast & waist morphs in `morph_scaled_torso_radius`.
#[cfg(test)]
const ARM_TORSO_CLEARANCE_RADIUS_M: f32 = 0.148;
#[cfg(test)]
const ARM_HEAD_CLEARANCE_RADIUS_M: f32 = 0.122;
#[cfg(test)]
const LEG_TORSO_CLEARANCE_RADIUS_M: f32 = 0.140;

#[cfg(test)]
#[inline]
pub(crate) fn morph_scaled_torso_radius(partner_idx: usize, waist_scale: f32, breast_scale: f32) -> f32 {
    if partner_idx == 1 {
        let extra = (breast_scale - 1.0).max(0.0) * 0.032 + (waist_scale - 1.0).max(0.0) * 0.025;
        (ARM_TORSO_CLEARANCE_RADIUS_M + extra).clamp(ARM_TORSO_CLEARANCE_RADIUS_M, 0.195)
    } else {
        ARM_TORSO_CLEARANCE_RADIUS_M
    }
}

/// Pure analytical forearm/hand clearance against the partner's head sphere `(head_pos, head_radius)`.
#[cfg(test)]
pub(crate) fn solve_arm_head_clearance_obj(
    ua: Vec3,
    fa: Vec3,
    hd: Vec3,
    head_pos: Vec3,
    head_radius: f32,
) -> Option<Quat> {
    let seg = hd.sub(fa);
    let seg_len_sq = seg.len_sq();
    let ua_vec = fa.sub(ua);
    if seg_len_sq < 0.005 || ua_vec.len_sq() < 0.01 {
        return None;
    }
    let t = (head_pos.sub(fa).dot(seg) / seg_len_sq).clamp(0.0, 1.0);
    let closest = fa.add(seg.scale(t));
    let delta = closest.sub(head_pos);
    let dist = delta.len_sq().sqrt();
    if dist >= head_radius {
        return None;
    }
    let mut out_dir = if dist > 1e-4 {
        delta.scale(1.0 / dist)
    } else {
        fa.sub(head_pos).normalize()
    };
    if out_dir.len_sq() < 1e-4 {
        return None;
    }
    out_dir = out_dir.normalize();
    let pen = head_radius - dist;
    let ua_dir = ua_vec.normalize();
    let perp = out_dir.sub(ua_dir.scale(out_dir.dot(ua_dir)));
    let plen = perp.len_sq().sqrt();
    if plen < 0.12 {
        return None;
    }
    let fa_target = fa.add(perp.scale((pen * 1.25) / plen.max(0.45)));
    Some(quat_from_to_clamped(ua_dir, fa_target.sub(ua).normalize(), 32.0f32.to_radians()))
}

/// Pure analytical thigh/knee clearance against partner upper torso (`torso_a -> torso_b`).
/// Gently abducts `SKEL_L/R_Thigh` outward (<= 30 deg) when a thigh/knee stabs through the partner's chest/belly.
#[cfg(test)]
pub(crate) fn solve_thigh_torso_clearance_obj(
    thg: Vec3,
    clf: Vec3,
    torso_a: Vec3,
    torso_b: Vec3,
    torso_radius: f32,
) -> Option<Quat> {
    let ab = torso_b.sub(torso_a);
    let leg_vec = clf.sub(thg);
    if ab.len_sq() < 0.02 || leg_vec.len_sq() < 0.02 {
        return None;
    }
    let (d_min, p_leg, p_spine) = closest_arm_to_torso_axis(thg.lerp(clf, 0.35), clf, torso_a, torso_b);
    if d_min >= torso_radius {
        return None;
    }
    let spine_axis = ab.normalize();
    let proj_perp = |v: Vec3| -> Vec3 { v.sub(spine_axis.scale(v.dot(spine_axis))) };
    let mut out_dir = proj_perp(p_leg.sub(p_spine));
    if out_dir.len_sq() < 1e-4 {
        out_dir = proj_perp(thg.sub(p_spine));
    }
    if out_dir.len_sq() < 1e-4 {
        return None;
    }
    out_dir = out_dir.normalize();
    let leg_dir = leg_vec.normalize();
    let perp = out_dir.sub(leg_dir.scale(out_dir.dot(leg_dir)));
    let plen = perp.len_sq().sqrt();
    if plen < 0.15 {
        return None;
    }
    let pen = torso_radius - d_min;
    let clf_target = clf.add(perp.scale((pen * 1.25) / plen.max(0.45)));
    Some(quat_from_to_clamped(leg_dir, clf_target.sub(thg).normalize(), 30.0f32.to_radians()))
}

/// Computes the closest distance and contact points `(min_dist, p_seg, p_spine)` between an arm
/// segment `(p0 -> p1)` and the partner's torso spine segment `(torso_a -> torso_b)`, restricted
/// to `u in [0.15, 1.05]` along `torso_a -> torso_b` (waist through upper chest, preserving lower
/// pelvic/hip/thigh contact).
#[cfg(test)]
#[inline]
fn closest_arm_to_torso_axis(p0: Vec3, p1: Vec3, torso_a: Vec3, torso_b: Vec3) -> (f32, Vec3, Vec3) {
    let ab = torso_b.sub(torso_a);
    let ab_len_sq = ab.len_sq().max(1e-6);
    let mut best_d_sq = f32::MAX;
    let mut best_arm = p0;
    let mut best_spine = torso_a;
    for step in 0..=8 {
        let t = (step as f32) * 0.125;
        let pa = p0.lerp(p1, t);
        let u = (pa.sub(torso_a).dot(ab) / ab_len_sq).clamp(0.15, 1.05);
        let ps = torso_a.add(ab.scale(u));
        let d_sq = pa.sub(ps).len_sq();
        if d_sq < best_d_sq {
            best_d_sq = d_sq;
            best_arm = pa;
            best_spine = ps;
        }
    }
    (best_d_sq.sqrt(), best_arm, best_spine)
}

/// Pure analytical arm-around-torso clearance solver in the acting ped's object space.
/// Returns `Some((dq_upper_arm, dq_forearm))` ONLY when the forearm or lower upper-arm penetrates
/// the partner's torso cylinder `(torso_a -> torso_b, radius = torso_radius)`. Smoothly abducts
/// the elbow outward around the natural shoulder-side of the ribcage and optionally adjusts the
/// forearm so arms/hands wrap around the outside of the body instead of stabbing through it.
#[cfg(test)]
pub(crate) fn solve_arm_torso_clearance_obj(
    ua: Vec3,
    fa: Vec3,
    hd: Vec3,
    torso_a: Vec3,
    torso_b: Vec3,
    torso_radius: f32,
) -> Option<(Quat, Quat)> {
    let ab = torso_b.sub(torso_a);
    let ua_vec = fa.sub(ua);
    let fa_vec = hd.sub(fa);
    if ab.len_sq() < 0.02 || ua_vec.len_sq() < 0.01 || fa_vec.len_sq() < 0.01 {
        return None;
    }

    let (d_fa, p_arm, p_spine) = closest_arm_to_torso_axis(fa, hd, torso_a, torso_b);
    let (d_ua, _, _) = closest_arm_to_torso_axis(ua.lerp(fa, 0.5), fa, torso_a, torso_b);
    let d_min = d_fa.min(d_ua);
    if d_min >= torso_radius {
        return None;
    }

    let spine_axis = ab.normalize();
    let proj_perp = |v: Vec3| -> Vec3 { v.sub(spine_axis.scale(v.dot(spine_axis))) };
    let el_perp = proj_perp(fa.sub(p_spine));
    let sh_perp = proj_perp(ua.sub(p_spine));
    let arm_perp = proj_perp(p_arm.sub(p_spine));
    let ua_dir = ua_vec.normalize();

    // Compute a sideways ribcage-wrap tangent perpendicular to both `spine_axis` and the
    // shoulder-to-spine vector so an arm aiming straight at the torso center sweeps cleanly
    // around the side of the ribcage instead of trying to retract along its own bone length.
    let mut out_dir = el_perp.add(sh_perp.scale(0.35));
    if out_dir.len_sq() < 1e-4 {
        out_dir = arm_perp;
    }
    if sh_perp.len_sq() > 1e-4 {
        let mut tang = spine_axis.cross(sh_perp).normalize();
        // Pick the side of the ribcage the elbow (or shoulder/hand) already favors.
        let side_ref = el_perp.add(arm_perp.scale(0.5));
        let side_dot = side_ref.dot(tang);
        if side_dot < -1e-4 {
            tang = tang.scale(-1.0);
        }
        // When `out_dir` is mostly parallel to `ua_dir` (head-on poke toward spine center),
        // blend in the perpendicular ribcage tangent so rotation actually abducts the arm sideways.
        let align = if out_dir.len_sq() > 1e-4 {
            out_dir.normalize().dot(ua_dir).abs()
        } else {
            1.0
        };
        if align > 0.45 {
            let w = ((align - 0.45) / 0.55).clamp(0.0, 1.0);
            let base = if out_dir.len_sq() > 1e-4 { out_dir.normalize() } else { tang };
            out_dir = base.scale(1.0 - w * 0.85).add(tang.scale(w * 0.85));
        }
    }
    if out_dir.len_sq() < 1e-4 {
        return None;
    }
    out_dir = out_dir.normalize();

    let pen = torso_radius - d_min;
    // Project push direction perpendicular to `ua_dir` so shoulder rotation achieves the full
    // desired outward clearance without wasting magnitude along the bone axis.
    let t_ua = out_dir.sub(ua_dir.scale(out_dir.dot(ua_dir)));
    let t_ua_len = t_ua.len_sq().sqrt();
    let dq_ua = if t_ua_len > 0.15 {
        let push_dir = t_ua.scale(1.0 / t_ua_len);
        let eff_push = (pen * 1.35) / t_ua_len.max(0.45);
        let fa_target = fa.add(push_dir.scale(eff_push));
        quat_from_to_clamped(ua_dir, fa_target.sub(ua).normalize(), 45.0f32.to_radians())
    } else {
        Quat::IDENTITY
    };

    let fa1 = ua.add(dq_ua.rotate_vec(ua_vec));
    let hd1 = ua.add(dq_ua.rotate_vec(hd.sub(ua)));
    let (d1, _, _) = closest_arm_to_torso_axis(fa1, hd1, torso_a, torso_b);
    let dq_fa = if d1 < torso_radius {
        let pen1 = torso_radius - d1;
        let fa_dir1 = hd1.sub(fa1).normalize();
        let t_fa = out_dir.sub(fa_dir1.scale(out_dir.dot(fa_dir1)));
        let t_fa_len = t_fa.len_sq().sqrt();
        if t_fa_len > 0.15 {
            let push_dir = t_fa.scale(1.0 / t_fa_len);
            let eff_push = (pen1 * 1.30) / t_fa_len.max(0.45);
            let hd_target = hd1.add(push_dir.scale(eff_push));
            quat_from_to_clamped(fa_dir1, hd_target.sub(fa1).normalize(), 36.0f32.to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    Some((dq_ua, dq_fa))
}

/// Tapered anatomical collision capsule in actor object space (`u in [u_min..u_max]`, radius
/// linearly interpolated from `r_a` to `r_b`). Used by the Round 2 multi-capsule arm/hand/finger
/// & leg/calf clearance solver so hands wrap cleanly around hips, buttocks, thighs, waist, chest,
/// shoulders, neck, and head without stalling on head-on pokes or fighting neighboring capsules.
#[derive(Clone, Copy)]
pub(crate) struct CapsuleCol {
    pub(crate) a: Vec3,
    pub(crate) b: Vec3,
    pub(crate) r_a: f32,
    pub(crate) r_b: f32,
    pub(crate) u_min: f32,
    pub(crate) u_max: f32,
    pub(crate) check_ua: bool,
    pub(crate) is_self: bool,
}

impl CapsuleCol {
    #[inline]
    pub(crate) fn sphere(c: Vec3, r: f32) -> Self {
        Self { a: c, b: c, r_a: r, r_b: r, u_min: 0.0, u_max: 1.0, check_ua: true, is_self: false }
    }

    #[inline]
    pub(crate) fn tapered(a: Vec3, b: Vec3, r_a: f32, r_b: f32, u_min: f32, u_max: f32) -> Self {
        Self { a, b, r_a, r_b, u_min, u_max, check_ua: true, is_self: false }
    }

    #[inline]
    pub(crate) fn self_sphere(c: Vec3, r: f32, check_ua: bool) -> Self {
        Self { a: c, b: c, r_a: r, r_b: r, u_min: 0.0, u_max: 1.0, check_ua, is_self: true }
    }

    #[inline]
    pub(crate) fn self_tapered(
        a: Vec3,
        b: Vec3,
        r_a: f32,
        r_b: f32,
        u_min: f32,
        u_max: f32,
        check_ua: bool,
    ) -> Self {
        Self { a, b, r_a, r_b, u_min, u_max, check_ua, is_self: true }
    }

    fn segment_penetration_r(&self, p0: Vec3, p1: Vec3, limb_r: f32) -> Option<(f32, Vec3, f32)> {
        let ab = self.b.sub(self.a);
        let ab_len_sq = ab.len_sq();
        let mut best_pen = 0.0f32;
        let mut best_dir = Vec3::ZERO;
        let mut best_t = 0.5f32;
        for step in 0..=8 {
            let t = (step as f32) * 0.125;
            let pa = p0.lerp(p1, t);
            let (u, ps) = if ab_len_sq > 1e-6 {
                let u = (pa.sub(self.a).dot(ab) / ab_len_sq).clamp(self.u_min, self.u_max);
                (u, self.a.add(ab.scale(u)))
            } else {
                (0.0, self.a)
            };
            let u_norm = if (self.u_max - self.u_min).abs() > 1e-4 {
                ((u - self.u_min) / (self.u_max - self.u_min)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let rad = self.r_a + (self.r_b - self.r_a) * u_norm + limb_r;
            let diff = pa.sub(ps);
            let dist = diff.len_sq().sqrt();
            let pen = rad - dist;
            if pen > best_pen {
                best_pen = pen;
                best_t = t;
                best_dir = if dist > 1e-4 {
                    diff.scale(1.0 / dist)
                } else if ab_len_sq > 1e-6 {
                    let ax = ab.normalize();
                    let ref_v = if ax.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
                    ax.cross(ref_v).normalize()
                } else {
                    Vec3::new(0.0, 1.0, 0.0)
                };
            }
        }
        if best_pen > 0.002 && best_dir.len_sq() > 0.1 {
            Some((best_pen, best_dir.normalize(), best_t))
        } else {
            None
        }
    }

    #[cfg(test)]
    fn segment_penetration(&self, p0: Vec3, p1: Vec3) -> Option<(f32, Vec3, f32)> {
        self.segment_penetration_r(p0, p1, 0.0)
    }
}

/// Round 4 Unified Partner + Self-Body Surface-Hugging Arm Solver.
/// 1. Evaluates BOTH partner capsules (`!is_self`) AND actor's own non-adjacent body capsules (`is_self`:
///    own thighs, calves, buttocks, hips, breasts, torso, head) simultaneously so clearing partner clipping
///    can NEVER drive forearms/hands into the actor's own thighs/calves/breasts (fixes `03_missionary_slow`).
/// 2. Damped zero-overshoot step + elbow-hinge-first priority keep hands flush on skin instead of hovering
///    in mid-air (`06_cowgirl`, `08_doggystyle_slow`), while conjugating `dq_fa` into the post-shoulder frame
///    so it remains 100% pure local `+Z` hinge rotation that survives `clamp_elbow_hinge_local` live!
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_arm_multi_capsule_r4(
    ua: Vec3,
    fa: Vec3,
    hd: Vec3,
    hand_tip: Vec3,
    thumb_tip: Option<Vec3>,
    elbow_z_obj: Vec3,
    arm_thick: f32,
    capsules: &[CapsuleCol],
    torso_axis: Vec3,
    torso_center: Vec3,
    max_ua_deg: f32,
    max_fa_deg: f32,
) -> Option<(Quat, Quat)> {
    let ua_vec = fa.sub(ua);
    let fa_vec = hd.sub(fa);
    if ua_vec.len_sq() < 0.01 || fa_vec.len_sq() < 0.01 {
        return None;
    }
    let ua_dir = ua_vec.normalize();
    let r_ua = (0.042 * arm_thick).clamp(0.036, 0.058);
    let r_fa = (0.034 * arm_thick).clamp(0.029, 0.048);
    let r_hd = 0.020f32;
    let r_th = 0.016f32;

    let sh_rel = ua.sub(torso_center);
    let sh_perp = if torso_axis.len_sq() > 0.5 {
        sh_rel.sub(torso_axis.scale(sh_rel.dot(torso_axis)))
    } else {
        sh_rel
    };

    let dir_for_cap = |cap: &CapsuleCol, raw_dir: Vec3, bone_dir: Vec3| -> Vec3 {
        if cap.is_self {
            if cap.check_ua && raw_dir.dot(bone_dir).abs() > 0.45 {
                let ab_raw = cap.b.sub(cap.a);
                if ab_raw.len_sq() > 0.0025 {
                    let ab = ab_raw.normalize();
                    let mut lat = ab.cross(bone_dir);
                    if lat.len_sq() > 0.01 {
                        lat = lat.normalize();
                        let sh_side = ua.sub(cap.a.lerp(cap.b, 0.4));
                        if sh_side.dot(lat) < 0.0 {
                            lat = lat.scale(-1.0);
                        }
                        let align = raw_dir.dot(bone_dir).abs();
                        let w = ((align - 0.45) / 0.55).clamp(0.0, 1.0) * 0.85;
                        return raw_dir.scale(1.0 - w).add(lat.scale(w)).normalize();
                    }
                }
            }
            return raw_dir;
        }
        if raw_dir.dot(bone_dir).abs() <= 0.50 || torso_axis.len_sq() < 0.5 {
            return raw_dir;
        }
        let mut tang = torso_axis.cross(bone_dir);
        if tang.len_sq() < 0.01 {
            tang = torso_axis.cross(raw_dir);
        }
        if tang.len_sq() > 0.01 {
            tang = tang.normalize();
            let side_ref = sh_perp.add(fa.sub(torso_center).scale(0.4));
            if side_ref.dot(tang) < 0.0 {
                tang = tang.scale(-1.0);
            }
            let align = raw_dir.dot(bone_dir).abs();
            let w = ((align - 0.50) / 0.50).clamp(0.0, 1.0) * 0.78;
            return raw_dir.scale(1.0 - w).add(tang.scale(w)).normalize();
        }
        raw_dir
    };

    // Step A: Upper-arm penetration + gentle proximal forearm pull (`dq_ua_a`).
    let mut elbow_push = Vec3::ZERO;
    let mut elbow_max_pen = 0.0f32;
    let mut any_pen = 0.0f32;

    for cap in capsules {
        if cap.check_ua {
            if let Some((pen, dir, _)) = cap.segment_penetration_r(ua.lerp(fa, 0.30), fa, r_ua) {
                let d = dir_for_cap(cap, dir, ua_dir);
                elbow_push = elbow_push.add(d.scale(pen));
                elbow_max_pen = elbow_max_pen.max(pen);
                any_pen = any_pen.max(pen);
            }
        }
        if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(fa, hd, r_fa) {
            let d = dir_for_cap(cap, dir, ua_dir);
            let w = (0.55 * (1.0 - seg_t * 0.55)).clamp(0.22, 0.55);
            elbow_push = elbow_push.add(d.scale(pen * w));
            elbow_max_pen = elbow_max_pen.max(pen * w);
            any_pen = any_pen.max(pen);
        }
        if hand_tip.sub(hd).len_sq() > 0.0004 {
            if let Some((pen, _, _)) = cap.segment_penetration_r(hd, hand_tip, r_hd) {
                any_pen = any_pen.max(pen);
            }
        }
        if let Some(th) = thumb_tip {
            if th.sub(hd).len_sq() > 0.0003 {
                if let Some((pen, _, _)) = cap.segment_penetration_r(hd, th, r_th) {
                    any_pen = any_pen.max(pen);
                }
            }
        }
    }

    if any_pen < 0.003 {
        return None;
    }

    let dq_ua_a = if elbow_push.len_sq() > 1e-6 && elbow_max_pen >= 0.003 {
        let out_dir = elbow_push.normalize();
        let t_ua = out_dir.sub(ua_dir.scale(out_dir.dot(ua_dir)));
        let t_len = t_ua.len_sq().sqrt();
        if t_len > 0.10 {
            let push_dir = t_ua.scale(1.0 / t_len);
            let mag = (elbow_max_pen * 0.90) / t_len.max(0.55);
            let fa_target = fa.add(push_dir.scale(mag));
            quat_from_to_clamped(ua_dir, fa_target.sub(ua).normalize(), (max_ua_deg * 0.75).to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    // Step B: Pure `+Z` elbow hinge first on forearm/palm/thumb (natural skin-hugging clearance!).
    let fa1 = ua.add(dq_ua_a.rotate_vec(ua_vec));
    let hd1 = ua.add(dq_ua_a.rotate_vec(hd.sub(ua)));
    let tip1 = ua.add(dq_ua_a.rotate_vec(hand_tip.sub(ua)));
    let th1 = thumb_tip.map(|th| ua.add(dq_ua_a.rotate_vec(th.sub(ua))));
    let fa_dir1 = hd1.sub(fa1).normalize();
    let elbow_axis1 = dq_ua_a.rotate_vec(elbow_z_obj).normalize();

    let mut hinge_push = Vec3::ZERO;
    let mut hinge_max_pen = 0.0f32;
    let mut hinge_pt1 = tip1;
    for cap in capsules {
        if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(fa1, hd1, r_fa) {
            let d = dir_for_cap(cap, dir, fa_dir1);
            hinge_push = hinge_push.add(d.scale(pen));
            if pen > hinge_max_pen {
                hinge_max_pen = pen;
                hinge_pt1 = fa1.lerp(hd1, seg_t);
            }
        }
        if tip1.sub(hd1).len_sq() > 0.0004 {
            if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd1, tip1, r_hd) {
                let d = dir_for_cap(cap, dir, fa_dir1);
                hinge_push = hinge_push.add(d.scale(pen));
                if pen > hinge_max_pen {
                    hinge_max_pen = pen;
                    hinge_pt1 = hd1.lerp(tip1, seg_t);
                }
            }
        }
        if let Some(th) = th1 {
            if th.sub(hd1).len_sq() > 0.0003 {
                if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd1, th, r_th) {
                    let d = dir_for_cap(cap, dir, fa_dir1);
                    hinge_push = hinge_push.add(d.scale(pen));
                    if pen > hinge_max_pen {
                        hinge_max_pen = pen;
                        hinge_pt1 = hd1.lerp(th, seg_t);
                    }
                }
            }
        }
    }

    let dq_fa_1 = if hinge_max_pen >= 0.003 && hinge_push.len_sq() > 1e-6 && elbow_axis1.len_sq() > 0.5 {
        let r_vec = hinge_pt1.sub(fa1);
        let tang = elbow_axis1.cross(r_vec);
        let tsq = tang.len_sq();
        if tsq > 0.002 {
            let tlen = tsq.sqrt();
            let out_dir = hinge_push.normalize();
            let align = out_dir.dot(tang.scale(1.0 / tlen));
            if align.abs() > 0.25 {
                let dtheta = ((hinge_max_pen * 0.90) * align.signum() / (tlen * align.abs().max(0.45)))
                    .clamp(-max_fa_deg.to_radians(), max_fa_deg.to_radians());
                Quat::from_axis_angle(elbow_axis1, dtheta).normalize()
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    // Step C: Residual lateral/self-thigh clearance via damped 3-DOF shoulder ball-and-socket rotation!
    let hd2 = fa1.add(dq_fa_1.rotate_vec(hd1.sub(fa1)));
    let tip2 = fa1.add(dq_fa_1.rotate_vec(tip1.sub(fa1)));
    let th2 = th1.map(|th| fa1.add(dq_fa_1.rotate_vec(th.sub(fa1))));
    let fa_dir2 = hd2.sub(fa1).normalize();

    let mut res_push = Vec3::ZERO;
    let mut res_max_pen = 0.0f32;
    let mut worst_pt2 = hd2;
    for cap in capsules {
        if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(fa1, hd2, r_fa) {
            let d = dir_for_cap(cap, dir, fa_dir2);
            res_push = res_push.add(d.scale(pen));
            if pen > res_max_pen {
                res_max_pen = pen;
                worst_pt2 = fa1.lerp(hd2, seg_t);
            }
        }
        if tip2.sub(hd2).len_sq() > 0.0004 {
            if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd2, tip2, r_hd) {
                let d = dir_for_cap(cap, dir, fa_dir2);
                res_push = res_push.add(d.scale(pen));
                if pen > res_max_pen {
                    res_max_pen = pen;
                    worst_pt2 = hd2.lerp(tip2, seg_t);
                }
            }
        }
        if let Some(th) = th2 {
            if th.sub(hd2).len_sq() > 0.0003 {
                if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd2, th, r_th) {
                    let d = dir_for_cap(cap, dir, fa_dir2);
                    res_push = res_push.add(d.scale(pen));
                    if pen > res_max_pen {
                        res_max_pen = pen;
                        worst_pt2 = hd2.lerp(th, seg_t);
                    }
                }
            }
        }
    }

    let dq_ua_b = if res_max_pen >= 0.003 && res_push.len_sq() > 1e-6 {
        let arm_lever = worst_pt2.sub(ua);
        if arm_lever.len_sq() > 0.015 {
            let lever_dir = arm_lever.normalize();
            let out_dir = res_push.normalize();
            let perp = out_dir.sub(lever_dir.scale(out_dir.dot(lever_dir)));
            let plen = perp.len_sq().sqrt();
            if plen > 0.08 {
                let target_pt = worst_pt2.add(perp.scale((res_max_pen * 0.92) / (plen * plen.max(0.55))));
                quat_from_to_clamped(lever_dir, target_pt.sub(ua).normalize(), (max_ua_deg * 0.82).to_radians())
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    let dq_ua_total = clamp_quat_angle(dq_ua_b.mul(dq_ua_a).normalize(), max_ua_deg.to_radians());
    // Conjugate `dq_fa_1` into post-`dq_ua_b` object frame so it stays 100% pure local `+Z`!
    let dq_fa_obj = dq_ua_b.mul(dq_fa_1).mul(dq_ua_b.conj()).normalize();

    if dq_ua_total.w.abs() > 0.99999 && dq_fa_obj.w.abs() > 0.99999 {
        None
    } else {
        Some((dq_ua_total, dq_fa_obj))
    }
}

/// Round 4 Damped Zero-Overshoot Leg + Calf + Foot Clearance Solver.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_leg_multi_capsule_r4(
    thg: Vec3,
    clf: Vec3,
    foot: Vec3,
    toe: Option<Vec3>,
    knee_z_obj: Vec3,
    thigh_thick: f32,
    capsules: &[CapsuleCol],
    max_thg_deg: f32,
    max_clf_deg: f32,
) -> Option<(Quat, Quat)> {
    let leg_vec = clf.sub(thg);
    if leg_vec.len_sq() < 0.02 {
        return None;
    }
    let leg_dir = leg_vec.normalize();
    let r_thg = (0.050 * thigh_thick).clamp(0.044, 0.074);
    let r_clf = 0.032f32;
    let r_ft = 0.024f32;

    let mut push = Vec3::ZERO;
    let mut max_pen = 0.0f32;
    for cap in capsules {
        if let Some((pen, dir, _)) = cap.segment_penetration_r(thg.lerp(clf, 0.25), clf, r_thg) {
            push = push.add(dir.scale(pen));
            max_pen = max_pen.max(pen);
        }
        if foot.sub(clf).len_sq() > 0.02 {
            if let Some((pen, dir, _)) = cap.segment_penetration_r(clf, foot, r_clf) {
                push = push.add(dir.scale(pen * 0.55));
                max_pen = max_pen.max(pen * 0.55);
            }
        }
        if let Some(tp) = toe {
            if tp.sub(foot).len_sq() > 0.002 {
                if let Some((pen, dir, _)) = cap.segment_penetration_r(foot, tp, r_ft) {
                    push = push.add(dir.scale(pen * 0.45));
                    max_pen = max_pen.max(pen * 0.45);
                }
            }
        }
    }
    let dq_thg_a = if max_pen >= 0.004 && push.len_sq() > 1e-6 {
        let out_dir = push.normalize();
        let perp = out_dir.sub(leg_dir.scale(out_dir.dot(leg_dir)));
        let plen = perp.len_sq().sqrt();
        if plen > 0.12 {
            let clf_target = clf.add(perp.scale((max_pen * 0.85) / (plen * plen.max(0.58))));
            quat_from_to_clamped(leg_dir, clf_target.sub(thg).normalize(), (max_thg_deg * 0.72).to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    let clf1 = thg.add(dq_thg_a.rotate_vec(leg_vec));
    let foot1 = thg.add(dq_thg_a.rotate_vec(foot.sub(thg)));
    let toe1 = toe.map(|tp| thg.add(dq_thg_a.rotate_vec(tp.sub(thg))));
    let knee_axis1 = dq_thg_a.rotate_vec(knee_z_obj).normalize();
    let mut cpush = Vec3::ZERO;
    let mut cmax = 0.0f32;
    let mut cpt1 = foot1;
    for cap in capsules {
        if foot1.sub(clf1).len_sq() > 0.02 {
            if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(clf1, foot1, r_clf) {
                cpush = cpush.add(dir.scale(pen));
                if pen > cmax {
                    cmax = pen;
                    cpt1 = clf1.lerp(foot1, seg_t);
                }
            }
        }
        if let Some(tp) = toe1 {
            if tp.sub(foot1).len_sq() > 0.002 {
                if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(foot1, tp, r_ft) {
                    cpush = cpush.add(dir.scale(pen));
                    if pen > cmax {
                        cmax = pen;
                        cpt1 = foot1.lerp(tp, seg_t);
                    }
                }
            }
        }
    }
    let dq_clf = if cmax >= 0.004 && cpush.len_sq() > 1e-6 && knee_axis1.len_sq() > 0.5 {
        let r_vec = cpt1.sub(clf1);
        let tang = knee_axis1.cross(r_vec);
        let tsq = tang.len_sq();
        if tsq > 0.004 {
            let tlen = tsq.sqrt();
            let out_dir = cpush.normalize();
            let align = out_dir.dot(tang.scale(1.0 / tlen));
            if align.abs() > 0.18 {
                let dtheta = ((cmax * 0.85) * align.signum() / (tlen * align.abs().max(0.50)))
                    .clamp(-max_clf_deg.to_radians(), max_clf_deg.to_radians());
                Quat::from_axis_angle(knee_axis1, dtheta).normalize()
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    if dq_thg_a.w.abs() > 0.99999 && dq_clf.w.abs() > 0.99999 {
        None
    } else {
        Some((dq_thg_a, dq_clf))
    }
}

/// Round 3 Anatomically Exact 3-DOF Shoulder-Swing + Humeral-Twist + Pure-`+Z`-Elbow Arm Solver (retained for tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_arm_multi_capsule_r3(
    ua: Vec3,
    fa: Vec3,
    hd: Vec3,
    hand_tip: Vec3,
    thumb_tip: Option<Vec3>,
    elbow_z_obj: Vec3,
    arm_thick: f32,
    capsules: &[CapsuleCol],
    torso_axis: Vec3,
    torso_center: Vec3,
    max_ua_deg: f32,
    max_fa_deg: f32,
) -> Option<(Quat, Quat)> {
    let ua_vec = fa.sub(ua);
    let fa_vec = hd.sub(fa);
    if ua_vec.len_sq() < 0.01 || fa_vec.len_sq() < 0.01 {
        return None;
    }
    let ua_dir = ua_vec.normalize();
    let r_ua = (0.044 * arm_thick).clamp(0.038, 0.062);
    let r_fa = (0.036 * arm_thick).clamp(0.030, 0.050);
    let r_hd = 0.022f32;
    let r_th = 0.018f32;

    let sh_rel = ua.sub(torso_center);
    let sh_perp = if torso_axis.len_sq() > 0.5 {
        sh_rel.sub(torso_axis.scale(sh_rel.dot(torso_axis)))
    } else {
        sh_rel
    };

    let wrap_dir = |raw_dir: Vec3, bone_dir: Vec3| -> Vec3 {
        if raw_dir.dot(bone_dir).abs() <= 0.48 || torso_axis.len_sq() < 0.5 {
            return raw_dir;
        }
        let mut tang = torso_axis.cross(bone_dir);
        if tang.len_sq() < 0.01 {
            tang = torso_axis.cross(raw_dir);
        }
        if tang.len_sq() > 0.01 {
            tang = tang.normalize();
            let side_ref = sh_perp.add(fa.sub(torso_center).scale(0.4));
            if side_ref.dot(tang) < 0.0 {
                tang = tang.scale(-1.0);
            }
            let align = raw_dir.dot(bone_dir).abs();
            let w = ((align - 0.48) / 0.52).clamp(0.0, 1.0) * 0.80;
            return raw_dir.scale(1.0 - w).add(tang.scale(w)).normalize();
        }
        raw_dir
    };

    let mut elbow_push = Vec3::ZERO;
    let mut elbow_max_pen = 0.0f32;
    let mut any_pen = 0.0f32;

    for cap in capsules {
        if let Some((pen, dir, _)) = cap.segment_penetration_r(ua.lerp(fa, 0.30), fa, r_ua) {
            let d = wrap_dir(dir, ua_dir);
            elbow_push = elbow_push.add(d.scale(pen));
            elbow_max_pen = elbow_max_pen.max(pen);
            any_pen = any_pen.max(pen);
        }
        if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(fa, hd, r_fa) {
            let d = wrap_dir(dir, ua_dir);
            let w = (1.0 - seg_t * 0.40).clamp(0.60, 1.0);
            elbow_push = elbow_push.add(d.scale(pen * w));
            elbow_max_pen = elbow_max_pen.max(pen * w);
            any_pen = any_pen.max(pen);
        }
        if hand_tip.sub(hd).len_sq() > 0.0004 {
            if let Some((pen, dir, _)) = cap.segment_penetration_r(hd, hand_tip, r_hd) {
                let d = wrap_dir(dir, ua_dir);
                elbow_push = elbow_push.add(d.scale(pen * 0.55));
                elbow_max_pen = elbow_max_pen.max(pen * 0.55);
                any_pen = any_pen.max(pen);
            }
        }
        if let Some(th) = thumb_tip {
            if th.sub(hd).len_sq() > 0.0003 {
                if let Some((pen, dir, _)) = cap.segment_penetration_r(hd, th, r_th) {
                    let d = wrap_dir(dir, ua_dir);
                    elbow_push = elbow_push.add(d.scale(pen * 0.55));
                    elbow_max_pen = elbow_max_pen.max(pen * 0.55);
                    any_pen = any_pen.max(pen);
                }
            }
        }
    }

    if any_pen < 0.003 {
        return None;
    }

    let dq_ua_a = if elbow_push.len_sq() > 1e-6 && elbow_max_pen >= 0.003 {
        let out_dir = elbow_push.normalize();
        let t_ua = out_dir.sub(ua_dir.scale(out_dir.dot(ua_dir)));
        let t_len = t_ua.len_sq().sqrt();
        if t_len > 0.08 {
            let push_dir = t_ua.scale(1.0 / t_len);
            let mag = (elbow_max_pen * 1.15) / t_len.max(0.42);
            let fa_target = fa.add(push_dir.scale(mag));
            quat_from_to_clamped(ua_dir, fa_target.sub(ua).normalize(), (max_ua_deg * 0.72).to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    // Step B: 3-DOF shoulder-pivot rotation (abduction + humeral axial twist around `ua`) for
    // residual forearm/hand/thumb clearance — swings bent forearms cleanly sideways without elbow twist!
    let fa1 = ua.add(dq_ua_a.rotate_vec(ua_vec));
    let hd1 = ua.add(dq_ua_a.rotate_vec(hd.sub(ua)));
    let tip1 = ua.add(dq_ua_a.rotate_vec(hand_tip.sub(ua)));
    let th1 = thumb_tip.map(|th| ua.add(dq_ua_a.rotate_vec(th.sub(ua))));
    let fa_dir1 = hd1.sub(fa1).normalize();

    let mut res_push = Vec3::ZERO;
    let mut res_max_pen = 0.0f32;
    let mut worst_pt1 = hd1;
    for cap in capsules {
        if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(fa1, hd1, r_fa) {
            let d = wrap_dir(dir, fa_dir1);
            res_push = res_push.add(d.scale(pen));
            if pen > res_max_pen {
                res_max_pen = pen;
                worst_pt1 = fa1.lerp(hd1, seg_t);
            }
        }
        if tip1.sub(hd1).len_sq() > 0.0004 {
            if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd1, tip1, r_hd) {
                let d = wrap_dir(dir, fa_dir1);
                res_push = res_push.add(d.scale(pen));
                if pen > res_max_pen {
                    res_max_pen = pen;
                    worst_pt1 = hd1.lerp(tip1, seg_t);
                }
            }
        }
        if let Some(th) = th1 {
            if th.sub(hd1).len_sq() > 0.0003 {
                if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd1, th, r_th) {
                    let d = wrap_dir(dir, fa_dir1);
                    res_push = res_push.add(d.scale(pen));
                    if pen > res_max_pen {
                        res_max_pen = pen;
                        worst_pt1 = hd1.lerp(th, seg_t);
                    }
                }
            }
        }
    }

    let dq_ua_b = if res_max_pen >= 0.003 && res_push.len_sq() > 1e-6 {
        let arm_lever = worst_pt1.sub(ua);
        if arm_lever.len_sq() > 0.015 {
            let lever_dir = arm_lever.normalize();
            let out_dir = res_push.normalize();
            let perp = out_dir.sub(lever_dir.scale(out_dir.dot(lever_dir)));
            let plen = perp.len_sq().sqrt();
            if plen > 0.08 {
                let target_pt = worst_pt1.add(perp.scale((res_max_pen * 1.15) / (plen * plen.max(0.45))));
                quat_from_to_clamped(lever_dir, target_pt.sub(ua).normalize(), (max_ua_deg * 0.72).to_radians())
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    let dq_ua_total = clamp_quat_angle(dq_ua_b.mul(dq_ua_a).normalize(), max_ua_deg.to_radians());

    // Step C: Pure `+Z` elbow hinge flexion/extension around `elbow_axis` (never rejected by elbow clamp!).
    let fa2 = ua.add(dq_ua_total.rotate_vec(ua_vec));
    let hd2 = ua.add(dq_ua_total.rotate_vec(hd.sub(ua)));
    let tip2 = ua.add(dq_ua_total.rotate_vec(hand_tip.sub(ua)));
    let th2 = thumb_tip.map(|th| ua.add(dq_ua_total.rotate_vec(th.sub(ua))));
    let fa_dir2 = hd2.sub(fa2).normalize();
    let elbow_axis = dq_ua_total.rotate_vec(elbow_z_obj).normalize();

    let mut hinge_push = Vec3::ZERO;
    let mut hinge_max_pen = 0.0f32;
    let mut hinge_pt2 = tip2;
    for cap in capsules {
        if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(fa2, hd2, r_fa) {
            let d = wrap_dir(dir, fa_dir2);
            hinge_push = hinge_push.add(d.scale(pen));
            if pen > hinge_max_pen {
                hinge_max_pen = pen;
                hinge_pt2 = fa2.lerp(hd2, seg_t);
            }
        }
        if tip2.sub(hd2).len_sq() > 0.0004 {
            if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd2, tip2, r_hd) {
                let d = wrap_dir(dir, fa_dir2);
                hinge_push = hinge_push.add(d.scale(pen));
                if pen > hinge_max_pen {
                    hinge_max_pen = pen;
                    hinge_pt2 = hd2.lerp(tip2, seg_t);
                }
            }
        }
        if let Some(th) = th2 {
            if th.sub(hd2).len_sq() > 0.0003 {
                if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(hd2, th, r_th) {
                    let d = wrap_dir(dir, fa_dir2);
                    hinge_push = hinge_push.add(d.scale(pen));
                    if pen > hinge_max_pen {
                        hinge_max_pen = pen;
                        hinge_pt2 = hd2.lerp(th, seg_t);
                    }
                }
            }
        }
    }

    let dq_fa = if hinge_max_pen >= 0.003 && hinge_push.len_sq() > 1e-6 && elbow_axis.len_sq() > 0.5 {
        let r_vec = hinge_pt2.sub(fa2);
        let tang = elbow_axis.cross(r_vec);
        let tsq = tang.len_sq();
        if tsq > 0.002 {
            let tlen = tsq.sqrt();
            let out_dir = hinge_push.normalize();
            let align = out_dir.dot(tang.scale(1.0 / tlen));
            if align.abs() > 0.12 {
                let dtheta = ((hinge_max_pen * 1.15) * align.signum() / (tlen * align.abs().max(0.35)))
                    .clamp(-max_fa_deg.to_radians(), max_fa_deg.to_radians());
                Quat::from_axis_angle(elbow_axis, dtheta).normalize()
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    if dq_ua_total.w.abs() > 0.99999 && dq_fa.w.abs() > 0.99999 {
        None
    } else {
        Some((dq_ua_total, dq_fa))
    }
}

/// Round 3 Multi-Capsule Leg + Calf + Foot Clearance Solver with true limb flesh radii,
/// 3-DOF hip swing + femoral axial twist, and pure `+Z` knee hinge flexion on `SKEL_Calf`.
#[cfg(test)]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn solve_leg_multi_capsule_r3(
    thg: Vec3,
    clf: Vec3,
    foot: Vec3,
    toe: Option<Vec3>,
    knee_z_obj: Vec3,
    thigh_thick: f32,
    capsules: &[CapsuleCol],
    max_thg_deg: f32,
    max_clf_deg: f32,
) -> Option<(Quat, Quat)> {
    let leg_vec = clf.sub(thg);
    if leg_vec.len_sq() < 0.02 {
        return None;
    }
    let leg_dir = leg_vec.normalize();
    let r_thg = (0.056 * thigh_thick).clamp(0.048, 0.082);
    let r_clf = 0.036f32;
    let r_ft = 0.028f32;

    let mut push = Vec3::ZERO;
    let mut max_pen = 0.0f32;
    for cap in capsules {
        if let Some((pen, dir, _)) = cap.segment_penetration_r(thg.lerp(clf, 0.22), clf, r_thg) {
            push = push.add(dir.scale(pen));
            max_pen = max_pen.max(pen);
        }
        if foot.sub(clf).len_sq() > 0.02 {
            if let Some((pen, dir, _)) = cap.segment_penetration_r(clf, foot, r_clf) {
                push = push.add(dir.scale(pen * 0.65));
                max_pen = max_pen.max(pen * 0.65);
            }
        }
        if let Some(tp) = toe {
            if tp.sub(foot).len_sq() > 0.002 {
                if let Some((pen, dir, _)) = cap.segment_penetration_r(foot, tp, r_ft) {
                    push = push.add(dir.scale(pen * 0.55));
                    max_pen = max_pen.max(pen * 0.55);
                }
            }
        }
    }
    let dq_thg_a = if max_pen >= 0.004 && push.len_sq() > 1e-6 {
        let out_dir = push.normalize();
        let perp = out_dir.sub(leg_dir.scale(out_dir.dot(leg_dir)));
        let plen = perp.len_sq().sqrt();
        if plen > 0.10 {
            let clf_target = clf.add(perp.scale((max_pen * 1.15) / (plen * plen.max(0.45))));
            quat_from_to_clamped(leg_dir, clf_target.sub(thg).normalize(), (max_thg_deg * 0.75).to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    let clf1 = thg.add(dq_thg_a.rotate_vec(leg_vec));
    let foot1 = thg.add(dq_thg_a.rotate_vec(foot.sub(thg)));
    let toe1 = toe.map(|tp| thg.add(dq_thg_a.rotate_vec(tp.sub(thg))));
    let mut res_push = Vec3::ZERO;
    let mut res_max = 0.0f32;
    let mut worst_pt1 = foot1;
    for cap in capsules {
        if foot1.sub(clf1).len_sq() > 0.02 {
            if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(clf1, foot1, r_clf) {
                res_push = res_push.add(dir.scale(pen));
                if pen > res_max {
                    res_max = pen;
                    worst_pt1 = clf1.lerp(foot1, seg_t);
                }
            }
        }
        if let Some(tp) = toe1 {
            if tp.sub(foot1).len_sq() > 0.002 {
                if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(foot1, tp, r_ft) {
                    res_push = res_push.add(dir.scale(pen));
                    if pen > res_max {
                        res_max = pen;
                        worst_pt1 = foot1.lerp(tp, seg_t);
                    }
                }
            }
        }
    }
    let dq_thg_b = if res_max >= 0.004 && res_push.len_sq() > 1e-6 {
        let lever = worst_pt1.sub(thg);
        if lever.len_sq() > 0.04 {
            let ldir = lever.normalize();
            let out_dir = res_push.normalize();
            let perp = out_dir.sub(ldir.scale(out_dir.dot(ldir)));
            let plen = perp.len_sq().sqrt();
            if plen > 0.08 {
                let target_pt = worst_pt1.add(perp.scale((res_max * 1.15) / (plen * plen.max(0.45))));
                quat_from_to_clamped(ldir, target_pt.sub(thg).normalize(), (max_thg_deg * 0.70).to_radians())
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };
    let dq_thg = clamp_quat_angle(dq_thg_b.mul(dq_thg_a).normalize(), max_thg_deg.to_radians());

    let clf2 = thg.add(dq_thg.rotate_vec(leg_vec));
    let foot2 = thg.add(dq_thg.rotate_vec(foot.sub(thg)));
    let toe2 = toe.map(|tp| thg.add(dq_thg.rotate_vec(tp.sub(thg))));
    let knee_axis = dq_thg.rotate_vec(knee_z_obj).normalize();
    let mut cpush = Vec3::ZERO;
    let mut cmax = 0.0f32;
    let mut cpt2 = foot2;
    for cap in capsules {
        if foot2.sub(clf2).len_sq() > 0.02 {
            if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(clf2, foot2, r_clf) {
                cpush = cpush.add(dir.scale(pen));
                if pen > cmax {
                    cmax = pen;
                    cpt2 = clf2.lerp(foot2, seg_t);
                }
            }
        }
        if let Some(tp) = toe2 {
            if tp.sub(foot2).len_sq() > 0.002 {
                if let Some((pen, dir, seg_t)) = cap.segment_penetration_r(foot2, tp, r_ft) {
                    cpush = cpush.add(dir.scale(pen));
                    if pen > cmax {
                        cmax = pen;
                        cpt2 = foot2.lerp(tp, seg_t);
                    }
                }
            }
        }
    }
    let dq_clf = if cmax >= 0.004 && cpush.len_sq() > 1e-6 && knee_axis.len_sq() > 0.5 {
        let r_vec = cpt2.sub(clf2);
        let tang = knee_axis.cross(r_vec);
        let tsq = tang.len_sq();
        if tsq > 0.004 {
            let tlen = tsq.sqrt();
            let out_dir = cpush.normalize();
            let align = out_dir.dot(tang.scale(1.0 / tlen));
            if align.abs() > 0.12 {
                let dtheta = ((cmax * 1.15) * align.signum() / (tlen * align.abs().max(0.35)))
                    .clamp(-max_clf_deg.to_radians(), max_clf_deg.to_radians());
                Quat::from_axis_angle(knee_axis, dtheta).normalize()
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    if dq_thg.w.abs() > 0.99999 && dq_clf.w.abs() > 0.99999 {
        None
    } else {
        Some((dq_thg, dq_clf))
    }
}

/// Pure analytical multi-capsule arm + forearm + real fingertip clearance step (Round 2, retained for unit tests).
#[cfg(test)]
pub(crate) fn solve_arm_multi_capsule_step_obj(
    ua: Vec3,
    fa: Vec3,
    hd: Vec3,
    hand_tip: Vec3,
    capsules: &[CapsuleCol],
    torso_axis: Vec3,
    torso_center: Vec3,
    max_ua_deg: f32,
    max_fa_deg: f32,
) -> Option<(Quat, Quat)> {
    let ua_vec = fa.sub(ua);
    let fa_vec = hd.sub(fa);
    if ua_vec.len_sq() < 0.01 || fa_vec.len_sq() < 0.01 {
        return None;
    }
    let ua_dir = ua_vec.normalize();
    let sh_rel = ua.sub(torso_center);
    let sh_perp = if torso_axis.len_sq() > 0.5 {
        sh_rel.sub(torso_axis.scale(sh_rel.dot(torso_axis)))
    } else {
        sh_rel
    };

    let wrap_dir = |raw_dir: Vec3, bone_dir: Vec3| -> Vec3 {
        if raw_dir.dot(bone_dir).abs() <= 0.50 || torso_axis.len_sq() < 0.5 {
            return raw_dir;
        }
        let mut tang = torso_axis.cross(bone_dir);
        if tang.len_sq() < 0.01 {
            tang = torso_axis.cross(raw_dir);
        }
        if tang.len_sq() > 0.01 {
            tang = tang.normalize();
            let side_ref = sh_perp.add(fa.sub(torso_center).scale(0.4));
            if side_ref.dot(tang) < 0.0 {
                tang = tang.scale(-1.0);
            }
            let align = raw_dir.dot(bone_dir).abs();
            let w = ((align - 0.50) / 0.50).clamp(0.0, 1.0) * 0.78;
            return raw_dir.scale(1.0 - w).add(tang.scale(w)).normalize();
        }
        raw_dir
    };

    let mut elbow_push = Vec3::ZERO;
    let mut elbow_max_pen = 0.0f32;
    let mut hand_max_pen = 0.0f32;

    for cap in capsules {
        if let Some((pen, dir, _)) = cap.segment_penetration(ua.lerp(fa, 0.35), fa) {
            let d = wrap_dir(dir, ua_dir);
            elbow_push = elbow_push.add(d.scale(pen));
            elbow_max_pen = elbow_max_pen.max(pen);
        }
        if let Some((pen, dir, seg_t)) = cap.segment_penetration(fa, hd) {
            let d_sh = wrap_dir(dir, ua_dir);
            let sh_w = (1.0 - seg_t * 0.45).clamp(0.55, 1.0);
            elbow_push = elbow_push.add(d_sh.scale(pen * sh_w));
            elbow_max_pen = elbow_max_pen.max(pen * sh_w);
            hand_max_pen = hand_max_pen.max(pen);
        }
        if hand_tip.sub(hd).len_sq() > 0.0004 {
            if let Some((pen, dir, _)) = cap.segment_penetration(hd, hand_tip) {
                let d_sh = wrap_dir(dir, ua_dir);
                elbow_push = elbow_push.add(d_sh.scale(pen * 0.65));
                elbow_max_pen = elbow_max_pen.max(pen * 0.65);
                hand_max_pen = hand_max_pen.max(pen);
            }
        }
    }

    if elbow_max_pen < 0.003 && hand_max_pen < 0.003 {
        return None;
    }

    let dq_ua = if elbow_push.len_sq() > 1e-6 {
        let out_dir = elbow_push.normalize();
        let t_ua = out_dir.sub(ua_dir.scale(out_dir.dot(ua_dir)));
        let t_len = t_ua.len_sq().sqrt();
        if t_len > 0.08 {
            let push_dir = t_ua.scale(1.0 / t_len);
            let mag = (elbow_max_pen * 1.18) / t_len.max(0.40);
            let fa_target = fa.add(push_dir.scale(mag));
            quat_from_to_clamped(ua_dir, fa_target.sub(ua).normalize(), max_ua_deg.to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    let fa1 = ua.add(dq_ua.rotate_vec(ua_vec));
    let hd1 = ua.add(dq_ua.rotate_vec(hd.sub(ua)));
    let tip1 = ua.add(dq_ua.rotate_vec(hand_tip.sub(ua)));
    let fa_dir1 = hd1.sub(fa1).normalize();
    let tip_vec1 = tip1.sub(fa1);

    let mut res_push = Vec3::ZERO;
    let mut res_max_pen = 0.0f32;
    for cap in capsules {
        if let Some((pen, dir, _)) = cap.segment_penetration(fa1, hd1) {
            let d = wrap_dir(dir, fa_dir1);
            res_push = res_push.add(d.scale(pen));
            res_max_pen = res_max_pen.max(pen);
        }
        if tip1.sub(hd1).len_sq() > 0.0004 {
            if let Some((pen, dir, _)) = cap.segment_penetration(hd1, tip1) {
                let d = wrap_dir(dir, fa_dir1);
                res_push = res_push.add(d.scale(pen));
                res_max_pen = res_max_pen.max(pen);
            }
        }
    }

    let dq_fa = if res_max_pen > 0.003 && res_push.len_sq() > 1e-6 && tip_vec1.len_sq() > 0.01 {
        let out_dir = res_push.normalize();
        let tip_dir1 = tip_vec1.normalize();
        let t_fa = out_dir.sub(tip_dir1.scale(out_dir.dot(tip_dir1)));
        let t_len = t_fa.len_sq().sqrt();
        if t_len > 0.08 {
            let push_dir = t_fa.scale(1.0 / t_len);
            let mag = (res_max_pen * 1.18) / t_len.max(0.40);
            let tip_target = tip1.add(push_dir.scale(mag));
            quat_from_to_clamped(tip_dir1, tip_target.sub(fa1).normalize(), max_fa_deg.to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    if dq_ua.w.abs() > 0.99999 && dq_fa.w.abs() > 0.99999 {
        None
    } else {
        Some((dq_ua, dq_fa))
    }
}

/// Pure analytical multi-capsule thigh + calf/ankle clearance step (Round 2).
/// Gently abducts `SKEL_L/R_Thigh` and adjusts `SKEL_L/R_Calf` (subsequently guarded by the
/// anatomical knee hinge in `apply_limb_helpers`) when legs/ankles clip partner torso or thighs.
#[cfg(test)]
pub(crate) fn solve_leg_multi_capsule_obj(
    thg: Vec3,
    clf: Vec3,
    foot: Vec3,
    capsules: &[CapsuleCol],
    max_thg_deg: f32,
    max_clf_deg: f32,
) -> Option<(Quat, Quat)> {
    let leg_vec = clf.sub(thg);
    if leg_vec.len_sq() < 0.02 {
        return None;
    }
    let leg_dir = leg_vec.normalize();
    let mut push = Vec3::ZERO;
    let mut max_pen = 0.0f32;
    for cap in capsules {
        if let Some((pen, dir, _)) = cap.segment_penetration(thg.lerp(clf, 0.22), clf) {
            push = push.add(dir.scale(pen));
            max_pen = max_pen.max(pen);
        }
        if foot.sub(clf).len_sq() > 0.02 {
            if let Some((pen, dir, _)) = cap.segment_penetration(clf, foot) {
                push = push.add(dir.scale(pen * 0.55));
                max_pen = max_pen.max(pen * 0.55);
            }
        }
    }
    let dq_thg = if max_pen >= 0.004 && push.len_sq() > 1e-6 {
        let out_dir = push.normalize();
        let perp = out_dir.sub(leg_dir.scale(out_dir.dot(leg_dir)));
        let plen = perp.len_sq().sqrt();
        if plen > 0.10 {
            let clf_target = clf.add(perp.scale((max_pen * 1.15) / (plen * plen.max(0.45))));
            quat_from_to_clamped(leg_dir, clf_target.sub(thg).normalize(), max_thg_deg.to_radians())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    let clf1 = thg.add(dq_thg.rotate_vec(leg_vec));
    let foot1 = thg.add(dq_thg.rotate_vec(foot.sub(thg)));
    let shin_vec1 = foot1.sub(clf1);
    let dq_clf = if shin_vec1.len_sq() > 0.02 {
        let shin_dir1 = shin_vec1.normalize();
        let mut cpush = Vec3::ZERO;
        let mut cmax = 0.0f32;
        for cap in capsules {
            if let Some((pen, dir, _)) = cap.segment_penetration(clf1, foot1) {
                cpush = cpush.add(dir.scale(pen));
                cmax = cmax.max(pen);
            }
        }
        if cmax >= 0.004 && cpush.len_sq() > 1e-6 {
            let out_dir = cpush.normalize();
            let perp = out_dir.sub(shin_dir1.scale(out_dir.dot(shin_dir1)));
            let plen = perp.len_sq().sqrt();
            if plen > 0.10 {
                let ft_target = foot1.add(perp.scale((cmax * 1.15) / (plen * plen.max(0.45))));
                quat_from_to_clamped(shin_dir1, ft_target.sub(clf1).normalize(), max_clf_deg.to_radians())
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };

    if dq_thg.w.abs() > 0.99999 && dq_clf.w.abs() > 0.99999 {
        None
    } else {
        Some((dq_thg, dq_clf))
    }
}

/// Publishes actor `idx`'s live world-space torso & full anatomical body capsule landmarks
/// (pelvis, spine3, neck0, head, L/R buttocks, thighs, calves, feet, upper arms, forearms)
/// for the partner's Round 2 elliptical multi-capsule clearance solver.
unsafe fn publish_actor_torso_capsule(skel: usize, idx: usize, st: &DriverState) {
    if idx >= 2 {
        return;
    }
    let Some(actor) = st.actors[idx].as_ref() else { return };
    if actor.skel != skel || actor.arm_rig.pelvis_idx < 0 || actor.arm_rig.spine3_idx < 0 {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let read_obj_pos = |bidx: i32| -> Option<Vec3> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s < 0 || (s as i32) >= active_slots {
            return None;
        }
        let t = unsafe { rd::<[f32; 3]>(obj_base + (s as usize) * 0x30 + 0x10) }?;
        let v = Vec3::new(t[0], t[1], t[2]);
        (v.x.is_finite() && v.y.is_finite() && v.z.is_finite()).then_some(v)
    };
    let (Some(pel_o), Some(s3_o)) = (
        read_obj_pos(actor.arm_rig.pelvis_idx),
        read_obj_pos(actor.arm_rig.spine3_idx),
    ) else {
        return;
    };
    let head_o = read_obj_pos(actor.arm_rig.head_idx).unwrap_or(s3_o);
    let neck0_o = read_obj_pos(actor.arm_rig.neck0_idx).unwrap_or(s3_o);
    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let morph_sep_w = actor_morph_offset_world(idx);
    let world_pos = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(morph_sep_w);
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;
    let to_w = |o: Vec3| -> Vec3 { world_pos.add(o.rotate_z(world_yaw)) };
    let opt_w = |bidx: i32| -> Option<Vec3> { read_obj_pos(bidx).map(to_w) };

    let a_w = to_w(pel_o);
    let b_w = to_w(s3_o);
    let h_w = to_w(head_o);
    let n0_w = to_w(neck0_o);
    ACTOR_TORSO_A_W[idx][0].store(a_w.x.to_bits(), Ordering::Relaxed);
    ACTOR_TORSO_A_W[idx][1].store(a_w.y.to_bits(), Ordering::Relaxed);
    ACTOR_TORSO_A_W[idx][2].store(a_w.z.to_bits(), Ordering::Relaxed);
    ACTOR_TORSO_B_W[idx][0].store(b_w.x.to_bits(), Ordering::Relaxed);
    ACTOR_TORSO_B_W[idx][1].store(b_w.y.to_bits(), Ordering::Relaxed);
    ACTOR_TORSO_B_W[idx][2].store(b_w.z.to_bits(), Ordering::Relaxed);
    ACTOR_HEAD_W[idx][0].store(h_w.x.to_bits(), Ordering::Relaxed);
    ACTOR_HEAD_W[idx][1].store(h_w.y.to_bits(), Ordering::Relaxed);
    ACTOR_HEAD_W[idx][2].store(h_w.z.to_bits(), Ordering::Relaxed);

    let rig = actor.arm_rig;
    let snap = PartnerBodySnapshot {
        pelvis: a_w,
        spine3: b_w,
        neck0: n0_w,
        head: h_w,
        butt: [opt_w(rig.butt[0]), opt_w(rig.butt[1])],
        hip_side: [opt_w(rig.hip_side[0]), opt_w(rig.hip_side[1])],
        breast_full: [opt_w(rig.breast_full[0]), opt_w(rig.breast_full[1])],
        breast_mid: [opt_w(rig.breast_mid[0]), opt_w(rig.breast_mid[1])],
        thigh: [opt_w(rig.legs[0][0]), opt_w(rig.legs[1][0])],
        calf: [opt_w(rig.legs[0][1]), opt_w(rig.legs[1][1])],
        foot: [opt_w(rig.feet[0][0]), opt_w(rig.feet[1][0])],
        upper_arm: [opt_w(rig.arms[0][0]), opt_w(rig.arms[1][0])],
        forearm: [opt_w(rig.arms[0][1]), opt_w(rig.arms[1][1])],
        hand: [opt_w(rig.arms[0][2]), opt_w(rig.arms[1][2])],
    };
    if let Ok(mut snaps) = PARTNER_BODY_SNAP.lock() {
        snaps[idx] = Some(snap);
    }
    ACTOR_TORSO_VALID[idx].store(true, Ordering::Release);
}

/// Prevents either actor's arms, hands/fingers, thighs, or calves from stabbing through the
/// partner's torso, hips, buttocks, thighs, calves, neck, clavicles, shoulders, or head.
/// Runs 4 smooth Gauss-Seidel passes over elliptical morph-scaled partner capsules, uses real
/// `SKEL_L/R_Finger20` fingertip direction, enforces anatomical elbow & knee hinge limits, and
/// re-syncs all corrective skinning helper bones whenever a limb adjusts.
unsafe fn apply_arm_torso_clearance(skel: usize, idx: usize, st: &DriverState, part0_split: i32) {
    if idx >= 2 {
        return;
    }
    let partner = 1 - idx;
    if !ACTOR_TORSO_VALID[partner].load(Ordering::Acquire) {
        return;
    }
    let snap_opt = PARTNER_BODY_SNAP.lock().ok().and_then(|g| g[partner]);
    let Some(snap) = snap_opt else { return };
    let Some(actor) = st.actors[idx].as_ref() else { return };
    if actor.skel != skel {
        return;
    }
    let (Some(pose_buf), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot_of = |bidx: i32| -> Option<usize> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let s = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }.unwrap_or(-1);
        if s >= 0 && (s as i32) < active_slots { Some(s as usize) } else { None }
    };
    let read_obj_pos = |slot: usize| -> Option<Vec3> {
        let t = unsafe { rd::<[f32; 3]>(obj_base + slot * 0x30 + 0x10) }?;
        Some(Vec3::new(t[0], t[1], t[2]))
    };
    let read_obj_quat = |slot: usize| -> Option<Quat> {
        let q = unsafe { rd::<[f32; 4]>(obj_base + slot * 0x30) }?;
        Some(Quat::new(q[0], q[1], q[2], q[3]).normalize())
    };

    let sblend = smoothstep(st.blend);
    let interp_off = actor.prev_root_offset.lerp(actor.clip.root_offset, sblend);
    let interp_yaw = actor.prev_root_yaw + (actor.clip.root_yaw - actor.prev_root_yaw) * sblend;
    let morph_sep_w = actor_morph_offset_world(idx);
    let world_pos = st
        .effective_anchor(sblend)
        .add(interp_off.add(actor.nudge_xyz).rotate_z(st.anchor_yaw))
        .add(morph_sep_w);
    let world_yaw = st.anchor_yaw + interp_yaw + actor.nudge_yaw;
    let to_obj = |w: Vec3| -> Vec3 { w.sub(world_pos).rotate_z(-world_yaw) };

    let torso_a = to_obj(snap.pelvis);
    let torso_b = to_obj(snap.spine3);
    let neck0_o = to_obj(snap.neck0);
    let head_o = to_obj(snap.head);
    let torso_axis = if torso_b.sub(torso_a).len_sq() > 0.01 {
        torso_b.sub(torso_a).normalize()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let torso_center = torso_a.lerp(torso_b, 0.5);

    let (_, _, butt_f, thigh_f, waist_f, breast_f) = live_external_scales();
    let (hip_f, m_chest, m_arm, m_waist, m_thigh) = live_extended_body_scales();
    let auto_sz = AUTO_SIZE_ALIGN_ENABLED.load(Ordering::Relaxed);
    let is_f = partner == 1;
    let (bs, hs, ts, ws, brs, arm_s) = if !auto_sz {
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    } else if is_f {
        (butt_f, hip_f, thigh_f, waist_f, breast_f, 1.0)
    } else {
        (1.0, 1.0, m_thigh, m_waist, m_chest, m_arm)
    };
    let self_arm_thick = if auto_sz && idx == 0 { m_arm.clamp(0.85, 1.60) } else { 1.0 };
    let self_thigh_thick = if !auto_sz {
        1.0
    } else if idx == 0 {
        m_thigh.clamp(0.85, 1.60)
    } else {
        thigh_f.clamp(0.85, 1.60)
    };
    let self_is_f = idx == 1;
    let (s_butt, s_hip, s_thigh, s_waist, s_breast_chest) = if !auto_sz {
        (1.0, 1.0, 1.0, 1.0, 1.0)
    } else if self_is_f {
        (butt_f, hip_f, thigh_f, waist_f, breast_f)
    } else {
        (1.0, 1.0, m_thigh, m_waist, m_chest)
    };

    // Round 4 skin-exact partner radii (true bone-center-to-outer-skin; acting limb flesh radius added in solver!).
    let pel_r = if is_f {
        (0.128 + (ws - 1.0).max(0.0) * 0.022 + (bs - 1.0).max(0.0) * 0.020).clamp(0.120, 0.178)
    } else {
        (0.135 + (ws - 1.0).max(0.0) * 0.024).clamp(0.126, 0.182)
    };
    let chest_r = if is_f {
        (0.124 + (ws - 1.0).max(0.0) * 0.020 + (brs - 1.0).max(0.0) * 0.018).clamp(0.116, 0.168)
    } else {
        (0.148 + (brs - 1.0).max(0.0) * 0.028 + (ws - 1.0).max(0.0) * 0.020).clamp(0.140, 0.206)
    };
    let butt_r = if is_f {
        (0.098 + (bs - 1.0).max(0.0) * 0.038).clamp(0.090, 0.158)
    } else {
        (0.092 + (bs - 1.0).max(0.0) * 0.022).clamp(0.086, 0.132)
    };
    let hip_crest_r = if is_f {
        (0.084 + (hs - 1.0).max(0.0) * 0.024 + (ts - 1.0).max(0.0) * 0.018).clamp(0.078, 0.136)
    } else {
        (0.086 + (ws - 1.0).max(0.0) * 0.016).clamp(0.080, 0.124)
    };
    let flank_r = if is_f {
        (0.082 + (ws - 1.0).max(0.0) * 0.020).clamp(0.074, 0.122)
    } else {
        (0.100 + (brs - 1.0).max(0.0) * 0.020 + (ws - 1.0).max(0.0) * 0.018).clamp(0.092, 0.144)
    };
    let breast_base_r = if is_f {
        (0.070 + (brs - 1.0).max(0.0) * 0.030).clamp(0.060, 0.114)
    } else {
        (0.068 + (brs - 1.0).max(0.0) * 0.024).clamp(0.062, 0.104)
    };
    let breast_mid_r = if is_f {
        (0.058 + (brs - 1.0).max(0.0) * 0.032).clamp(0.048, 0.108)
    } else {
        breast_base_r * 0.85
    };
    let thigh_r = if is_f {
        (0.092 + (ts - 1.0).max(0.0) * 0.036).clamp(0.082, 0.150)
    } else {
        (0.098 + (ts - 1.0).max(0.0) * 0.030).clamp(0.088, 0.148)
    };
    let calf_r = 0.056;
    let neck_r = if is_f { 0.063 } else { 0.075 };
    let sh_r = if is_f {
        0.072
    } else {
        (0.088 + (arm_s - 1.0).max(0.0) * 0.022).clamp(0.082, 0.122)
    };
    let ua_r = if is_f { 0.050 } else { (0.058 * arm_s).clamp(0.052, 0.084) };
    let fa_r = if is_f { 0.038 } else { (0.044 * arm_s).clamp(0.038, 0.066) };

    // Build full stack-allocated unified Partner + Self capsule list (zero heap allocations on hot worker!).
    let mut arm_caps = [CapsuleCol::sphere(Vec3::ZERO, 0.0); 56];
    let mut n_arm_caps = 0usize;
    let mut push_arm = |c: CapsuleCol| {
        if n_arm_caps < arm_caps.len() {
            arm_caps[n_arm_caps] = c;
            n_arm_caps += 1;
        }
    };
    let mut leg_caps = [CapsuleCol::sphere(Vec3::ZERO, 0.0); 18];
    let mut n_leg_caps = 0usize;
    let mut push_leg = |c: CapsuleCol| {
        if n_leg_caps < leg_caps.len() {
            leg_caps[n_leg_caps] = c;
            n_leg_caps += 1;
        }
    };

    push_arm(CapsuleCol::tapered(torso_a, torso_b, pel_r, chest_r, -0.04, 1.04));
    push_leg(CapsuleCol::tapered(torso_a, torso_b, pel_r * 0.92, chest_r * 0.92, 0.05, 1.04));
    push_arm(CapsuleCol::sphere(head_o, 0.120));
    push_arm(CapsuleCol::tapered(torso_b, head_o, neck_r, neck_r * 0.90, 0.0, 1.0));
    for bw_opt in snap.butt {
        if let Some(bw) = bw_opt {
            let bo = to_obj(bw);
            push_arm(CapsuleCol::sphere(bo, butt_r));
            push_leg(CapsuleCol::sphere(bo, butt_r * 0.92));
        }
    }
    for side in 0..2 {
        match (snap.breast_full[side].map(to_obj), snap.breast_mid[side].map(to_obj)) {
            (Some(a), Some(b)) => push_arm(CapsuleCol::tapered(a, b, breast_base_r, breast_mid_r, 0.0, 1.0)),
            (Some(a), None) => push_arm(CapsuleCol::sphere(a, breast_base_r)),
            (None, Some(b)) => push_arm(CapsuleCol::sphere(b, breast_mid_r)),
            (None, None) => {}
        }
    }
    for side in 0..2 {
        let thg = snap.thigh[side].map(to_obj);
        let clf = snap.calf[side].map(to_obj);
        let ft = snap.foot[side].map(to_obj);
        let uap = snap.upper_arm[side].map(to_obj);
        let fap = snap.forearm[side].map(to_obj);
        let hdp = snap.hand[side].map(to_obj);
        let hip_s = snap.hip_side[side].map(to_obj);
        if let Some(a) = thg {
            let hip_crest = hip_s
                .map(|hs_p| hs_p.lerp(torso_a, 0.32))
                .unwrap_or_else(|| a.add(torso_axis.scale(0.040)));
            push_arm(CapsuleCol::sphere(hip_crest, hip_crest_r));
            push_leg(CapsuleCol::sphere(hip_crest, hip_crest_r * 0.88));
            if let Some(u) = uap {
                let rib_top = torso_b.lerp(u, 0.58);
                push_arm(CapsuleCol::tapered(hip_crest, rib_top, hip_crest_r * 0.86, flank_r, 0.0, 1.0));
            }
            if let Some(b) = clf {
                push_arm(CapsuleCol::tapered(a, b, thigh_r, thigh_r * 0.72, 0.0, 0.95));
                push_leg(CapsuleCol::tapered(a, b, thigh_r * 0.90, thigh_r * 0.66, 0.08, 0.95));
            }
        }
        if let (Some(b), Some(c)) = (clf, ft) {
            push_arm(CapsuleCol::tapered(b, c, calf_r, calf_r * 0.75, 0.0, 0.90));
            push_leg(CapsuleCol::tapered(b, c, calf_r * 0.90, calf_r * 0.70, 0.0, 0.90));
        }
        if let Some(u) = uap {
            push_arm(CapsuleCol::tapered(neck0_o, u, sh_r, sh_r * 0.95, 0.0, 1.0));
            push_arm(CapsuleCol::tapered(torso_b, u, sh_r * 0.95, sh_r * 0.90, 0.0, 1.0));
            if let Some(f) = fap {
                push_arm(CapsuleCol::tapered(u, f, ua_r, ua_r * 0.85, 0.0, 0.95));
                push_leg(CapsuleCol::tapered(u, f, ua_r, ua_r * 0.85, 0.0, 0.95));
                if let Some(h) = hdp {
                    push_arm(CapsuleCol::tapered(f, h, fa_r, fa_r * 0.82, 0.0, 0.95));
                    push_leg(CapsuleCol::tapered(f, h, fa_r, fa_r * 0.82, 0.0, 0.95));
                }
            }
        }
    }

    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) { unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0) } else { 0 };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);

    let read_local_q = |slot: usize| -> Option<Quat> {
        let q = unsafe { rd::<[f32; 4]>(pose_buf + slot * 0x30) }?;
        Some(Quat::new(q[0], q[1], q[2], q[3]).normalize())
    };

    let apply_bone_obj_delta = |bone_idx: i32,
                                dq_obj: Quat,
                                elbow_q_def: Option<Quat>,
                                cum_cap: Option<(Quat, f32)>| {
        let Some(bslot) = slot_of(bone_idx) else { return };
        let parent_idx = unsafe { get_bone_parent(bone_idx, part0_count, part0_parents, extra_parents) };
        let Some(pslot) = slot_of(parent_idx) else { return };
        let pp = obj_base + pslot * 0x30;
        let pq_r = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let pq = Quat::new(pq_r[0], pq_r[1], pq_r[2], pq_r[3]).normalize();
        let loc_ptr = pose_buf + bslot * 0x30;
        let lq_r = unsafe { rd::<[f32; 4]>(loc_ptr) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let lq_old = Quat::new(lq_r[0], lq_r[1], lq_r[2], lq_r[3]).normalize();
        let dq_parent = pq.conj().mul(dq_obj).mul(pq).normalize();
        let mut lq_new = dq_parent.mul(lq_old).normalize();
        if let Some((q_orig, max_rad)) = cum_cap {
            let dq_cum = q_orig.conj().mul(lq_new).normalize();
            lq_new = q_orig.mul(clamp_quat_angle(dq_cum, max_rad)).normalize();
        }
        if let Some(q_def) = elbow_q_def {
            let (clamped, _, _) = clamp_elbow_hinge_local(q_def, lq_new);
            lq_new = clamped;
        }
        let oq_new = pq.mul(lq_new).normalize();
        let bp = obj_base + bslot * 0x30;
        unsafe {
            std::ptr::write_unaligned(loc_ptr as *mut [f32; 4], [lq_new.x, lq_new.y, lq_new.z, lq_new.w]);
            std::ptr::write_unaligned(bp as *mut [f32; 4], [oq_new.x, oq_new.y, oq_new.z, oq_new.w]);
            if bone_idx + 1 < part0_split {
                let _ = rebuild_object_matrices_range(skel, bone_idx + 1, part0_split);
            }
        }
    };

    let mut any_limb_adjusted = false;

    // 1) Round 4: Solve BOTH legs FIRST (4 damped passes, max 22 deg hip cap) so self-thigh &
    //    self-calf capsules built right below reflect the FINAL cleared leg pose!
    for side in 0..2 {
        let [thg_idx, clf_idx] = actor.arm_rig.legs[side];
        let [ft_idx, toe_idx] = actor.arm_rig.feet[side];
        if let (Some(thg_s), Some(clf_s)) = (slot_of(thg_idx), slot_of(clf_idx)) {
            let ft_s = slot_of(ft_idx);
            let toe_s = slot_of(toe_idx);
            let t_q_orig = read_local_q(thg_s);
            let mut total_leg_deg = 0.0f32;
            for _iter in 0..4 {
                let (Some(thg_p), Some(clf_p)) = (read_obj_pos(thg_s), read_obj_pos(clf_s)) else {
                    break;
                };
                let ft_p = ft_s.and_then(read_obj_pos).unwrap_or(clf_p);
                let toe_p = toe_s.and_then(read_obj_pos);
                let knee_z_obj = read_obj_quat(clf_s)
                    .map(|q| q.rotate_vec(Vec3::new(0.0, 0.0, 1.0)).normalize())
                    .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                let Some((dq_thg, dq_clf)) = solve_leg_multi_capsule_r4(
                    thg_p,
                    clf_p,
                    ft_p,
                    toe_p,
                    knee_z_obj,
                    self_thigh_thick,
                    &leg_caps[..n_leg_caps],
                    10.0,
                    14.0,
                ) else {
                    break;
                };
                let t_deg = 2.0 * dq_thg.w.abs().min(1.0).acos().to_degrees();
                let c_deg = 2.0 * dq_clf.w.abs().min(1.0).acos().to_degrees();
                let mut iter_moved = false;
                if t_deg > 0.25 {
                    apply_bone_obj_delta(thg_idx, dq_thg, None, t_q_orig.map(|q| (q, 22.0f32.to_radians())));
                    total_leg_deg += t_deg;
                    any_limb_adjusted = true;
                    iter_moved = true;
                }
                if c_deg > 0.25 {
                    apply_bone_obj_delta(clf_idx, dq_clf, None, None);
                    total_leg_deg += c_deg;
                    any_limb_adjusted = true;
                    iter_moved = true;
                }
                if !iter_moved {
                    break;
                }
            }
            if total_leg_deg > 2.5
                && LEG_CLEARANCE_LOG_BUDGET
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_sub(1))
                    .is_ok()
            {
                tracing::info!(
                    "intimacy[leg_clear] actor{idx} {} leg cleared partner capsules (r4, deg={total_leg_deg:.1})",
                    if side == 0 { "L" } else { "R" }
                );
            }
        }
    }

    // 2) Round 4: Append actor `idx`'s OWN non-adjacent body capsules in object space so clearing
    //    partner capsules NEVER drives hands/forearms into own thighs, calves, buttocks, hips, breasts, or torso!
    let read_self_bone = |bidx: i32| -> Option<Vec3> { slot_of(bidx).and_then(read_obj_pos) };
    let self_thigh_r = if self_is_f {
        (0.092 + (s_thigh - 1.0).max(0.0) * 0.036).clamp(0.082, 0.148)
    } else {
        (0.096 + (s_thigh - 1.0).max(0.0) * 0.028).clamp(0.088, 0.145)
    };
    let self_calf_r = 0.056f32;
    let self_butt_r = if self_is_f {
        (0.094 + (s_butt - 1.0).max(0.0) * 0.036).clamp(0.086, 0.150)
    } else {
        (0.088 + (s_butt - 1.0).max(0.0) * 0.020).clamp(0.082, 0.124)
    };
    let self_hip_r = if self_is_f {
        (0.080 + (s_hip - 1.0).max(0.0) * 0.022 + (s_thigh - 1.0).max(0.0) * 0.016).clamp(0.074, 0.128)
    } else {
        0.082
    };
    let self_pel = read_self_bone(actor.arm_rig.pelvis_idx);
    let self_s3 = read_self_bone(actor.arm_rig.spine3_idx).or_else(|| read_self_bone(actor.arm_rig.spine2_idx));
    if let (Some(pa), Some(pb)) = (self_pel, self_s3) {
        let pr = if self_is_f {
            (0.114 + (s_waist - 1.0).max(0.0) * 0.020).clamp(0.106, 0.158)
        } else {
            (0.122 + (s_waist - 1.0).max(0.0) * 0.022).clamp(0.114, 0.165)
        };
        let cr = if self_is_f {
            (0.110 + (s_waist - 1.0).max(0.0) * 0.016 + (s_breast_chest - 1.0).max(0.0) * 0.012).clamp(0.102, 0.154)
        } else {
            (0.136 + (s_breast_chest - 1.0).max(0.0) * 0.024).clamp(0.128, 0.188)
        };
        push_arm(CapsuleCol::self_tapered(pa, pb, pr, cr, 0.0, 0.95, false));
    }
    if let Some(ho) = read_self_bone(actor.arm_rig.head_idx) {
        push_arm(CapsuleCol::self_sphere(ho, 0.102, false));
    }
    for side in 0..2 {
        if let Some(bo) = read_self_bone(actor.arm_rig.butt[side]) {
            push_arm(CapsuleCol::self_sphere(bo, self_butt_r, true));
        }
        if self_is_f {
            let br_a = (0.060 + (s_breast_chest - 1.0).max(0.0) * 0.026).clamp(0.052, 0.100);
            let br_b = (0.050 + (s_breast_chest - 1.0).max(0.0) * 0.028).clamp(0.042, 0.096);
            match (
                read_self_bone(actor.arm_rig.breast_full[side]),
                read_self_bone(actor.arm_rig.breast_mid[side]),
            ) {
                (Some(a), Some(b)) => push_arm(CapsuleCol::self_tapered(a, b, br_a, br_b, 0.0, 1.0, false)),
                (Some(a), None) => push_arm(CapsuleCol::self_sphere(a, br_a, false)),
                (None, Some(b)) => push_arm(CapsuleCol::self_sphere(b, br_b, false)),
                (None, None) => {}
            }
        }
        if let (Some(hs_p), Some(pa)) = (read_self_bone(actor.arm_rig.hip_side[side]), self_pel) {
            push_arm(CapsuleCol::self_sphere(hs_p.lerp(pa, 0.32), self_hip_r, false));
        }
        let thg = read_self_bone(actor.arm_rig.legs[side][0]);
        let clf = read_self_bone(actor.arm_rig.legs[side][1]);
        let ft = read_self_bone(actor.arm_rig.feet[side][0]);
        if let (Some(a), Some(b)) = (thg, clf) {
            push_arm(CapsuleCol::self_tapered(a, b, self_thigh_r, self_thigh_r * 0.72, 0.06, 0.96, true));
        }
        if let (Some(b), Some(c)) = (clf, ft) {
            push_arm(CapsuleCol::self_tapered(b, c, self_calf_r, self_calf_r * 0.75, 0.0, 0.90, true));
        }
    }

    // 3) Round 4: Solve BOTH arms against unified Partner + Self capsules (6 smooth damped micro-passes,
    //    elbow-hinge-first, capped at 44 deg cumulative shoulder deviation).
    for side in 0..2 {
        let [ua_idx, fa_idx, hd_idx] = actor.arm_rig.arms[side];
        let f20_slot = slot_of(actor.arm_rig.finger20[side]);
        let f02_slot = slot_of(actor.arm_rig.finger02[side]);
        if let (Some(ua_s), Some(fa_s), Some(hd_s)) = (slot_of(ua_idx), slot_of(fa_idx), slot_of(hd_idx)) {
            let ua_q_orig = read_local_q(ua_s);
            let mut total_ua_deg = 0.0f32;
            let mut total_fa_deg = 0.0f32;
            for _iter in 0..6 {
                let (Some(ua_p), Some(fa_p), Some(hd_p)) = (read_obj_pos(ua_s), read_obj_pos(fa_s), read_obj_pos(hd_s)) else {
                    break;
                };
                let hand_dir = f20_slot
                    .and_then(read_obj_pos)
                    .map(|fp| fp.sub(hd_p))
                    .filter(|v| v.len_sq() > 0.0004)
                    .map(|v| v.normalize())
                    .unwrap_or_else(|| hd_p.sub(fa_p).normalize());
                let hand_tip = hd_p.add(hand_dir.scale(0.120));
                let thumb_tip = f02_slot.and_then(read_obj_pos).map(|tp| {
                    let td = tp.sub(hd_p);
                    if td.len_sq() > 0.0004 {
                        tp.add(td.normalize().scale(0.022))
                    } else {
                        tp
                    }
                });
                let elbow_z_obj = read_obj_quat(fa_s)
                    .map(|q| q.rotate_vec(Vec3::new(0.0, 0.0, 1.0)).normalize())
                    .unwrap_or(Vec3::new(0.0, 0.0, 1.0));

                let Some((dq_ua, dq_fa)) = solve_arm_multi_capsule_r4(
                    ua_p,
                    fa_p,
                    hd_p,
                    hand_tip,
                    thumb_tip,
                    elbow_z_obj,
                    self_arm_thick,
                    &arm_caps[..n_arm_caps],
                    torso_axis,
                    torso_center,
                    13.0,
                    13.0,
                ) else {
                    break;
                };
                let ua_deg = 2.0 * dq_ua.w.abs().min(1.0).acos().to_degrees();
                let fa_deg = 2.0 * dq_fa.w.abs().min(1.0).acos().to_degrees();
                let mut iter_moved = false;
                if ua_deg > 0.25 {
                    apply_bone_obj_delta(ua_idx, dq_ua, None, ua_q_orig.map(|q| (q, 44.0f32.to_radians())));
                    total_ua_deg += ua_deg;
                    any_limb_adjusted = true;
                    iter_moved = true;
                }
                if fa_deg > 0.25 {
                    let el_def = actor.limb_helpers.elbows[side].map(|e| e.forearm_q_def);
                    apply_bone_obj_delta(fa_idx, dq_fa, el_def, None);
                    total_fa_deg += fa_deg;
                    any_limb_adjusted = true;
                    iter_moved = true;
                }
                if !iter_moved {
                    break;
                }
            }
            if (total_ua_deg > 2.5 || total_fa_deg > 2.5)
                && ARM_CLEARANCE_LOG_BUDGET
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_sub(1))
                    .is_ok()
            {
                tracing::info!(
                    "intimacy[arm_clear] actor{idx} {} arm cleared {n_arm_caps} partner+self capsules (r4, ua={total_ua_deg:.1}deg, fa={total_fa_deg:.1}deg, f_rig=[b={butt_f:.2},h={hip_f:.2},t={thigh_f:.2},br={breast_f:.2}], m_rig=[c={m_chest:.2},a={m_arm:.2}])",
                    if side == 0 { "L" } else { "R" },
                );
            }
        }
    }

    if any_limb_adjusted {
        let preserve_morphs = PRESERVE_BODY_MORPHS.load(Ordering::Relaxed) && idx < 2;
        let mut live_guard = if preserve_morphs { LIVE_BASE.lock().ok() } else { None };
        let mut live_map = live_guard
            .as_mut()
            .and_then(|g| g[idx].as_mut().filter(|a| a.skel == skel))
            .map(|a| &mut a.bones);
        unsafe {
            apply_limb_helpers(
                actor,
                pose_buf,
                remap_base,
                total_bones,
                active_slots,
                live_map.as_deref_mut(),
            );
        }
        drop(live_guard);
        let _ = unsafe { rebuild_object_matrices_range(skel, 0, part0_split) };
    }
}

/// Detour of `crSkeleton::PoseAndUpdateFused(crSkeleton*, crFrameData*, u16*)` (`0x144DA5740`).
/// This is the actual per-frame ped animation worker path (`0x142BB4390` & `0x1448AB3F0`).
/// Lets RAGE populate all 560/596+ bones (preserving facial `FB_*`, hair, and `bodygenitalsgen_mr1`
/// bind poses), overrides our 60 body tracks + 6 penis bones in local space, runs our exact
/// `0x144DA5740`-matching object-matrix rebuild pass, and applies real-time spring-damper breast physics.
pub extern "system" fn hook_pose_update(skel: usize, frame_data: usize, map: usize) {
    if ACTIVE.load(Ordering::Acquire) {
        let a0 = ACTOR_SKEL[0].load(Ordering::Relaxed);
        let a1 = ACTOR_SKEL[1].load(Ordering::Relaxed);
        if skel == a0 || skel == a1 {
            unsafe { capture_external_body_scales(skel, usize::from(skel == a1)) };
        }
    }

    let orig_pose = ORIG_POSE_UPDATE.load(Ordering::Acquire);
    if orig_pose != 0 {
        let f: extern "system" fn(usize, usize, usize) = unsafe { std::mem::transmute(orig_pose) };
        f(skel, frame_data, map);
    }

    if ACTIVE.load(Ordering::Acquire) {
        let a0 = ACTOR_SKEL[0].load(Ordering::Relaxed);
        let a1 = ACTOR_SKEL[1].load(Ordering::Relaxed);
        if skel == a0 || skel == a1 {
            let idx = usize::from(skel == a1);
            POSE_HITS[idx].fetch_add(1, Ordering::Relaxed);
            if let Ok(st) = DRIVER.lock() {
                if let Some(actor) = st.actors[idx].as_ref().filter(|a| a.skel == skel) {
                    unsafe { capture_live_base_for_actor(skel, idx, actor) };
                }
                unsafe { apply_pose_to_skeleton(skel, &st, idx, true) };
            }
            unsafe { rebuild_skeleton_with_physics(skel, idx) };
        }
    }
}

/// Detour of `crSkeleton::Update(crSkeleton*)` (`0x144DA4DB0`).
pub extern "C" fn hook_skel_update(skel: usize) {
    if ACTIVE.load(Ordering::Acquire) {
        let a0 = ACTOR_SKEL[0].load(Ordering::Relaxed);
        let a1 = ACTOR_SKEL[1].load(Ordering::Relaxed);
        if skel == a0 || skel == a1 {
            let idx = usize::from(skel == a1);
            UPDATE_HITS[idx].fetch_add(1, Ordering::Relaxed);
            if let Ok(st) = DRIVER.lock() {
                unsafe { apply_pose_to_skeleton(skel, &st, idx, false) };
            }
            unsafe { rebuild_skeleton_with_physics(skel, idx) };
            return;
        }
    }

    let orig_addr = ORIG_SKEL_UPDATE.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "C" fn(usize) = unsafe { std::mem::transmute(orig_addr) };
        orig(skel);
    }
}

/// Reads the live object-space translation `obj[slot].t` for `bone_idx` from `skel`.
unsafe fn read_bone_obj_translation(skel: usize, bone_idx: i32) -> Option<Vec3> {
    if bone_idx < 0 || !is_valid_ptr(skel) {
        return None;
    }
    let pose_buf = unsafe { rd::<usize>(skel)? };
    let total_bones = unsafe { rd::<i32>(skel + 0x1D4)? };
    let active_slots = unsafe { rd::<i32>(skel + 0x1D8)? };
    if !is_valid_ptr(pose_buf) || bone_idx >= total_bones || active_slots <= 0 {
        return None;
    }
    let n = active_slots as usize;
    let remap_base = pose_buf + n * 0x60 + 0x30;
    let slot = unsafe { rd::<i16>(remap_base + (bone_idx as usize) * 2)? };
    if slot < 0 || (slot as i32) >= active_slots {
        return None;
    }
    let obj_t = pose_buf + n * 0x30 + 0x30 + (slot as usize) * 0x30 + 0x10;
    let t = unsafe { rd::<[f32; 3]>(obj_t)? };
    Some(Vec3::new(t[0], t[1], t[2]))
}

/// Computes object-space `[min, max]` across all active core bones (`0..part0_count`) of `skel`.
unsafe fn read_skeleton_core_bounds(skel: usize) -> Option<([f32; 3], [f32; 3])> {
    if !is_valid_ptr(skel) {
        return None;
    }
    let pose_buf = unsafe { rd::<usize>(skel)? };
    let part0 = unsafe { rd::<i32>(skel + 0x1D0)? };
    let total = unsafe { rd::<i32>(skel + 0x1D4)? };
    let active_slots = unsafe { rd::<i32>(skel + 0x1D8)? };
    if !is_valid_ptr(pose_buf) || part0 <= 0 || active_slots <= 0 {
        return None;
    }
    let count = part0.min(total).min(640) as usize;
    let n = active_slots as usize;
    let obj_base = pose_buf + n * 0x30 + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;

    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for bone_idx in 1..count {
        let Some(slot) = (unsafe { rd::<i16>(remap_base + bone_idx * 2) }) else { continue };
        if slot < 0 || (slot as i32) >= active_slots {
            continue;
        }
        let Some(t) = (unsafe { rd::<[f32; 3]>(obj_base + (slot as usize) * 0x30 + 0x10) }) else {
            continue;
        };
        if t.iter().all(|v| v.is_finite() && v.abs() < 10.0) {
            for k in 0..3 {
                mn[k] = mn[k].min(t[k]);
                mx[k] = mx[k].max(t[k]);
            }
            any = true;
        }
    }
    if any { Some((mn, mx)) } else { None }
}

/// Detour of `smhGroomInstance::UpdateBBox(groom, out_bbox, skel, lod, expand)` (`0x144EDDD90`).
/// Ensures strand-hair quantization AABB (`groom[+0x60..+0x6B]` + `*out_bbox`) tracks the active
/// posed `SKEL_Head` / body skeleton in entity object space during kneeling and lying scenes so
/// `smh_pose_0CS_UpdatePosePosition` never clamps hair vertices flat onto a stale standing box.
pub extern "system" fn hook_update_groom_bbox(
    groom: usize,
    out_bbox: *mut [f32; 8],
    skel: usize,
    lod: u32,
    expand: u8,
) {
    let orig_addr = ORIG_SMH_UPDATE_BBOX.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "system" fn(usize, *mut [f32; 8], usize, u32, u8) = unsafe { std::mem::transmute(orig_addr) };
        orig(groom, out_bbox, skel, lod, expand);
    }

    if !ACTIVE.load(Ordering::Acquire)
        || !is_valid_ptr(groom)
        || !is_valid_ptr(out_bbox as usize)
        || !is_valid_ptr(skel)
    {
        return;
    }

    let a0 = ACTOR_SKEL[0].load(Ordering::Relaxed);
    let a1 = ACTOR_SKEL[1].load(Ordering::Relaxed);
    let mut actor_idx: Option<usize> = if skel == a0 && a0 != 0 {
        Some(0)
    } else if skel == a1 && a1 != 0 {
        Some(1)
    } else {
        None
    };

    let mut skel_mismatch = false;
    if actor_idx.is_none() {
        let skel_parent = unsafe { rd::<usize>(skel + 0x08) }.unwrap_or(0);
        let skel_pos = if is_valid_ptr(skel_parent) {
            unsafe { rd::<[u32; 4]>(skel_parent + 0x30) }.map(crate::math::unpack_world_pos)
        } else {
            None
        };
        for i in 0..2 {
            let ped = ACTOR_PED[i].load(Ordering::Relaxed);
            let askel = ACTOR_SKEL[i].load(Ordering::Relaxed);
            let askel_parent = if is_valid_ptr(askel) { unsafe { rd::<usize>(askel + 0x08) }.unwrap_or(0) } else { 0 };
            let ptr_match = (ped != 0 && skel_parent == ped + ENT_RIGHT_OFF)
                || (askel_parent != 0 && skel_parent == askel_parent);
            let pos_match = match (skel_pos, if ped != 0 { unsafe { rd::<[u32; 4]>(ped + ENT_POS_OFF) }.map(crate::math::unpack_world_pos) } else { None }) {
                (Some(a), Some(b)) => a.sub(b).len_sq() < 0.0625,
                _ => false,
            };
            if ptr_match || pos_match {
                actor_idx = Some(i);
                skel_mismatch = true;
                break;
            }
        }
    }
    let Some(idx) = actor_idx else { return };
    let actor_skel = ACTOR_SKEL[idx].load(Ordering::Relaxed);
    if !is_valid_ptr(actor_skel) {
        return;
    }
    track_active_groom(idx, groom);

    let hit_n = SMH_HITS[idx].fetch_add(1, Ordering::Relaxed);
    if skel_mismatch {
        SMH_MISMATCHES[idx].fetch_add(1, Ordering::Relaxed);
    }

    let orig_box = unsafe { out_bbox.read_unaligned() };
    let head_idx = ACTOR_HEAD_IDX[idx].load(Ordering::Relaxed);
    let head_t = unsafe { read_bone_obj_translation(actor_skel, head_idx) };

    // Resolve groom LOD asset pointer (same as 0x144EDDE11 / 0x145423820).
    let r14 = unsafe { rd::<usize>(groom + 0x158) }.unwrap_or(0);
    let asset = if is_valid_ptr(r14) {
        unsafe { rd::<usize>(r14) }.unwrap_or(0)
    } else {
        let lod_sel = (unsafe { rd::<u8>(groom + 0x213) }.unwrap_or(0) & 3) as usize;
        unsafe { rd::<usize>(groom + 0x168 + lod_sel * 8) }.unwrap_or(0)
    };
    let part_class = if is_valid_ptr(asset) { unsafe { rd::<u32>(asset + 0xCC) }.unwrap_or(0) } else { 0 };
    let tags = if is_valid_ptr(asset) { unsafe { rd::<[u32; 4]>(asset + 0xB8) }.unwrap_or([0; 4]) } else { [0; 4] };
    let weights = if is_valid_ptr(asset) { unsafe { rd::<[u8; 4]>(asset + 0x120) }.unwrap_or([0; 4]) } else { [0; 4] };

    #[repr(C, align(16))]
    struct Aligned8([f32; 8]);
    #[repr(C, align(16))]
    struct Aligned4([f32; 4]);

    let b = base();
    let mut recomp = Aligned8(orig_box);
    let mut have_recomp = false;
    if b != 0 && is_valid_ptr(asset) {
        let flags24 = unsafe { rd::<u32>(asset + 0x24) }.unwrap_or(0);
        let has_extra = u8::from((flags24 & (1 << 10)) != 0);
        let compute_fn: unsafe extern "system" fn(*mut [f32; 8], usize, usize, usize, *mut f32, u8) =
            unsafe { std::mem::transmute(b + RVA_SMH_COMPUTE_BBOX) };
        unsafe { compute_fn(&mut recomp.0, asset, actor_skel, 0, std::ptr::null_mut(), has_extra) };
        if recomp.0[0..3].iter().all(|v| v.is_finite()) && recomp.0[4..7].iter().all(|v| v.is_finite()) {
            have_recomp = true;
        }
    }

    let is_body_hair = part_class == PART_CLASS_BODY_HAIR && !tags.contains(&SKEL_HEAD_TAG);
    let mut final_min = if have_recomp {
        [recomp.0[0], recomp.0[1], recomp.0[2]]
    } else {
        [orig_box[0], orig_box[1], orig_box[2]]
    };
    let mut final_max = if have_recomp {
        [recomp.0[4], recomp.0[5], recomp.0[6]]
    } else {
        [orig_box[4], orig_box[5], orig_box[6]]
    };

    if !is_body_hair {
        if let Some(ht) = head_t {
            if ht.x.is_finite()
                && ht.y.is_finite()
                && ht.z.is_finite()
                && ht.x.abs() < 10.0
                && ht.y.abs() < 10.0
                && ht.z.abs() < 10.0
            {
                let pad = if BLEND_ACTIVE.load(Ordering::Relaxed) { 0.72f32 } else { 0.55f32 };
                let hmin = [ht.x - pad, ht.y - pad, ht.z - pad];
                let hmax = [ht.x + pad, ht.y + pad, ht.z + pad];
                let rc_cx = 0.5 * (final_min[0] + final_max[0]);
                let rc_cy = 0.5 * (final_min[1] + final_max[1]);
                let rc_cz = 0.5 * (final_min[2] + final_max[2]);
                let dist_sq = (rc_cx - ht.x).powi(2) + (rc_cy - ht.y).powi(2) + (rc_cz - ht.z).powi(2);
                if dist_sq > 0.36 {
                    final_min = hmin;
                    final_max = hmax;
                } else {
                    for k in 0..3 {
                        final_min[k] = final_min[k].min(hmin[k]);
                        final_max[k] = final_max[k].max(hmax[k]);
                    }
                }
            }
        }
    } else if let Some((bmin, bmax)) = unsafe { read_skeleton_core_bounds(actor_skel) } {
        for k in 0..3 {
            final_min[k] = final_min[k].min(bmin[k] - 0.20);
            final_max[k] = final_max[k].max(bmax[k] + 0.20);
        }
    }

    if b != 0
        && final_min.iter().all(|v| v.is_finite())
        && final_max.iter().all(|v| v.is_finite())
        && (0..3).all(|k| final_max[k] > final_min[k] + 0.01)
    {
        let pack_fn: unsafe extern "system" fn(usize, *const [f32; 4], *const [f32; 4]) =
            unsafe { std::mem::transmute(b + RVA_SMH_PACK_BBOX) };
        let mn = Aligned4([final_min[0], final_min[1], final_min[2], 0.0]);
        let mx = Aligned4([final_max[0], final_max[1], final_max[2], 0.0]);
        unsafe {
            pack_fn(groom, &mn.0, &mx.0);
            out_bbox.write_unaligned([
                final_min[0],
                final_min[1],
                final_min[2],
                0.0,
                final_max[0],
                final_max[1],
                final_max[2],
                0.0,
            ]);
        }
    }

    let should_log = SMH_LOG_BUDGET[idx]
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
        .is_ok();
    if should_log {
        let ht = head_t.unwrap_or(Vec3::ZERO);
        tracing::info!(
            "intimacy[smh] actor{idx} hit={hit_n} groom={groom:#x} skel={skel:#x} mismatch={skel_mismatch} lod={lod} exp={expand} r14={r14:#x} class={part_class:#x} tags=[{:#x},{:#x}] w=[{},{}] head=({:.2},{:.2},{:.2}) orig=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2}) recomp=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2}) final=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})",
            tags[0],
            tags[1],
            weights[0],
            weights[1],
            ht.x,
            ht.y,
            ht.z,
            orig_box[0],
            orig_box[1],
            orig_box[2],
            orig_box[4],
            orig_box[5],
            orig_box[6],
            recomp.0[0],
            recomp.0[1],
            recomp.0[2],
            recomp.0[4],
            recomp.0[5],
            recomp.0[6],
            final_min[0],
            final_min[1],
            final_min[2],
            final_max[0],
            final_max[1],
            final_max[2],
        );
    }
}

/// Detour of `smhGroomInstance::BuildSimDispatch(groom, out_dispatch)` (`0x1451FC540`).
/// While a paired intimacy scene is active, clears `[out_dispatch + 0xE8] & 0x02` (routes the
/// active actors' strand hair natively through Rockstar's `smh_pose` skinned path instead of
/// `smh_sim` colliding against stale standing capsules) and clears `[out_dispatch + 0xEA] & 0x40`
/// (resets sim state). On the first frame after scene exit, performs a one-shot reset of `0xEA`
/// bit `6` while leaving `0xE8` bit `1` untouched so full `smh_sim` resumes cleanly from standing.
pub extern "system" fn hook_smh_build_sim_dispatch(groom: usize, out_dispatch: *mut u8) {
    let orig_addr = ORIG_SMH_BUILD_SIM_DISPATCH.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "system" fn(usize, *mut u8) = unsafe { std::mem::transmute(orig_addr) };
        orig(groom, out_dispatch);
    }
    if !is_valid_ptr(groom) || !is_valid_ptr(out_dispatch as usize) {
        return;
    }
    if ACTIVE.load(Ordering::Acquire) {
        if let Some(actor_idx) = find_active_groom_actor(groom) {
            let (f_e8, f_ea, col_ab) = unsafe {
                let e8 = out_dispatch.add(0xE8).read();
                let ea = out_dispatch.add(0xEA).read();
                out_dispatch.add(0xE8).write(e8 & !0x02);
                out_dispatch.add(0xEA).write(ea & !0x40);
                // Belt-and-suspenders guard on `groom[+0xAB]` (`groom[+0xA8] >> 24`, written by
                // `SmhPreDispatch` @ `0x142BD3C43` -> `0x145338000` right before `BuildSimDispatch`):
                // ensures `smh_pose_0:CS_UpdatePosePosition` skips `label_0678` (stale body OBB/capsule
                // colliders) and outputs pure 8-bone LBS skinned strand positions.
                let p_ab = (groom as *mut u8).add(0xAB);
                let ab = p_ab.read();
                if ab != 0 {
                    p_ab.write(0);
                }
                (e8, ea, ab)
            };
            SMH_SIM_SUPPRESSED[actor_idx].fetch_add(1, Ordering::Relaxed);
            if col_ab != 0 {
                SMH_COL_CLEARED[actor_idx].fetch_add(1, Ordering::Relaxed);
            }
            if (f_e8 & 0x02) != 0 || col_ab != 0 {
                if (f_e8 & 0x02) != 0 {
                    SMH_SIM_WAS_ON[actor_idx].fetch_add(1, Ordering::Relaxed);
                }
                let should_log = SMH_SIM_LOG_BUDGET[actor_idx]
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                    .is_ok();
                if should_log {
                    tracing::info!(
                        "intimacy[smh_sim] suppressed actor{actor_idx} groom={groom:#x} (e8=0x{f_e8:02x}->0x{:02x}, ea=0x{f_ea:02x}->0x{:02x}, col_ab={col_ab}->0)",
                        f_e8 & !0x02,
                        f_ea & !0x40
                    );
                }
            }
        }
    } else if take_reset_groom(groom) {
        unsafe {
            let f_ea = out_dispatch.add(0xEA).read();
            out_dispatch.add(0xEA).write(f_ea & !0x40);
        }
        SMH_SIM_RESETS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Resolves `comp = [ctx + 0x00]` (`CAnimDirectorComponentSecMo*`) ONLY if `ACTIVE` is true and
/// its owning `CEntity*` (`[[comp + 0x08] + 0x00]`) is one of our two live intimacy scene actors.
#[inline]
fn secmo_active_actor_comp(ctx: usize) -> Option<usize> {
    if !ACTIVE.load(Ordering::Acquire) || !is_valid_ptr(ctx) {
        return None;
    }
    let comp = unsafe { rd::<usize>(ctx)? };
    if !is_valid_ptr(comp) {
        return None;
    }
    let anim_dir = unsafe { rd::<usize>(comp + 0x08)? };
    if !is_valid_ptr(anim_dir) {
        return None;
    }
    let ent = unsafe { rd::<usize>(anim_dir)? };
    if ent == 0 {
        return None;
    }
    let p0 = ACTOR_PED[0].load(Ordering::Relaxed);
    let p1 = ACTOR_PED[1].load(Ordering::Relaxed);
    if (p0 != 0 && ent == p0) || (p1 != 0 && ent == p1) {
        Some(comp)
    } else {
        None
    }
}

/// Detour of `CAnimDirectorComponentSecMo::SyncNodeFlags(ctx, node)` (`0x142BA5D80`).
/// Temporarily masks `[comp + 0x1F0]` bits `2..6` (`& !0x7C`), sets cloth/secmo LOD (`+0x184/+0x188`)
/// to `3.0` (skinned LOD >= 2) and weight (`+0x18C`) to `0.0` for our two active scene actors, calls
/// Rockstar's original sync function (which natively switches `crmtNodeCloth` / `crmtNodeSecondaryMotion`
/// into pure skinned mode), and immediately restores the exact original component fields so there is
/// zero persistent mutation when the scene ends.
pub extern "system" fn hook_secmo_sync_node_flags(ctx: usize, node: usize) {
    let orig_addr = ORIG_SECMO_SYNC_NODE_FLAGS.load(Ordering::Acquire);
    if orig_addr == 0 {
        return;
    }
    let orig: extern "system" fn(usize, usize) = unsafe { std::mem::transmute(orig_addr) };
    if let Some(comp) = secmo_active_actor_comp(ctx) {
        unsafe {
            let p_1f0 = (comp + 0x1F0) as *mut u8;
            let p_184 = (comp + 0x184) as *mut f32;
            let p_188 = (comp + 0x188) as *mut f32;
            let p_18c = (comp + 0x18C) as *mut f32;
            let orig_1f0 = p_1f0.read();
            let orig_184 = p_184.read_unaligned();
            let orig_188 = p_188.read_unaligned();
            let orig_18c = p_18c.read_unaligned();
            p_1f0.write(orig_1f0 & !0x7C);
            p_184.write_unaligned(3.0f32);
            p_188.write_unaligned(3.0f32);
            p_18c.write_unaligned(0.0f32);
            orig(ctx, node);
            p_1f0.write(orig_1f0);
            p_184.write_unaligned(orig_184);
            p_188.write_unaligned(orig_188);
            p_18c.write_unaligned(orig_18c);
        }
        SECMO_SUPPRESSED.fetch_add(1, Ordering::Relaxed);
    } else {
        orig(ctx, node);
    }
}

/// Detour of `CAnimDirectorComponentSecMo::InitNodeFlags(ctx, node)` (`0x142BA64C0`).
/// Ensures outfit/cloth rebuilds that occur while a scene is active (e.g. toggling undress mid-scene)
/// also initialize `crmtNodeCloth` / `crmtNodeSecondaryMotion` cleanly into skinned mode, then
/// immediately restores `[comp + 0x1F0]`.
pub extern "system" fn hook_secmo_init_node_flags(ctx: usize, node: usize) {
    let orig_addr = ORIG_SECMO_INIT_NODE_FLAGS.load(Ordering::Acquire);
    if orig_addr == 0 {
        return;
    }
    let orig: extern "system" fn(usize, usize) = unsafe { std::mem::transmute(orig_addr) };
    if let Some(comp) = secmo_active_actor_comp(ctx) {
        unsafe {
            let p_1f0 = (comp + 0x1F0) as *mut u8;
            let orig_1f0 = p_1f0.read();
            p_1f0.write(orig_1f0 & !0x7C);
            orig(ctx, node);
            p_1f0.write(orig_1f0);
        }
        SECMO_SUPPRESSED.fetch_add(1, Ordering::Relaxed);
    } else {
        orig(ctx, node);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jiggle_strength_clamps_to_slider_range_and_zero_disables() {
        set_breast_jiggle_strength(-10);
        assert_eq!(breast_jiggle_strength(), JIGGLE_STRENGTH_MIN);
        set_breast_jiggle_strength(999);
        assert_eq!(breast_jiggle_strength(), JIGGLE_STRENGTH_MAX);
        set_butt_jiggle_strength(JIGGLE_STRENGTH_DEFAULT);
        assert_eq!(butt_jiggle_strength(), JIGGLE_STRENGTH_DEFAULT);
    }

    #[test]
    fn breast_spring_bounces_and_settles_cleanly() {
        let mut side = BreastSpringSide::new();
        // Drive an upward/downward cyclic thrust at ~2 Hz for 1 s, verify measurable bounce within clamp.
        let mut peak_full_x = 0.0f32;
        let mut peak_mid_x = 0.0f32;
        for step in 0..60 {
            let t = (step as f32) / 60.0;
            let drive = Vec3::new((2.0 * std::f32::consts::PI * 2.0 * t).sin() * 8.0, 0.0, 0.0);
            side.step(drive, 1.0 / 60.0, 14.5, 0.23, 18.5, 0.20);
            peak_full_x = peak_full_x.max(side.full_x.x.abs());
            peak_mid_x = peak_mid_x.max(side.mid_x.x.abs());
        }
        assert!(peak_full_x > 0.008 && peak_full_x <= 0.024, "peak_full_x={peak_full_x}");
        assert!(peak_mid_x > 0.004 && peak_mid_x <= 0.014, "peak_mid_x={peak_mid_x}");

        // Release driving force and verify damped settling near zero.
        for _ in 0..180 {
            side.step(Vec3::ZERO, 1.0 / 60.0, 14.5, 0.23, 18.5, 0.20);
        }
        assert!(side.full_x.x.abs() < 1e-3, "settled full_x={:?}", side.full_x);
        assert!(side.mid_x.x.abs() < 1e-3, "settled mid_x={:?}", side.mid_x);
    }

    #[test]
    fn butt_spring_bounces_and_settles_cleanly() {
        let mut cheek = ButtSpringSide::new();
        let mut peak_y = 0.0f32;
        for step in 0..60 {
            let t = (step as f32) / 60.0;
            let drive = Vec3::new(0.0, (2.0 * std::f32::consts::PI * 2.0 * t).sin() * 9.0, 0.0);
            cheek.step(drive, 1.0 / 60.0, 13.4, 0.24);
            peak_y = peak_y.max(cheek.x.y.abs());
        }
        assert!(peak_y > 0.008 && peak_y <= 0.020, "peak_y={peak_y}");
        for _ in 0..180 {
            cheek.step(Vec3::ZERO, 1.0 / 60.0, 13.4, 0.24);
        }
        assert!(cheek.x.y.abs() < 1e-3, "settled butt x={:?}", cheek.x);
    }

    #[test]
    fn wrist_twist_x_decomposition_is_exact() {
        let ax_x = Vec3::new(1.0, 0.0, 0.0);
        let ax_z = Vec3::new(0.0, 0.0, 1.0);
        for deg in [-85.0f32, -45.0, 0.0, 35.0, 78.0] {
            let q_pure = Quat::from_axis_angle(ax_x, deg.to_radians());
            let got = extract_twist_x_rad(q_pure).to_degrees();
            assert!((got - deg).abs() < 1e-3, "pure twist {deg} != {got}");
            // Combined swing (around Z) * twist (around X)
            let q_combo = Quat::from_axis_angle(ax_z, 30.0f32.to_radians()).mul(q_pure).normalize();
            let got_combo = extract_twist_x_rad(q_combo).to_degrees();
            assert!((got_combo - deg).abs() < 0.25, "combo twist {deg} != {got_combo}");
        }
    }

    #[test]
    fn oral_mouth_lock_quat_aligns_shaft_to_target_within_tenth_mm() {
        let from = Vec3::new(0.16, 0.98, 0.0).normalize();
        let to = Vec3::new(-0.08, 0.97, 0.14).normalize();
        let dq = quat_from_to_clamped(from, to, 28.0f32.to_radians());
        let aimed = dq.rotate_vec(from);
        let err = aimed.sub(to).len_sq().sqrt();
        assert!(err < 1e-4, "aim err={err}");
    }

    #[test]
    fn groom_tracker_suppresses_while_active_and_resets_once_on_exit() {
        clear_groom_tables();
        // Jason has ~16 strand-hair grooms; verify actor 0 can never crowd out actor 1's 6 grooms!
        for i in 0..18usize {
            track_active_groom(0, 0x2796_E0000 + i * 0x100);
        }
        let g1 = 0x2796_E70C8usize;
        let g2 = 0x2796_E83A0usize;
        let other = 0x2796_FFFF0usize;

        track_active_groom(1, g1);
        track_active_groom(1, g1); // idempotent duplicate
        track_active_groom(1, g2);
        assert_eq!(active_groom_count(0), 18);
        assert_eq!(active_groom_count(1), 2);
        assert_eq!(find_active_groom_actor(0x2796_E0000), Some(0));
        assert_eq!(find_active_groom_actor(g1), Some(1));
        assert_eq!(find_active_groom_actor(g2), Some(1));
        assert_eq!(find_active_groom_actor(other), None);

        arm_post_exit_groom_resets();
        assert_eq!(find_active_groom_actor(g1), None);
        assert_eq!(find_active_groom_actor(g2), None);

        // Exactly one reset per previously active groom, zero for unrelated grooms.
        assert!(take_reset_groom(g1));
        assert!(!take_reset_groom(g1));
        assert!(take_reset_groom(g2));
        assert!(!take_reset_groom(g2));
        assert!(take_reset_groom(0x2796_E0000));
        assert!(!take_reset_groom(other));
    }

    #[test]
    fn stage_floor_lift_only_lifts_deep_lying_poses() {
        use crate::pack::{ActorClip, BoneTrack};
        let make_clip = |off_z: f32, root_z: f32| ActorClip {
            root_offset: Vec3::new(0.0, 0.0, off_z),
            root_yaw: 0.0,
            rig_kind: 0,
            tracks: vec![BoneTrack {
                bone_hash: joaat32("SKEL_ROOT"),
                rot: None,
                trans: Some(vec![Vec3::new(0.0, 0.0, root_z)]),
            }],
        };
        // Standing & kneeling poses stay at 0.0 lift so feet/knees stay planted on floor.
        assert_eq!(compute_stage_floor_lift_z(&[make_clip(0.128, -0.084), make_clip(0.088, -0.090)]), 0.0);
        assert_eq!(compute_stage_floor_lift_z(&[make_clip(0.100, -0.084), make_clip(0.058, -0.762)]), 0.0);
        assert_eq!(compute_stage_floor_lift_z(&[make_clip(0.061, -0.517), make_clip(0.005, -0.549)]), 0.0);

        // Deep lying poses (Missionary, Cowgirl, Prone) get exact anatomical floor-clearance lift.
        let miss = compute_stage_floor_lift_z(&[make_clip(0.101, -0.738), make_clip(-0.039, -0.824)]);
        assert!((miss - 0.103).abs() < 0.002, "missionary lift={miss}");
        let cowgirl = compute_stage_floor_lift_z(&[make_clip(-0.071, -0.837), make_clip(0.044, -0.670)]);
        assert!((cowgirl - 0.148).abs() < 0.002, "cowgirl lift={cowgirl}");
        let prone = compute_stage_floor_lift_z(&[make_clip(0.029, -0.743), make_clip(-0.013, -0.903)]);
        assert!((prone - 0.156).abs() < 0.002, "prone lift={prone}");
    }

    #[test]
    fn car_cabin_and_hood_stage_offsets_seat_driver_and_place_partner_on_hood() {
        use crate::furniture::{CarCabinProfile, CarHoodProfile, CarSceneConstraint};
        use crate::pack::{ActorClip, BoneTrack};
        let make_root = |x: f32, y: f32, z: f32| ActorClip {
            root_offset: Vec3::ZERO,
            root_yaw: 0.0,
            rig_kind: 0,
            tracks: vec![BoneTrack {
                bone_hash: joaat32("SKEL_ROOT"),
                rot: None,
                trans: Some(vec![Vec3::new(x, y, z)]),
            }],
        };

        // 1. Inside-car Front Seat: car facing North (+Y), yaw = 0 -> local -Y = +Y (car fwd)
        // Wait: yaw_for_local_neg_y((0,1,0)) = atan2(0, -1) = PI!
        let car_yaw = crate::furniture::yaw_for_local_neg_y(Vec3::new(0.0, 1.0, 0.0));
        let seat_pelvis = Vec3::new(0.38, 0.20, 2.95);
        let anchor = Vec3::new(0.38, 0.20, 3.39);
        let cab = CarCabinProfile {
            seat_pelvis,
            car_right: Vec3::new(1.0, 0.0, 0.0),
            car_fwd: Vec3::new(0.0, 1.0, 0.0),
            floor_z: 2.43,
            max_recline_back_m: 0.12,
            max_fwd_m: 0.55,
            ceiling_z: [3.62, 3.66, 3.66, 3.60, 3.42, 3.20, 3.05],
            is_rear: false,
        };
        // Seated sex: A0 at (0, -0.15, -0.46), A1 at (0, -0.34, -0.31)
        let off_sex = compute_car_stage_offset(
            anchor,
            car_yaw,
            &[make_root(0.0, -0.15, -0.46), make_root(0.0, -0.34, -0.31)],
            CarSceneConstraint::Cabin(cab),
        );
        let p0_w = anchor.add(off_sex).add(Vec3::new(0.0, -0.15, -0.46).rotate_z(car_yaw));
        // Guy's pelvis sits squarely on `seat_pelvis` (within subtle <=6 cm cushion sink!)
        assert!((p0_w.x - seat_pelvis.x).abs() < 1e-4);
        assert!((p0_w.y - seat_pelvis.y).abs() < 1e-4);
        assert!((p0_w.z - seat_pelvis.z).abs() <= 0.065, "p0_w.z={} seat={}", p0_w.z, seat_pelvis.z);

        // Kneel oral: with max_recline_back_m = 0.0 (real seats), actor0 NEVER gets pushed backward into seatback!
        let mut cab_zero_recl = cab;
        cab_zero_recl.max_recline_back_m = 0.0;
        let off_oral_no_clip = compute_car_stage_offset(
            anchor,
            car_yaw,
            &[make_root(0.0, -0.04, -0.44), make_root(0.0, -0.80, -0.70)],
            CarSceneConstraint::Cabin(cab_zero_recl),
        );
        let p0_oral_nc = anchor.add(off_oral_no_clip).add(Vec3::new(0.0, -0.04, -0.44).rotate_z(car_yaw));
        assert!((p0_oral_nc.y - seat_pelvis.y).abs() < 1e-4, "must never clip backward into backrest");
        assert!((p0_oral_nc.z - seat_pelvis.z).abs() < 1e-4);

        // Rear sideways pose (`A1` behind `A0` at +0.38 local Y -> -0.33 m car_fwd): shifts cleanly FORWARD off rear seatback!
        let off_side = compute_car_stage_offset(
            anchor,
            car_yaw,
            &[make_root(0.0, 0.048, -0.326), make_root(0.0, 0.381, -0.419)],
            CarSceneConstraint::Cabin(cab_zero_recl),
        );
        let p1_side = anchor.add(off_side).add(Vec3::new(0.0, 0.381, -0.419).rotate_z(car_yaw));
        assert!(p1_side.y >= seat_pelvis.y - 0.06, "rear actor1 must clear rear backrest, got y={}", p1_side.y);

        // 2. Car Hood: outward = +Y (front of car), yaw_for_local_pos_y((0,1,0)) = 0
        let hood_yaw = crate::furniture::yaw_for_local_pos_y(Vec3::new(0.0, 1.0, 0.0));
        let contact_xy = Vec3::new(0.0, 2.20, 0.0);
        let hood_anchor = Vec3::new(0.0, 1.96, 2.64); // 24 cm inward from lip
        let hood = CarHoodProfile {
            contact_xy,
            outward: Vec3::new(0.0, 1.0, 0.0),
            hood_z: 2.46,
            floor_z: 1.56,
            is_trunk: false,
        };
        // Leaning/fingering stage where A1 has positive local Y (+0.13) and low Z (-0.24):
        // must pull her INWARD onto the hood (`y <= 2.20 - 0.24 = 1.96`) AND keep pelvis ON TOP of hood_z!
        let off_lean = compute_car_stage_offset(
            hood_anchor,
            hood_yaw,
            &[make_root(0.0, 0.40, -0.16), make_root(0.0, 0.13, -0.24)],
            CarSceneConstraint::Hood(hood),
        );
        let a1_w = hood_anchor.add(off_lean).add(Vec3::new(0.0, 0.13, -0.24).rotate_z(hood_yaw));
        assert!(a1_w.y <= contact_xy.y - 0.23, "actor1 must sit on hood, got y={}", a1_w.y);
        assert!(a1_w.z >= hood.hood_z + 0.10, "actor1 pelvis must clear hood metal, got z={}", a1_w.z);

        // Kneeling oral on ground (`A1.z = -0.80`): must step OUTWARD in front of bumper!
        let off_k = compute_car_stage_offset(
            hood_anchor,
            hood_yaw,
            &[make_root(0.0, 0.21, -0.08), make_root(0.0, -0.05, -0.80)],
            CarSceneConstraint::Hood(hood),
        );
        let a1_k = hood_anchor.add(off_k).add(Vec3::new(0.0, -0.05, -0.80).rotate_z(hood_yaw));
        assert!(a1_k.y >= contact_xy.y + 0.17, "kneeling oral must clear bumper, got y={}", a1_k.y);

        // 3. Headroom tuck angle: 0 on tall cars, smooth ~24-58 deg on tight roofs
        assert_eq!(compute_headroom_tuck_rad(0.0), 0.0);
        let t_med = compute_headroom_tuck_rad(0.08).to_degrees();
        let t_low = compute_headroom_tuck_rad(0.20).to_degrees();
        assert!(t_med > 20.0 && t_med < 40.0, "t_med={t_med}");
        assert!(t_low > 45.0 && t_low <= 58.1, "t_low={t_low}");
    }

    #[test]
    fn arm_torso_clearance_rotates_penetrating_arm_outside_partner_chest_without_moving_clean_poses() {
        // Exact Issue #50 Screenshot 03 geometry: Jason's right forearm passes straight through partner's chest.
        // Partner spine capsule along Z at (0.0, 0.36, 0.90..1.45), Jason's right shoulder at (0.19, 0.02, 1.38).
        let cap_a = Vec3::new(0.0, 0.36, 0.90);
        let cap_b = Vec3::new(0.0, 0.36, 1.45);
        let shoulder = Vec3::new(0.19, 0.02, 1.38);
        let elbow_pen = Vec3::new(0.10, 0.24, 1.18);
        let hand_pen = Vec3::new(-0.02, 0.38, 1.24); // passes ~0.04m from partner spine centerline!

        let (dq_ua, dq_fa) = solve_arm_torso_clearance_obj(
            shoulder,
            elbow_pen,
            hand_pen,
            cap_a,
            cap_b,
            ARM_TORSO_CLEARANCE_RADIUS_M,
        )
        .expect("penetrating forearm must produce a shoulder/forearm clearance rotation");
        let new_elbow = shoulder.add(dq_ua.rotate_vec(elbow_pen.sub(shoulder)));
        let hand_after_ua = shoulder.add(dq_ua.rotate_vec(hand_pen.sub(shoulder)));
        let new_hand = new_elbow.add(dq_fa.rotate_vec(hand_after_ua.sub(new_elbow)));
        // Verify segment lengths preserved (pure rotations around shoulder & elbow)
        assert!((new_elbow.dist(shoulder) - elbow_pen.dist(shoulder)).abs() < 1e-4);
        assert!((new_hand.dist(new_elbow) - hand_pen.dist(elbow_pen)).abs() < 1e-4);
        // Verify cleared distance to partner torso capsule significantly improves & clears chest core
        let (d_before, _, _) = closest_arm_to_torso_axis(elbow_pen, hand_pen, cap_a, cap_b);
        let (d_after, _, _) = closest_arm_to_torso_axis(new_elbow, new_hand, cap_a, cap_b);
        assert!(d_before < 0.09, "setup should penetrate, d_before={d_before:.4}m");
        assert!(
            d_after >= ARM_TORSO_CLEARANCE_RADIUS_M - 0.015,
            "cleared forearm dist={d_after:.4}m (before={d_before:.4}m)"
        );

        // Severe core penetration (`crib_bed_extra/04_bed_cunnilingus` ~0.008m from spine)
        let sh2 = Vec3::new(0.20, 0.0, 0.45);
        let el2 = Vec3::new(0.05, 0.20, 0.40);
        let ha2 = Vec3::new(-0.05, 0.40, 0.42);
        let c2a = Vec3::new(0.0, 0.25, 0.10);
        let c2b = Vec3::new(0.0, 0.25, 0.65);
        let (dq_ua2, dq_fa2) = solve_arm_torso_clearance_obj(
            sh2,
            el2,
            ha2,
            c2a,
            c2b,
            ARM_TORSO_CLEARANCE_RADIUS_M,
        )
        .expect("deep penetration must resolve");
        let ne2 = sh2.add(dq_ua2.rotate_vec(el2.sub(sh2)));
        let ha2_1 = sh2.add(dq_ua2.rotate_vec(ha2.sub(sh2)));
        let nh2 = ne2.add(dq_fa2.rotate_vec(ha2_1.sub(ne2)));
        let (d2_before, _, _) = closest_arm_to_torso_axis(el2, ha2, c2a, c2b);
        let (d2_after, _, _) = closest_arm_to_torso_axis(ne2, nh2, c2a, c2b);
        assert!(d2_after > d2_before + 0.08, "deep cleared dist={d2_after:.4}m vs {d2_before:.4}m");

        // Clean non-clipping arm hugging cleanly around outside (> 0.20m away) -> None (untouched!)
        let elbow_ok = Vec3::new(0.26, 0.22, 1.22);
        let hand_ok = Vec3::new(0.22, 0.44, 1.26);
        assert!(
            solve_arm_torso_clearance_obj(shoulder, elbow_ok, hand_ok, cap_a, cap_b, ARM_TORSO_CLEARANCE_RADIUS_M)
                .is_none(),
            "clean arm outside clearance radius must remain untouched"
        );
    }

    #[test]
    fn elbow_hinge_guard_blocks_hyperextension_and_off_axis_snap() {
        let q_def = Quat::IDENTITY;
        // Normal +60 deg elbow flexion stays untouched
        let q_ok = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 60.0f32.to_radians());
        let (_, fz_ok, ch_ok) = clamp_elbow_hinge_local(q_def, q_ok);
        assert!(!ch_ok && (fz_ok.to_degrees() - 60.0).abs() < 0.5);

        // Backward hyperextension (-70 deg) + lateral sideways bend (45 deg around Y) gets clamped cleanly
        let q_bad = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 45.0f32.to_radians())
            .mul(Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), -70.0f32.to_radians()))
            .normalize();
        let (q_fix, fz_fix, ch_bad) = clamp_elbow_hinge_local(q_def, q_bad);
        assert!(ch_bad);
        assert!(fz_fix >= -0.49 && fz_fix <= 2.16, "fz_fix={fz_fix}");
        let dq = q_def.conj().mul(q_fix).normalize();
        let q_off = dq.mul(Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), -fz_fix)).normalize();
        let off_deg = 2.0 * q_off.w.abs().min(1.0).acos().to_degrees();
        assert!(off_deg <= 21.0, "off_deg={off_deg}");
    }

    #[test]
    fn morph_radius_head_leg_depth_and_backplane_solvers_prevent_clipping() {
        // 1) Morph-scaled torso radius expands smoothly for voluptuous VICBBE presets on actor 1
        assert!((morph_scaled_torso_radius(0, 1.4, 1.5) - ARM_TORSO_CLEARANCE_RADIUS_M).abs() < 1e-4);
        assert!(morph_scaled_torso_radius(1, 1.25, 1.55) > 0.168);
        assert!(morph_scaled_torso_radius(1, 2.5, 2.5) <= 0.196);

        // 2) Arm-vs-head clearance clears a hand stabbing 5.6cm from partner's skull center
        let sh = Vec3::new(0.20, 0.0, 1.35);
        let el = Vec3::new(0.14, 0.18, 1.44);
        let hd = Vec3::new(0.02, 0.34, 1.50);
        let partner_head = Vec3::new(0.0, 0.32, 1.48);
        let dq_h = solve_arm_head_clearance_obj(sh, el, hd, partner_head, ARM_HEAD_CLEARANCE_RADIUS_M)
            .expect("hand inside partner skull must produce clearance rotation");
        let hd_new = sh.add(dq_h.rotate_vec(hd.sub(sh)));
        assert!(hd_new.dist(partner_head) > hd.dist(partner_head) + 0.05);

        // 3) Thigh-vs-torso clearance abducts a knee penetrating deep into partner's torso
        let thg = Vec3::new(0.12, 0.0, 0.88);
        let clf = Vec3::new(0.03, 0.32, 0.96);
        let ta = Vec3::new(0.0, 0.34, 0.72);
        let tb = Vec3::new(0.0, 0.34, 1.25);
        let dq_l = solve_thigh_torso_clearance_obj(thg, clf, ta, tb, LEG_TORSO_CLEARANCE_RADIUS_M)
            .expect("penetrating thigh must clear partner torso");
        let clf_new = thg.add(dq_l.rotate_vec(clf.sub(thg)));
        let (d_before, _, _) = closest_arm_to_torso_axis(thg.lerp(clf, 0.35), clf, ta, tb);
        let (d_after, _, _) = closest_arm_to_torso_axis(thg.lerp(clf_new, 0.35), clf_new, ta, tb);
        assert!(d_after > d_before + 0.05, "before={d_before:.3} after={d_after:.3}");

        // 4) Distal penis depth clamp prevents enlarged 1.35x shaft from protruding out belly/skull
        assert!((compute_distal_penis_scale_x(0.18, 0.22, true) - 1.0).abs() < 1e-4);
        let clamped = compute_distal_penis_scale_x(0.28, 0.20, true);
        assert!(clamped < 0.70 && clamped >= 0.22, "clamped={clamped}");

        // 5) BackPlane clearance catches head behind wall/backrest and ignores points safely in front
        let bp = BackPlaneProfile {
            plane_point: Vec3::new(0.0, 1.0, 0.0),
            outward: Vec3::new(0.0, -1.0, 0.0),
            margin_m: 0.12,
            max_push_m: 0.45,
        };
        assert!((compute_backplane_penetration(Vec3::new(0.0, 0.96, 1.4), bp, 0.12) - 0.08).abs() < 1e-4);
        assert_eq!(compute_backplane_penetration(Vec3::new(0.0, 0.70, 1.4), bp, 0.12), 0.0);
    }

    #[test]
    fn round2_multi_capsule_clears_buttocks_neck_head_on_waist_calves_and_foreplay_penis() {
        // 1) Hand/fingers plunging into partner buttock/hip sphere get swept cleanly outside
        let sh = Vec3::new(0.24, 0.0, 1.28);
        let el = Vec3::new(0.22, 0.18, 1.05);
        let hd = Vec3::new(0.14, 0.34, 0.94);
        let tip = hd.add(hd.sub(el).normalize().scale(0.125));
        let caps = [
            CapsuleCol::sphere(Vec3::new(0.09, 0.38, 0.92), 0.155), // BM_R_Butt + curvy hip crest
        ];
        let (dq_ua, dq_fa) = solve_arm_multi_capsule_step_obj(
            sh, el, hd, tip, &caps, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.38, 1.1), 24.0, 20.0
        ).expect("hand plunging into curvy glute must produce clearance");
        let el1 = sh.add(dq_ua.rotate_vec(el.sub(sh)));
        let tip1 = el1.add(dq_fa.rotate_vec(dq_ua.rotate_vec(tip.sub(el))));
        assert!(tip1.dist(caps[0].a) > tip.dist(caps[0].a) + 0.03);

        // 2) Hand slicing through partner neck/clavicle bridge during standing kiss gets cleared
        let neck_caps = [
            CapsuleCol::tapered(Vec3::new(0.0, 0.32, 1.32), Vec3::new(0.0, 0.32, 1.52), 0.095, 0.090, 0.0, 1.0),
            CapsuleCol::tapered(Vec3::new(0.0, 0.32, 1.38), Vec3::new(0.17, 0.32, 1.35), 0.100, 0.095, 0.0, 1.0),
        ];
        let k_sh = Vec3::new(0.22, 0.0, 1.35);
        let k_el = Vec3::new(0.16, 0.20, 1.36);
        let k_hd = Vec3::new(0.06, 0.33, 1.39);
        let k_tip = k_hd.add(Vec3::new(-0.10, 0.02, 0.04));
        assert!(
            solve_arm_multi_capsule_step_obj(
                k_sh, k_el, k_hd, k_tip, &neck_caps, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.32, 1.1), 24.0, 20.0
            ).is_some(),
            "hand slicing through partner neck/clavicle must clear"
        );

        // 3) Wrapped calf/ankle clipping partner thigh gets pushed outside cleanly
        let leg_caps = [
            CapsuleCol::tapered(Vec3::new(0.11, 0.30, 0.88), Vec3::new(0.12, 0.30, 0.44), 0.125, 0.085, 0.0, 0.95),
        ];
        let thg = Vec3::new(0.16, 0.02, 0.92);
        let clf = Vec3::new(0.26, 0.24, 0.72);
        let ft = Vec3::new(0.13, 0.31, 0.56);
        let (dq_t, dq_c) = solve_leg_multi_capsule_obj(thg, clf, ft, &leg_caps, 18.0, 18.0)
            .expect("calf/foot clipping partner thigh must clear");
        assert!(dq_t.w.abs() < 0.9999 || dq_c.w.abs() < 0.9999);

        // 4) Foreplay penis tuck fires when shaft pokes partner abdomen/pubis and ignores distant partners
        assert!(should_tuck_foreplay_penis(
            Vec3::new(0.0, 0.06, 0.92),
            Vec3::new(0.0, 0.24, 0.94),
            Vec3::new(0.0, 0.30, 0.90),
            Vec3::new(0.0, 0.30, 1.38),
        ));
        assert!(!should_tuck_foreplay_penis(
            Vec3::new(0.0, 0.06, 0.92),
            Vec3::new(0.0, 0.22, 0.94),
            Vec3::new(0.0, 0.75, 0.90),
            Vec3::new(0.0, 0.75, 1.38),
        ));
    }

    #[test]
    fn round3_shoulder_pivot_clears_without_elbow_clamp_loss_and_blocks_belly_protrusion() {
        // 1) Bent forearm + thumb grazing a curvy buttock clears via 3-DOF shoulder rotation
        //    (including humeral axial twist) AND pure +Z elbow hinge — surviving `clamp_elbow_hinge_local`!
        let sh = Vec3::new(0.24, 0.0, 1.28);
        let el = Vec3::new(0.22, 0.18, 1.04);
        let hd = Vec3::new(0.14, 0.35, 0.96);
        let tip = hd.add(hd.sub(el).normalize().scale(0.125));
        let thumb = Some(hd.add(Vec3::new(-0.04, 0.04, 0.03)));
        let elbow_z = Vec3::new(1.0, 0.0, 0.0);
        let caps = [CapsuleCol::sphere(Vec3::new(0.09, 0.38, 0.94), 0.135)];
        let (dq_ua, dq_fa) = solve_arm_multi_capsule_r3(
            sh,
            el,
            hd,
            tip,
            thumb,
            elbow_z,
            1.30, // muscular Jason a.json arm
            &caps,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.38, 1.1),
            15.0,
            14.0,
        )
        .expect("arm with +R_limb flesh radius must clear curvy glute");
        let ua_deg = 2.0 * dq_ua.w.abs().min(1.0).acos().to_degrees();
        assert!(ua_deg > 3.0, "shoulder pivot must absorb lateral clearance (ua_deg={ua_deg:.1})");
        let fa_deg = 2.0 * dq_fa.w.abs().min(1.0).acos().to_degrees();
        if fa_deg > 0.5 {
            let axis_after = dq_ua.rotate_vec(elbow_z).normalize();
            let fa_axis = Vec3::new(dq_fa.x, dq_fa.y, dq_fa.z).normalize();
            assert!(fa_axis.dot(axis_after).abs() > 0.98, "dq_fa must stay pure +Z hinge");
        }

        // 2) Enlarged 1.35x shaft (`true_len = 0.28 m`) at `max_allowed_len = 0.13 m` compresses
        //    both Penis02 (0.18) and Penis01 (<=0.70) so glans never pokes out her lower abdomen!
        let (p1_s, p2_s) = compute_penis_canal_scales(0.28, 0.13, true);
        assert!(p1_s < 0.70 && p1_s >= 0.45, "p1_s={p1_s}");
        assert!(p2_s <= 0.20, "p2_s={p2_s}");
        let (p1_ok, p2_ok) = compute_penis_canal_scales(0.16, 0.20, true);
        assert!((p1_ok - 1.0).abs() < 1e-4 && (p2_ok - 1.0).abs() < 1e-4);
    }

    #[test]
    fn round4_self_thigh_and_elbow_first_clearance_preserves_pure_z_hinge() {
        // Forearm piercing actor's OWN curvy thigh (`is_self = true, check_ua = true`) must clear cleanly
        // via elbow hinge + shoulder pivot without breaking local +Z elbow hinge alignment!
        let sh = Vec3::new(0.18, 0.0, 0.22);
        let el = Vec3::new(0.24, 0.16, 0.16);
        let hd = Vec3::new(0.12, 0.34, 0.20);
        let tip = hd.add(hd.sub(el).normalize().scale(0.120));
        let elbow_z = Vec3::new(0.0, 0.0, 1.0);
        let caps = [
            CapsuleCol::self_tapered(
                Vec3::new(0.11, 0.22, 0.14),
                Vec3::new(0.18, 0.44, 0.34),
                0.118,
                0.085,
                0.06,
                0.96,
                true,
            ),
        ];
        let (dq_ua, dq_fa) = solve_arm_multi_capsule_r4(
            sh,
            el,
            hd,
            tip,
            None,
            elbow_z,
            1.0,
            &caps,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.60, 0.40),
            13.0,
            13.0,
        )
        .expect("Round 4 must clear forearm buried inside own curvy thigh");
        let ua_deg = 2.0 * dq_ua.w.abs().min(1.0).acos().to_degrees();
        let fa_deg = 2.0 * dq_fa.w.abs().min(1.0).acos().to_degrees();
        assert!(ua_deg + fa_deg > 2.5, "must move arm out of own thigh (ua={ua_deg:.1}, fa={fa_deg:.1})");
        if fa_deg > 0.5 {
            let axis_after = dq_ua.rotate_vec(elbow_z).normalize();
            let fa_axis = Vec3::new(dq_fa.x, dq_fa.y, dq_fa.z).normalize();
            assert!(fa_axis.dot(axis_after).abs() > 0.98, "conjugated dq_fa must stay pure +Z hinge");
        }
    }
}
