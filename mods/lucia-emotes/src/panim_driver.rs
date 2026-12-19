//! Solo `.panim` Runtime Skeleton Pose Driver for Lucia & Female Swaps.
//!
//! Hooks `crSkeleton::PoseAndUpdateFused` (`0x04DA_5740`) and `crSkeleton::Update` (`0x04DA_4DB0`)
//! via safe chaining (`detour_or_chain`), strictly inactive unless a Custom `.panim` solo pose is
//! playing! Preserves existing live bone scales (`dst + 0x20`) so VI CBBE (`vi_body.dll`) morphs
//! stay 100% intact, transfers `SKEL_ROOT` motion onto `SKEL_Pelvis` + `SKEL_Spine_Root`, rebuilds
//! object matrices via `RVA_COMPUTE_BONE_OBJ` (`0x04DA_5AE0`), and applies live spring-damper
//! breast & buttock jiggle physics (`SEC_L/R_*_Breast` + `BM/MH_L/R_Butt`)!

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};

use crate::catalog::{ActorClip, SoloPanimPose};
use crate::config;
use crate::detour;
use crate::math::{Quat, Vec3, joaat32, pack_world_pos, unpack_world_pos};
use crate::rva::{
    ENT_FWD_OFF, ENT_POS_OFF, ENT_RIGHT_OFF, ENT_UP_OFF, ENTRY_ANIM_DIR_UPDATE_MOTION,
    ENTRY_CR_SKELETON_POSE_UPDATE, ENTRY_CR_SKELETON_UPDATE, ENTRY_SECMO_INIT_NODE_FLAGS,
    ENTRY_SECMO_SYNC_NODE_FLAGS, ENTRY_SMH_BUILD_SIM_DISPATCH, ENTRY_SMH_UPDATE_BBOX,
    RVA_ANIM_DIR_UPDATE_MOTION, RVA_COMPUTE_BONE_OBJ, RVA_CR_SKELETON_POSE_UPDATE,
    RVA_CR_SKELETON_UPDATE, RVA_SECMO_COMP_TYPE, RVA_SECMO_INIT_NODE_FLAGS,
    RVA_SECMO_SYNC_NODE_FLAGS, RVA_SMH_BUILD_SIM_DISPATCH, RVA_SMH_COMPUTE_BBOX,
    RVA_SMH_PACK_BBOX, RVA_SMH_UPDATE_BBOX, base, bone_index_from_tag, entity_skeleton,
    is_ped_live, is_valid_ptr, rd,
};
use crate::sdk;

static ORIG_SKEL_UPDATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_POSE_UPDATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_SMH_UPDATE_BBOX: AtomicUsize = AtomicUsize::new(0);
static ORIG_SMH_BUILD_SIM_DISPATCH: AtomicUsize = AtomicUsize::new(0);
static ORIG_SECMO_SYNC_NODE_FLAGS: AtomicUsize = AtomicUsize::new(0);
static ORIG_SECMO_INIT_NODE_FLAGS: AtomicUsize = AtomicUsize::new(0);
static ORIG_ANIM_DIR_UPDATE_MOTION: AtomicUsize = AtomicUsize::new(0);

static ACTIVE: AtomicBool = AtomicBool::new(false);
static BLEND_ACTIVE: AtomicBool = AtomicBool::new(false);
static TARGET_PED: AtomicUsize = AtomicUsize::new(0);
static TARGET_SKEL: AtomicUsize = AtomicUsize::new(0);
static TARGET_HEAD_IDX: AtomicI32 = AtomicI32::new(-1);

const SKEL_HEAD_TAG: u32 = 0x34C5_3E77;
const PART_CLASS_BODY_HAIR: u32 = 0xA228_CC57;
const MAX_GROOMS: usize = 32;
static ACTIVE_GROOMS: [AtomicUsize; MAX_GROOMS] = [const { AtomicUsize::new(0) }; MAX_GROOMS];
static RESET_GROOMS: [AtomicUsize; MAX_GROOMS] = [const { AtomicUsize::new(0) }; MAX_GROOMS];

fn track_active_groom(groom: usize) {
    if groom == 0 {
        return;
    }
    for slot in &ACTIVE_GROOMS {
        if slot.load(Ordering::Acquire) == groom {
            return;
        }
    }
    for slot in &ACTIVE_GROOMS {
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
fn is_active_groom(groom: usize) -> bool {
    groom != 0 && ACTIVE_GROOMS.iter().any(|s| s.load(Ordering::Acquire) == groom)
}

fn arm_post_exit_groom_resets() {
    for src in &ACTIVE_GROOMS {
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
    for s in &ACTIVE_GROOMS {
        s.store(0, Ordering::Release);
    }
    for s in &RESET_GROOMS {
        s.store(0, Ordering::Release);
    }
}

const BM_L_BREAST_TAG: u32 = 0xDD55_D570;
const SEC_L_FULL_BREAST_TAG: u32 = 0xB9F6_05FE;
const SEC_L_MID_BREAST_TAG: u32 = 0x357C_CAC0;
const BM_R_BREAST_TAG: u32 = 0xEBAC_0423;
const SEC_R_FULL_BREAST_TAG: u32 = 0x9588_B38E;
const SEC_R_MID_BREAST_TAG: u32 = 0xC20A_F69B;

const BM_PELVIS_REAR_TAG: u32 = 0x3AC8_C682;
const BM_L_BUTT_TAG: u32 = 0xB2A7_CDA2;
const MH_L_BUTT_TAG: u32 = 0x3082_960E;
const BM_R_BUTT_TAG: u32 = 0x3BCC_5A51;
const MH_R_BUTT_TAG: u32 = 0xA6CB_B422;

const HELPER_RESET_BONES: &[&str] = &[
    "EO_L_Foot", "EO_R_Foot", "EO_L_Toe", "EO_R_Toe",
    "BM_L_Foot", "BM_R_Foot", "BM_L_Metatarsals", "BM_R_Metatarsals",
    "BM_L_Sole", "BM_R_Sole", "BM_L_ToeCrease", "BM_R_ToeCrease",
    "MH_L_HeelFoot", "MH_R_HeelFoot",
    "MH_L_Toe", "MH_R_Toe",
    "MH_L_WristVolumeTop", "MH_L_WristVolumeSide", "MH_L_WristVolumeLow",
    "MH_R_WristVolumeTop", "MH_R_WristVolumeSide", "MH_R_WristVolumeLow",
    "BM_L_Forearm", "BM_R_Forearm", "BM_L_Calf", "BM_R_Calf",
];

#[derive(Clone, Copy)]
struct ResolvedBone {
    track_idx: usize,
    bone_idx: i32,
    bone_hash: u32,
    q_def: Quat,
    t_def: Vec3,
}

#[derive(Clone, Copy)]
struct HelperBoneDef {
    bone_idx: i32,
    q_def: Quat,
    t_def: Vec3,
}

#[derive(Clone, Copy)]
struct BreastSideRig {
    bm_idx: i32,
    full: HelperBoneDef,
    mid: HelperBoneDef,
}

#[derive(Clone, Copy, Default)]
struct Spring3 {
    x: Vec3,
    v: Vec3,
}

impl Spring3 {
    fn step(&mut self, drive: Vec3, dt: f32, omega: f32, zeta: f32, max_disp: f32) -> Vec3 {
        let accel = drive
            .sub(self.x.scale(omega * omega))
            .sub(self.v.scale(2.0 * zeta * omega));
        self.v = self.v.add(accel.scale(dt));
        self.x = self.x.add(self.v.scale(dt));
        let len = self.x.len();
        if len > max_disp && len.is_finite() {
            self.x = self.x.scale(max_disp / len);
            self.v = self.v.scale(0.5);
        }
        if !self.x.x.is_finite() || !self.x.y.is_finite() || !self.x.z.is_finite() {
            self.x = Vec3::ZERO;
            self.v = Vec3::ZERO;
        }
        self.x
    }
}

struct JiggleState {
    initialized: bool,
    last_frame: u64,
    prev_chest_pos: [Vec3; 2],
    prev_chest_vel: [Vec3; 2],
    breast_full: [Spring3; 2],
    breast_mid: [Spring3; 2],
    prev_pelvis_pos: Vec3,
    prev_pelvis_vel: Vec3,
    butt_spring: [Spring3; 2],
}

impl JiggleState {
    const fn new() -> Self {
        Self {
            initialized: false,
            last_frame: u64::MAX,
            prev_chest_pos: [Vec3::ZERO; 2],
            prev_chest_vel: [Vec3::ZERO; 2],
            breast_full: [Spring3 { x: Vec3::ZERO, v: Vec3::ZERO }; 2],
            breast_mid: [Spring3 { x: Vec3::ZERO, v: Vec3::ZERO }; 2],
            prev_pelvis_pos: Vec3::ZERO,
            prev_pelvis_vel: Vec3::ZERO,
            butt_spring: [Spring3 { x: Vec3::ZERO, v: Vec3::ZERO }; 2],
        }
    }

    fn reset(&mut self) {
        self.initialized = false;
        self.last_frame = u64::MAX;
        self.prev_chest_vel = [Vec3::ZERO; 2];
        self.breast_full = [Spring3::default(); 2];
        self.breast_mid = [Spring3::default(); 2];
        self.prev_pelvis_vel = Vec3::ZERO;
        self.butt_spring = [Spring3::default(); 2];
    }
}

#[derive(Clone, Copy)]
struct RootChildBone {
    bone_idx: i32,
    parent_is_skel_root: bool,
    q_def: Quat,
    t_def: Vec3,
}

struct SoloState {
    ped: usize,
    skel: usize,
    anchor: Vec3,
    anchor_yaw: f32,
    fps: f32,
    frame_count: u32,
    looping: bool,
    time_secs: f32,
    prev_time_secs: f32,
    blend: f32,
    last_dt: f32,
    sim_frame: u64,
    clip: Option<ActorClip>,
    resolved: Vec<ResolvedBone>,
    prev_clip: Option<ActorClip>,
    prev_resolved: Vec<ResolvedBone>,
    prev_root_offset: Vec3,
    prev_root_yaw: f32,
    prev_stage_lift_z: f32,
    stage_lift_z: f32,
    reset_helpers: Vec<HelperBoneDef>,
    other_root_children: Vec<RootChildBone>,
    part1_body_bones: Vec<HelperBoneDef>,
    breast_rig: [Option<BreastSideRig>; 2],
    butt_parent_idx: i32,
    butt_bones: [Option<HelperBoneDef>; 4],
    jiggle: JiggleState,
}

static STATE: Mutex<SoloState> = Mutex::new(SoloState {
    ped: 0,
    skel: 0,
    anchor: Vec3::ZERO,
    anchor_yaw: 0.0,
    fps: 30.0,
    frame_count: 1,
    looping: true,
    time_secs: 0.0,
    prev_time_secs: 0.0,
    blend: 1.0,
    last_dt: 1.0 / 60.0,
    sim_frame: 0,
    clip: None,
    resolved: Vec::new(),
    prev_clip: None,
    prev_resolved: Vec::new(),
    prev_root_offset: Vec3::ZERO,
    prev_root_yaw: 0.0,
    prev_stage_lift_z: 0.0,
    stage_lift_z: 0.0,
    reset_helpers: Vec::new(),
    other_root_children: Vec::new(),
    part1_body_bones: Vec::new(),
    breast_rig: [None, None],
    butt_parent_idx: -1,
    butt_bones: [None; 4],
    jiggle: JiggleState::new(),
});

#[inline]
fn smoothstep(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn read_bone_default(skel: usize, bone_idx: i32) -> (Quat, Vec3) {
    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let bones_ptr = if is_valid_ptr(sd0) {
        unsafe { rd::<usize>(sd0 + 0x28) }.unwrap_or(0)
    } else {
        0
    };
    if bone_idx >= 0 && bone_idx < part0_count && is_valid_ptr(bones_ptr) {
        let rec = bones_ptr + (bone_idx as usize) * 0x50;
        let q = unsafe { rd::<[f32; 4]>(rec) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let t = unsafe { rd::<[f32; 3]>(rec + 0x10) }.unwrap_or([0.0, 0.0, 0.0]);
        (Quat::new(q[0], q[1], q[2], q[3]).normalize(), Vec3::new(t[0], t[1], t[2]))
    } else {
        (Quat::IDENTITY, Vec3::ZERO)
    }
}

fn resolve_helper_by_tag(skel: usize, tag: u32) -> Option<HelperBoneDef> {
    let bone_idx = bone_index_from_tag(skel, tag)?;
    let (q_def, t_def) = read_bone_default(skel, bone_idx);
    Some(HelperBoneDef { bone_idx, q_def, t_def })
}

fn read_cstr_name(ptr: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut buf = [0u8; 64];
    let mut len = 0usize;
    while len < buf.len() {
        let ch = unsafe { rd::<u8>(ptr + len)? };
        if ch == 0 {
            break;
        }
        buf[len] = ch;
        len += 1;
    }
    std::str::from_utf8(&buf[..len]).ok().map(str::to_owned)
}

/// Scans all `crSkeletonData` parts (`part0` + attached `part1+` clothing/accessory drawables)
/// to find:
/// 1. `other_root_children`: any non-tracked bone (`part0` or `part1+`, e.g. `Watch_Root`, `PH_*`,
///    `IK_*`, or root-parented accessory/strap bones) whose `parent_idx <= 0` (`SKEL_ROOT` or
///    entity root), so they inherit `SKEL_ROOT`'s pose motion instead of floating at standing height.
/// 2. `part1_body_bones`: any non-facial `part1+` clothing/accessory/necklace bone parented under
///    the body (not descending from `SKEL_Head`) so stale standing SecMo/Cloth local offsets are
///    reset cleanly to bind pose relative to their posed body parent.
fn resolve_accessory_bones(
    skel: usize,
    resolved: &[ResolvedBone],
) -> (Vec<RootChildBone>, Vec<HelperBoneDef>, Vec<String>, Vec<String>) {
    let mut other_root_children = Vec::new();
    let mut part1_body_bones = Vec::new();
    let mut root_child_names = Vec::new();
    let mut part1_names = Vec::new();

    let num_parts = unsafe { rd::<i32>(skel + 0x14) }.unwrap_or(0).clamp(0, 16) as usize;
    let part0_count = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let total_bones = unsafe { rd::<i32>(skel + 0x1D4) }.unwrap_or(0);
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) {
        unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0)
    } else {
        0
    };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);
    let head_idx = bone_index_from_tag(skel, SKEL_HEAD_TAG).unwrap_or(-1);
    let pelvis_idx = bone_index_from_tag(skel, joaat32("SKEL_Pelvis")).unwrap_or(-1);
    let spine_root_idx = bone_index_from_tag(skel, joaat32("SKEL_Spine_Root")).unwrap_or(-1);

    let mut cum_idx = 0i32;
    for p in 0..num_parts {
        let sd = unsafe { rd::<usize>(skel + 0x18 + p * 8) }.unwrap_or(0);
        if !is_valid_ptr(sd) {
            break;
        }
        let cnt = unsafe { rd::<u16>(sd + 0x6C) }.unwrap_or(0) as i32;
        let bones_ptr = unsafe { rd::<usize>(sd + 0x28) }.unwrap_or(0);
        if cnt > 0 && is_valid_ptr(bones_ptr) {
            for k in 0..cnt {
                let bone_idx = cum_idx + k;
                if bone_idx < 0 || bone_idx >= total_bones {
                    break;
                }
                if bone_idx == 0
                    || bone_idx == pelvis_idx
                    || bone_idx == spine_root_idx
                    || resolved.iter().any(|r| r.bone_idx == bone_idx)
                {
                    continue;
                }
                let parent_idx =
                    unsafe { get_bone_parent(bone_idx, part0_count, part0_parents, extra_parents) };
                let rec = bones_ptr + (k as usize) * 0x50;
                let q_r = unsafe { rd::<[f32; 4]>(rec) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let t_r = unsafe { rd::<[f32; 3]>(rec + 0x10) }.unwrap_or([0.0; 3]);
                let q_def = Quat::new(q_r[0], q_r[1], q_r[2], q_r[3]).normalize();
                let t_def = Vec3::new(t_r[0], t_r[1], t_r[2]);
                let name = read_cstr_name(unsafe { rd::<usize>(rec + 0x30) }.unwrap_or(0));

                if parent_idx <= 0 {
                    other_root_children.push(RootChildBone {
                        bone_idx,
                        parent_is_skel_root: parent_idx == 0,
                        q_def,
                        t_def,
                    });
                    if root_child_names.len() < 16 {
                        root_child_names.push(format!(
                            "{}(idx={bone_idx},p={parent_idx},part={p})",
                            name.as_deref().unwrap_or("?")
                        ));
                    }
                    continue;
                }

                if p >= 1 {
                    // Preserve all facial/eye/lip/jaw/hair bones descending from SKEL_Head.
                    let mut under_head = false;
                    let mut cur = parent_idx;
                    for _ in 0..32 {
                        if cur < 0 || cur >= total_bones {
                            break;
                        }
                        if cur == head_idx {
                            under_head = true;
                            break;
                        }
                        cur = unsafe { get_bone_parent(cur, part0_count, part0_parents, extra_parents) };
                    }
                    if !under_head {
                        part1_body_bones.push(HelperBoneDef { bone_idx, q_def, t_def });
                        if part1_names.len() < 16 {
                            part1_names.push(format!(
                                "{}(idx={bone_idx},p={parent_idx})",
                                name.as_deref().unwrap_or("?")
                            ));
                        }
                    }
                }
            }
        }
        cum_idx += cnt;
    }

    (other_root_children, part1_body_bones, root_child_names, part1_names)
}

fn resolve_tracks(skel: usize, clip: &ActorClip) -> Vec<ResolvedBone> {
    let mut out = Vec::with_capacity(clip.tracks.len());
    for (ti, tr) in clip.tracks.iter().enumerate() {
        if let Some(bone_idx) = bone_index_from_tag(skel, tr.bone_hash) {
            let (q_def, t_def) = read_bone_default(skel, bone_idx);
            out.push(ResolvedBone {
                track_idx: ti,
                bone_idx,
                bone_hash: tr.bone_hash,
                q_def,
                t_def,
            });
        }
    }
    out
}

pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Computes automatic vertical floor-clearance lift (in meters) for lying solo `.panim` poses,
/// matching `mods/intimacy/src/skeleton.rs::compute_stage_floor_lift_z`.
/// Keeps lying backs/butts/heads resting cleanly on top of floors instead of clipping underground,
/// while leaving standing, seated, and kneeling poses (`>= -0.76 m`) at `0.0 m` lift.
fn compute_solo_floor_lift_z(clip: &ActorClip) -> f32 {
    const FLOOR_CLEARANCE_THRESHOLD_Z: f32 = -0.76;
    const MAX_FLOOR_LIFT_Z: f32 = 0.24;
    let h_root = joaat32("SKEL_ROOT");
    let mut lowest_z = 0.0f32;
    let mut found_any = false;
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
    if found_any && lowest_z < FLOOR_CLEARANCE_THRESHOLD_Z {
        (FLOOR_CLEARANCE_THRESHOLD_Z - lowest_z).clamp(0.0, MAX_FLOOR_LIFT_Z)
    } else {
        0.0
    }
}

pub fn start_pose(ped: usize, anchor: Vec3, anchor_yaw: f32, pose: &SoloPanimPose, crossfade: bool) -> bool {
    if !anchor.x.is_finite() || !anchor.y.is_finite() || !anchor.z.is_finite() || !anchor_yaw.is_finite() {
        return false;
    }
    let Some(skel) = entity_skeleton(ped) else {
        return false;
    };
    let Ok(mut st) = STATE.lock() else {
        return false;
    };

    let resolved = resolve_tracks(skel, &pose.actor);
    if resolved.is_empty() {
        return false;
    }

    let new_lift_z = compute_solo_floor_lift_z(&pose.actor);
    if crossfade && st.clip.is_some() && st.skel == skel {
        let sblend = smoothstep(st.blend);
        let cur_off = st
            .clip
            .as_ref()
            .map(|c| st.prev_root_offset.lerp(c.root_offset, sblend))
            .unwrap_or(pose.actor.root_offset);
        let cur_yaw = st
            .clip
            .as_ref()
            .map(|c| st.prev_root_yaw + (c.root_yaw - st.prev_root_yaw) * sblend)
            .unwrap_or(pose.actor.root_yaw);
        let cur_lift = st.prev_stage_lift_z + (st.stage_lift_z - st.prev_stage_lift_z) * sblend;
        st.prev_clip = st.clip.take();
        st.prev_resolved = std::mem::take(&mut st.resolved);
        st.prev_time_secs = st.time_secs;
        st.prev_root_offset = cur_off;
        st.prev_root_yaw = cur_yaw;
        st.prev_stage_lift_z = cur_lift;
        st.stage_lift_z = new_lift_z;
        st.blend = 0.0;
    } else {
        st.anchor = anchor;
        st.anchor_yaw = anchor_yaw;
        st.prev_clip = None;
        st.prev_resolved.clear();
        st.prev_root_offset = pose.actor.root_offset;
        st.prev_root_yaw = pose.actor.root_yaw;
        st.prev_stage_lift_z = new_lift_z;
        st.stage_lift_z = new_lift_z;
        st.blend = 1.0;
        st.jiggle.reset();
    }

    st.ped = ped;
    st.skel = skel;
    st.fps = pose.fps;
    st.frame_count = pose.frame_count.max(1);
    st.looping = pose.looping;
    st.time_secs = 0.0;
    st.clip = Some(pose.actor.clone());
    let (other_root_children, part1_body_bones, root_names, part1_names) =
        resolve_accessory_bones(skel, &resolved);
    if !crossfade {
        sdk::log(&format!(
            "lucia_emotes[panim]: accessory scan root_children={} [{}] part1_body={} [{}]",
            other_root_children.len(),
            root_names.join(", "),
            part1_body_bones.len(),
            part1_names.join(", ")
        ));
    }
    st.other_root_children = other_root_children;
    st.part1_body_bones = part1_body_bones;
    st.resolved = resolved;
    st.reset_helpers = HELPER_RESET_BONES
        .iter()
        .filter_map(|name| resolve_helper_by_tag(skel, joaat32(name)))
        .collect();

    let resolve_breast = |bm: u32, full: u32, mid: u32| -> Option<BreastSideRig> {
        Some(BreastSideRig {
            bm_idx: bone_index_from_tag(skel, bm)?,
            full: resolve_helper_by_tag(skel, full)?,
            mid: resolve_helper_by_tag(skel, mid)?,
        })
    };
    st.breast_rig = [
        resolve_breast(BM_L_BREAST_TAG, SEC_L_FULL_BREAST_TAG, SEC_L_MID_BREAST_TAG),
        resolve_breast(BM_R_BREAST_TAG, SEC_R_FULL_BREAST_TAG, SEC_R_MID_BREAST_TAG),
    ];
    st.butt_parent_idx = bone_index_from_tag(skel, BM_PELVIS_REAR_TAG)
        .or_else(|| bone_index_from_tag(skel, joaat32("SKEL_Pelvis")))
        .unwrap_or(-1);
    st.butt_bones = [
        resolve_helper_by_tag(skel, BM_L_BUTT_TAG),
        resolve_helper_by_tag(skel, MH_L_BUTT_TAG),
        resolve_helper_by_tag(skel, BM_R_BUTT_TAG),
        resolve_helper_by_tag(skel, MH_R_BUTT_TAG),
    ];

    if !crossfade {
        clear_groom_tables();
    }
    let head_idx = bone_index_from_tag(skel, SKEL_HEAD_TAG).unwrap_or(-1);
    TARGET_PED.store(ped, Ordering::Release);
    TARGET_SKEL.store(skel, Ordering::Release);
    TARGET_HEAD_IDX.store(head_idx, Ordering::Release);
    BLEND_ACTIVE.store(crossfade && st.blend < 1.0, Ordering::Release);
    ACTIVE.store(true, Ordering::Release);
    true
}

pub fn stop() {
    ACTIVE.store(false, Ordering::Release);
    arm_post_exit_groom_resets();
    BLEND_ACTIVE.store(false, Ordering::Release);
    TARGET_PED.store(0, Ordering::Release);
    TARGET_SKEL.store(0, Ordering::Release);
    TARGET_HEAD_IDX.store(-1, Ordering::Release);
    if let Ok(mut st) = STATE.lock() {
        st.ped = 0;
        st.skel = 0;
        st.clip = None;
        st.prev_clip = None;
        st.resolved.clear();
        st.prev_resolved.clear();
        st.other_root_children.clear();
        st.part1_body_bones.clear();
        st.prev_root_yaw = 0.0;
        st.prev_stage_lift_z = 0.0;
        st.stage_lift_z = 0.0;
        st.jiggle.reset();
    }
}

pub fn advance_clock(dt_secs: f32) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let dt = dt_secs.clamp(0.001, 0.05);
    if let Ok(mut st) = STATE.lock() {
        st.time_secs += dt;
        st.last_dt = dt;
        st.sim_frame = st.sim_frame.wrapping_add(1);
        if st.blend < 1.0 {
            st.blend = (st.blend + dt / 0.35).min(1.0);
            if st.blend >= 1.0 {
                BLEND_ACTIVE.store(false, Ordering::Release);
            }
        }
    }
}

fn frame_cursor(time_secs: f32, fps: f32, frame_count: u32, looping: bool) -> (usize, usize, f32) {
    let fc = frame_count.max(1) as usize;
    if fc == 1 || fps <= 0.0 {
        return (0, 0, 0.0);
    }
    let max_f = (fc - 1) as f32;
    let f = if looping {
        (time_secs * fps).rem_euclid(fc as f32)
    } else {
        (time_secs * fps).clamp(0.0, max_f)
    };
    let f0 = (f.floor() as usize) % fc;
    let f1 = if looping { (f0 + 1) % fc } else { (f0 + 1).min(fc - 1) };
    (f0, f1, f - f.floor())
}

unsafe fn anchor_ped_matrix(ped: usize, skel: usize, world_pos: Vec3, world_yaw: f32) {
    if !is_ped_live(ped)
        || !world_pos.x.is_finite()
        || !world_pos.y.is_finite()
        || !world_pos.z.is_finite()
        || !world_yaw.is_finite()
    {
        return;
    }
    let (s, c) = world_yaw.sin_cos();
    // RAGE Z-up: forward = (-sin(yaw), cos(yaw), 0), right = (cos(yaw), sin(yaw), 0), up = (0, 0, 1)
    let right = [c, s, 0.0, 0.0f32];
    let fwd = [-s, c, 0.0, 0.0f32];
    let up = [0.0, 0.0, 1.0, 0.0f32];
    let pos_packed = pack_world_pos(world_pos);
    unsafe {
        std::ptr::write_unaligned((ped + ENT_RIGHT_OFF) as *mut [f32; 4], right);
        std::ptr::write_unaligned((ped + ENT_FWD_OFF) as *mut [f32; 4], fwd);
        std::ptr::write_unaligned((ped + ENT_UP_OFF) as *mut [f32; 4], up);
        std::ptr::write_unaligned((ped + ENT_POS_OFF) as *mut [u32; 4], pos_packed);
        if let Some(pm) = rd::<usize>(skel + 0x08).filter(|&p| is_valid_ptr(p) && p != ped + ENT_RIGHT_OFF) {
            std::ptr::write_unaligned(pm as *mut [f32; 4], right);
            std::ptr::write_unaligned((pm + 0x10) as *mut [f32; 4], fwd);
            std::ptr::write_unaligned((pm + 0x20) as *mut [f32; 4], up);
            std::ptr::write_unaligned((pm + 0x30) as *mut [u32; 4], pos_packed);
        }
    }
}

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

unsafe fn rebuild_object_matrices_range(skel: usize, start_bone: i32, end_bone: i32) {
    let (Some(pose_buf), Some(part0_count), Some(total_bones), Some(active_slots)) = (
        unsafe { rd::<usize>(skel) },
        unsafe { rd::<i32>(skel + 0x1D0) },
        unsafe { rd::<i32>(skel + 0x1D4) },
        unsafe { rd::<i32>(skel + 0x1D8) },
    ) else {
        return;
    };
    if !is_valid_ptr(pose_buf) || total_bones <= 0 || active_slots <= 0 {
        return;
    }
    let start = start_bone.clamp(0, total_bones);
    let end = end_bone.clamp(start, total_bones);
    if start >= end {
        return;
    }
    let sd0 = unsafe { rd::<usize>(skel + 0x18) }.unwrap_or(0);
    let part0_parents = if is_valid_ptr(sd0) {
        unsafe { rd::<usize>(sd0 + 0x40) }.unwrap_or(0)
    } else {
        0
    };
    let extra_parents = unsafe { rd::<usize>(skel + 0x198) }.unwrap_or(0);

    let n = active_slots as usize;
    let root_obj_ptr = pose_buf + n * 0x30;
    let obj_base = root_obj_ptr + 0x30;
    let remap_base = pose_buf + n * 0x60 + 0x30;

    let b = base();
    let compute_unremapped: Option<unsafe extern "win64" fn(usize, *mut [f32; 12], i32)> = if b != 0 {
        Some(unsafe { std::mem::transmute(b + RVA_COMPUTE_BONE_OBJ) })
    } else {
        None
    };

    #[repr(C, align(16))]
    struct Aligned12([f32; 12]);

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
            (
                Quat::new(p0[0], p0[1], p0[2], p0[3]),
                Vec3::new(p1[0], p1[1], p1[2]),
                Vec3::new(p2[0], p2[1], p2[2]),
            )
        } else {
            let pslot = unsafe { rd::<i16>(remap_base + (parent_idx as usize) * 2) }.unwrap_or(-1);
            if pslot >= 0 && (pslot as i32) < active_slots {
                let pp = obj_base + (pslot as usize) * 0x30;
                let p0 = unsafe { rd::<[f32; 4]>(pp) }.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let p1 = unsafe { rd::<[f32; 4]>(pp + 0x10) }.unwrap_or([0.0; 4]);
                let p2 = unsafe { rd::<[f32; 4]>(pp + 0x20) }.unwrap_or([1.0, 1.0, 1.0, 0.0]);
                (
                    Quat::new(p0[0], p0[1], p0[2], p0[3]),
                    Vec3::new(p1[0], p1[1], p1[2]),
                    Vec3::new(p2[0], p2[1], p2[2]),
                )
            } else if let Some(f) = compute_unremapped {
                let mut tmp = Aligned12([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
                unsafe { f(skel, &mut tmp.0, parent_idx) };
                (
                    Quat::new(tmp.0[0], tmp.0[1], tmp.0[2], tmp.0[3]),
                    Vec3::new(tmp.0[4], tmp.0[5], tmp.0[6]),
                    Vec3::new(tmp.0[8], tmp.0[9], tmp.0[10]),
                )
            } else {
                (Quat::IDENTITY, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0))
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
}

unsafe fn apply_jiggle_physics(skel: usize, st: &mut SoloState) {
    let strength = config::panim_jiggle_strength() as f32 * 0.01;
    if strength <= 0.0 {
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
    let dt = st.last_dt.clamp(0.004, 0.05);
    let step_now = st.jiggle.last_frame != st.sim_frame;
    if step_now {
        st.jiggle.last_frame = st.sim_frame;
    }

    let read_obj = |bidx: i32| -> Option<(Quat, Vec3)> {
        if bidx < 0 || bidx >= total_bones {
            return None;
        }
        let slot = unsafe { rd::<i16>(remap_base + (bidx as usize) * 2) }?;
        if slot < 0 || (slot as i32) >= active_slots {
            return None;
        }
        let p = obj_base + (slot as usize) * 0x30;
        let q = unsafe { rd::<[f32; 4]>(p)? };
        let t = unsafe { rd::<[f32; 3]>(p + 0x10)? };
        Some((Quat::new(q[0], q[1], q[2], q[3]).normalize(), Vec3::new(t[0], t[1], t[2])))
    };

    let write_local_rot_trans = |def: HelperBoneDef, dq: Quat, dt_loc: Vec3| {
        if def.bone_idx < 0 || def.bone_idx >= total_bones {
            return;
        }
        let slot = unsafe { rd::<i16>(remap_base + (def.bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            return;
        }
        let dst = pose_buf + (slot as usize) * 0x30;
        let q_new = def.q_def.mul(dq).normalize();
        let t_new = def.t_def.add(dt_loc);
        let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [q_new.x, q_new.y, q_new.z, q_new.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_new.x, t_new.y, t_new.z, t_w]);
        }
    };

    let world_g = Vec3::new(0.0, 0.0, -9.81);
    let rest_g_chest = Vec3::new(-9.81, 0.0, 0.0);
    let axis_x = Vec3::new(1.0, 0.0, 0.0);
    let axis_z = Vec3::new(0.0, 0.0, 1.0);

    // 1) Breast coupled spring-damper physics (`SEC_L/R_Full_Breast` & `SEC_L/R_Mid_Breast`)
    for side in 0..2 {
        let Some(rig) = st.breast_rig[side] else { continue };
        let Some((bm_q, bm_t)) = read_obj(rig.bm_idx) else { continue };
        if !st.jiggle.initialized {
            st.jiggle.prev_chest_pos[side] = bm_t;
            continue;
        }
        let (x_full, x_mid) = if step_now {
            let vel = bm_t.sub(st.jiggle.prev_chest_pos[side]).scale(1.0 / dt);
            let acc_obj = vel.sub(st.jiggle.prev_chest_vel[side]).scale(1.0 / dt);
            st.jiggle.prev_chest_pos[side] = bm_t;
            st.jiggle.prev_chest_vel[side] = vel;
            let acc_loc = bm_q.conj().rotate_vec(acc_obj);
            let g_delta = bm_q.conj().rotate_vec(world_g).sub(rest_g_chest);
            let drive = g_delta.scale(0.32).sub(acc_loc.scale(0.85));
            let om = if side == 0 { 14.5 } else { 15.3 };
            let xf = st.jiggle.breast_full[side].step(drive, dt, om, 0.23, 0.032);
            let xm = st.jiggle.breast_mid[side].step(drive.scale(1.25), dt, om + 4.0, 0.20, 0.022);
            (xf, xm)
        } else {
            (st.jiggle.breast_full[side].x, st.jiggle.breast_mid[side].x)
        };
        let x_full = x_full.scale(strength);
        let x_mid = x_mid.scale(strength);
        let dq_full = Quat::from_axis_angle(axis_z, (x_full.x * 8.5).clamp(-0.32 * strength, 0.32 * strength))
            .mul(Quat::from_axis_angle(axis_x, (x_full.z * 7.0).clamp(-0.24 * strength, 0.24 * strength)));
        let dq_mid = Quat::from_axis_angle(axis_z, (x_mid.x * 7.0).clamp(-0.25 * strength, 0.25 * strength));
        write_local_rot_trans(rig.full, dq_full, x_full.scale(0.45));
        write_local_rot_trans(rig.mid, dq_mid, x_mid.scale(0.35));
    }

    // 2) Buttock spring-damper physics (`BM/MH_L/R_Butt`)
    if let Some((pq, pt)) = read_obj(st.butt_parent_idx) {
        if !st.jiggle.initialized {
            st.jiggle.prev_pelvis_pos = pt;
        } else {
            let (bl, br) = if step_now {
                let vel = pt.sub(st.jiggle.prev_pelvis_pos).scale(1.0 / dt);
                let acc_obj = vel.sub(st.jiggle.prev_pelvis_vel).scale(1.0 / dt);
                st.jiggle.prev_pelvis_pos = pt;
                st.jiggle.prev_pelvis_vel = vel;
                let acc_loc = pq.conj().rotate_vec(acc_obj);
                let drive = acc_loc.scale(-0.70);
                let xl = st.jiggle.butt_spring[0].step(drive, dt, 16.0, 0.25, 0.026);
                let xr = st.jiggle.butt_spring[1].step(drive, dt, 16.8, 0.24, 0.026);
                (xl, xr)
            } else {
                (st.jiggle.butt_spring[0].x, st.jiggle.butt_spring[1].x)
            };
            let bl = bl.scale(strength);
            let br = br.scale(strength);
            let side_x = [bl, bl, br, br];
            for (i, b_opt) in st.butt_bones.iter().enumerate() {
                let Some(def) = *b_opt else { continue };
                let x = side_x[i];
                let dq = Quat::from_axis_angle(axis_z, (x.x * 5.0).clamp(-0.18 * strength, 0.18 * strength));
                write_local_rot_trans(def, dq, x.scale(0.50));
            }
        }
    }

    st.jiggle.initialized = true;
}

unsafe fn apply_solo_pose(skel: usize, st: &mut SoloState) {
    let Some(clip) = st.clip.as_ref() else {
        return;
    };
    if st.skel != skel || !is_ped_live(st.ped) {
        return;
    }

    let sblend = smoothstep(st.blend);
    let interp_off = st.prev_root_offset.lerp(clip.root_offset, sblend);
    let interp_yaw = st.prev_root_yaw + (clip.root_yaw - st.prev_root_yaw) * sblend;
    let lift_z = st.prev_stage_lift_z + (st.stage_lift_z - st.prev_stage_lift_z) * sblend;
    let world_pos = st
        .anchor
        .add(Vec3::new(0.0, 0.0, lift_z))
        .add(interp_off.rotate_z(st.anchor_yaw));
    let world_yaw = st.anchor_yaw + interp_yaw;
    unsafe { anchor_ped_matrix(st.ped, skel, world_pos, world_yaw) };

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

    let sample_bone = |rb: &ResolvedBone| -> (Option<Quat>, Option<Vec3>) {
        let (mut q, mut t) = clip.tracks[rb.track_idx].sample(f0, f1, alpha);
        if sblend < 0.999 {
            if let Some(prev) = st.prev_clip.as_ref() {
                if let Some(prb) = st.prev_resolved.iter().find(|p| p.bone_idx == rb.bone_idx) {
                    let pfc = prev.tracks[prb.track_idx].rot.as_ref().map_or(1, |v| v.len() as u32);
                    let (pf0, pf1, pa) = frame_cursor(st.prev_time_secs, st.fps, pfc, true);
                    let (pq, pt) = prev.tracks[prb.track_idx].sample(pf0, pf1, pa);
                    if let (Some(a), Some(b)) = (pq, q) {
                        q = Some(a.slerp(b, sblend));
                    }
                    if let (Some(a), Some(b)) = (pt, t) {
                        t = Some(a.lerp(b, sblend));
                    }
                }
            }
        }
        (q, t)
    };

    let h_root = joaat32("SKEL_ROOT");
    let h_pelvis = joaat32("SKEL_Pelvis");
    let h_spine_root = joaat32("SKEL_Spine_Root");

    let mut root_q_rel = Quat::IDENTITY;
    let mut root_t_rel = Vec3::ZERO;
    let mut root_q_def = Quat::IDENTITY;
    let mut root_t_def = Vec3::ZERO;
    let mut root_q_anim = Quat::IDENTITY;
    let mut root_t_anim = Vec3::ZERO;
    if let Some(root_rb) = st.resolved.iter().find(|r| r.bone_hash == h_root) {
        let (rq, rt) = sample_bone(root_rb);
        root_q_anim = rq.unwrap_or(root_rb.q_def).normalize();
        root_t_anim = rt.unwrap_or(root_rb.t_def);
        root_q_def = root_rb.q_def.normalize();
        root_t_def = root_rb.t_def;
        let q_def_inv = root_q_def.conj();
        root_q_rel = q_def_inv.mul(root_q_anim).normalize();
        root_t_rel = q_def_inv.rotate_vec(root_t_anim.sub(root_t_def));
    }
    let root_dq_obj = root_q_anim.mul(root_q_def.conj()).normalize();

    // Write local rotation + translation while PRESERVING existing live bone scale (`dst + 0x20`)
    // so VI CBBE (`vi_body.dll`) body morphs remain 100% intact!
    for rb in &st.resolved {
        if rb.bone_idx < 0 || rb.bone_idx >= total_bones {
            continue;
        }
        let slot = unsafe { rd::<i16>(remap_base + (rb.bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            continue;
        }
        let (q_final, t_final) = if rb.bone_hash == h_root {
            (rb.q_def.normalize(), rb.t_def)
        } else {
            let (q_tgt, t_tgt) = sample_bone(rb);
            let q_base = q_tgt.unwrap_or(rb.q_def).normalize();
            let t_base = t_tgt.unwrap_or(rb.t_def);
            if rb.bone_hash == h_pelvis || rb.bone_hash == h_spine_root {
                (root_q_rel.mul(q_base).normalize(), root_t_rel.add(root_q_rel.rotate_vec(t_base)))
            } else {
                (q_base, t_base)
            }
        };
        let dst = pose_buf + (slot as usize) * 0x30;
        let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [q_final.x, q_final.y, q_final.z, q_final.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_final.x, t_final.y, t_final.z, t_w]);
        }
    }

    // Move all other direct children of SKEL_ROOT / entity root (`Watch_Root`, `PH_*`, `IK_*`,
    // root-parented accessory bones) with `SKEL_ROOT`'s pose delta so nothing stays floating at standing height.
    for &rc in &st.other_root_children {
        if rc.bone_idx < 0 || rc.bone_idx >= total_bones {
            continue;
        }
        let slot = unsafe { rd::<i16>(remap_base + (rc.bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            continue;
        }
        let (q_new, t_new) = if rc.parent_is_skel_root {
            (
                root_q_rel.mul(rc.q_def).normalize(),
                root_t_rel.add(root_q_rel.rotate_vec(rc.t_def)),
            )
        } else {
            (
                root_dq_obj.mul(rc.q_def).normalize(),
                root_t_anim.add(root_dq_obj.rotate_vec(rc.t_def.sub(root_t_def))),
            )
        };
        let dst = pose_buf + (slot as usize) * 0x30;
        let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [q_new.x, q_new.y, q_new.z, q_new.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [t_new.x, t_new.y, t_new.z, t_w]);
        }
    }

    // Reset non-facial `part1+` body clothing/accessory bones (necklaces, chokers, straps, lingerie)
    // back to bind defaults so stale standing SecMo/Cloth offsets never stretch across the body.
    for &h in &st.part1_body_bones {
        if h.bone_idx < 0 || h.bone_idx >= total_bones {
            continue;
        }
        let slot = unsafe { rd::<i16>(remap_base + (h.bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            continue;
        }
        let dst = pose_buf + (slot as usize) * 0x30;
        let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [h.q_def.x, h.q_def.y, h.q_def.z, h.q_def.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [h.t_def.x, h.t_def.y, h.t_def.z, t_w]);
        }
    }

    for &h in &st.reset_helpers {
        if h.bone_idx < 0 || h.bone_idx >= total_bones {
            continue;
        }
        let slot = unsafe { rd::<i16>(remap_base + (h.bone_idx as usize) * 2) }.unwrap_or(-1);
        if slot < 0 || (slot as i32) >= active_slots {
            continue;
        }
        let dst = pose_buf + (slot as usize) * 0x30;
        let t_w = unsafe { rd::<f32>(dst + 0x1C) }.unwrap_or(0.0);
        unsafe {
            std::ptr::write_unaligned(dst as *mut [f32; 4], [h.q_def.x, h.q_def.y, h.q_def.z, h.q_def.w]);
            std::ptr::write_unaligned((dst + 0x10) as *mut [f32; 4], [h.t_def.x, h.t_def.y, h.t_def.z, t_w]);
        }
    }

    let part0 = unsafe { rd::<i32>(skel + 0x1D0) }.unwrap_or(0);
    let split = part0.clamp(0, total_bones);
    unsafe {
        rebuild_object_matrices_range(skel, 0, split);
        apply_jiggle_physics(skel, st);
        rebuild_object_matrices_range(skel, 0, total_bones);
    }
}

extern "win64" fn hook_pose_update(skel: usize, frame_data: usize, map: usize) {
    let orig: extern "win64" fn(usize, usize, usize) =
        unsafe { std::mem::transmute(ORIG_POSE_UPDATE.load(Ordering::Acquire)) };
    orig(skel, frame_data, map);

    if ACTIVE.load(Ordering::Acquire) && skel != 0 && skel == TARGET_SKEL.load(Ordering::Relaxed) {
        if let Ok(mut st) = STATE.lock() {
            unsafe { apply_solo_pose(skel, &mut st) };
        }
    }
}

extern "win64" fn hook_skel_update(skel: usize) {
    if ACTIVE.load(Ordering::Acquire) && skel != 0 && skel == TARGET_SKEL.load(Ordering::Relaxed) {
        if let Ok(mut st) = STATE.lock() {
            unsafe { apply_solo_pose(skel, &mut st) };
            return;
        }
    }
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_SKEL_UPDATE.load(Ordering::Acquire)) };
    orig(skel);
}

// ============================================================================
// Strand Hair (`smhGroomInstance`) & Secondary Motion (`SecMo`) Protection
// Verified against `mods/intimacy/src/skeleton.rs` & `mandy_sink.rs` (1.0.2.1).
// ============================================================================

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
        let Some(slot) = (unsafe { rd::<i16>(remap_base + bone_idx * 2) }) else {
            continue;
        };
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
    any.then_some((mn, mx))
}

/// Detour of `smhGroomInstance::UpdateBBox(groom, out_bbox, skel, lod, expand)` (`0x144EDDD90`).
/// Keeps Lucia's strand-hair quantization AABB (`groom[+0x60..+0x6B]` + `*out_bbox`) centered on
/// her posed `SKEL_Head` / core body during kneeling and lying `.panim` poses so `smh_pose` never
/// clamps hair strands flat onto a stale standing box.
extern "win64" fn hook_update_groom_bbox(
    groom: usize,
    out_bbox: *mut [f32; 8],
    skel: usize,
    lod: u32,
    expand: u8,
) {
    let orig_addr = ORIG_SMH_UPDATE_BBOX.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "win64" fn(usize, *mut [f32; 8], usize, u32, u8) =
            unsafe { std::mem::transmute(orig_addr) };
        orig(groom, out_bbox, skel, lod, expand);
    }

    if !ACTIVE.load(Ordering::Acquire)
        || !is_valid_ptr(groom)
        || !is_valid_ptr(out_bbox as usize)
        || !is_valid_ptr(skel)
    {
        return;
    }

    let actor_skel = TARGET_SKEL.load(Ordering::Relaxed);
    if !is_valid_ptr(actor_skel) {
        return;
    }
    let mut matched = skel == actor_skel;
    if !matched {
        let ped = TARGET_PED.load(Ordering::Relaxed);
        let skel_parent = unsafe { rd::<usize>(skel + 0x08) }.unwrap_or(0);
        let askel_parent = unsafe { rd::<usize>(actor_skel + 0x08) }.unwrap_or(0);
        let ptr_match = (ped != 0 && skel_parent == ped + ENT_RIGHT_OFF)
            || (askel_parent != 0 && skel_parent == askel_parent);
        let pos_match = if is_valid_ptr(skel_parent) && ped != 0 {
            match (
                unsafe { rd::<[u32; 4]>(skel_parent + 0x30) }.map(unpack_world_pos),
                unsafe { rd::<[u32; 4]>(ped + ENT_POS_OFF) }.map(unpack_world_pos),
            ) {
                (Some(a), Some(b)) => a.sub(b).len_sq() < 0.0625,
                _ => false,
            }
        } else {
            false
        };
        matched = ptr_match || pos_match;
    }
    if !matched {
        return;
    }

    track_active_groom(groom);

    let orig_box = unsafe { out_bbox.read_unaligned() };
    let head_idx = TARGET_HEAD_IDX.load(Ordering::Relaxed);
    let head_t = unsafe { read_bone_obj_translation(actor_skel, head_idx) };

    let r14 = unsafe { rd::<usize>(groom + 0x158) }.unwrap_or(0);
    let asset = if is_valid_ptr(r14) {
        unsafe { rd::<usize>(r14) }.unwrap_or(0)
    } else {
        let lod_sel = (unsafe { rd::<u8>(groom + 0x213) }.unwrap_or(0) & 3) as usize;
        unsafe { rd::<usize>(groom + 0x168 + lod_sel * 8) }.unwrap_or(0)
    };
    let part_class = if is_valid_ptr(asset) {
        unsafe { rd::<u32>(asset + 0xCC) }.unwrap_or(0)
    } else {
        0
    };
    let tags = if is_valid_ptr(asset) {
        unsafe { rd::<[u32; 4]>(asset + 0xB8) }.unwrap_or([0; 4])
    } else {
        [0; 4]
    };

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
        let compute_fn: unsafe extern "win64" fn(*mut [f32; 8], usize, usize, usize, *mut f32, u8) =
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
        let pack_fn: unsafe extern "win64" fn(usize, *const [f32; 4], *const [f32; 4]) =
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
}

/// Detour of `smhGroomInstance::BuildSimDispatch(groom, out_dispatch)` (`0x1451FC540`).
/// Routes Lucia's strand hair natively through Rockstar's pure skinned `smh_pose` path while a
/// solo `.panim` pose is active, and issues a one-shot sim reset on exit so full GPU `smh_sim`
/// resumes cleanly without stretched/exploding hair strands.
extern "win64" fn hook_smh_build_sim_dispatch(groom: usize, out_dispatch: *mut u8) {
    let orig_addr = ORIG_SMH_BUILD_SIM_DISPATCH.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "win64" fn(usize, *mut u8) = unsafe { std::mem::transmute(orig_addr) };
        orig(groom, out_dispatch);
    }
    if !is_valid_ptr(groom) || !is_valid_ptr(out_dispatch as usize) {
        return;
    }
    if ACTIVE.load(Ordering::Acquire) {
        if is_active_groom(groom) {
            unsafe {
                let e8 = out_dispatch.add(0xE8).read();
                let ea = out_dispatch.add(0xEA).read();
                out_dispatch.add(0xE8).write(e8 & !0x02);
                out_dispatch.add(0xEA).write(ea & !0x40);
                let p_ab = (groom as *mut u8).add(0xAB);
                if p_ab.read() != 0 {
                    p_ab.write(0);
                }
            }
        }
    } else if take_reset_groom(groom) {
        unsafe {
            let f_ea = out_dispatch.add(0xEA).read();
            out_dispatch.add(0xEA).write(f_ea & !0x40);
        }
    }
}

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
    let target = TARGET_PED.load(Ordering::Relaxed);
    (target != 0 && ent == target).then_some(comp)
}

extern "win64" fn hook_secmo_sync_node_flags(ctx: usize, node: usize) {
    let orig_addr = ORIG_SECMO_SYNC_NODE_FLAGS.load(Ordering::Acquire);
    if orig_addr == 0 {
        return;
    }
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(orig_addr) };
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
    } else {
        orig(ctx, node);
    }
}

extern "win64" fn hook_secmo_init_node_flags(ctx: usize, node: usize) {
    let orig_addr = ORIG_SECMO_INIT_NODE_FLAGS.load(Ordering::Acquire);
    if orig_addr == 0 {
        return;
    }
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(orig_addr) };
    if let Some(comp) = secmo_active_actor_comp(ctx) {
        unsafe {
            let p_1f0 = (comp + 0x1F0) as *mut u8;
            let orig_1f0 = p_1f0.read();
            p_1f0.write(orig_1f0 & !0x7C);
            orig(ctx, node);
            p_1f0.write(orig_1f0);
        }
    } else {
        orig(ctx, node);
    }
}

unsafe fn clear_stale_secmo_colliders(anim_dir: usize) {
    let b = base();
    if b == 0 || !is_valid_ptr(anim_dir) {
        return;
    }
    let Some(comp_type) = (unsafe { rd::<u8>(b + RVA_SECMO_COMP_TYPE) }) else {
        return;
    };
    if comp_type >= 22 {
        return;
    }
    let slot_base = (comp_type as usize) * 6;
    let mut slot: u8 = 0x1E;
    for k in 0..6 {
        let s = unsafe { rd::<u8>(anim_dir + 0x18 + slot_base + k) }.unwrap_or(0x1E);
        if s < 0x1E {
            slot = s;
            break;
        }
    }
    if slot >= 0x1E {
        return;
    }
    let secmo = unsafe { rd::<usize>(anim_dir + 0xA0 + (slot as usize) * 8) }.unwrap_or(0);
    if !is_valid_ptr(secmo) {
        return;
    }
    let prev_cnt = unsafe { rd::<u32>(secmo + 0xC4) }.unwrap_or(0);
    if prev_cnt != 0 {
        unsafe { ((secmo + 0xC4) as *mut u32).write_unaligned(0) };
    }
}

extern "win64" fn hook_anim_dir_update_motion(anim_dir: usize, dt: f32, arg2: usize) {
    let is_target = ACTIVE.load(Ordering::Acquire)
        && is_valid_ptr(anim_dir)
        && {
            let ent = unsafe { rd::<usize>(anim_dir) }.unwrap_or(0);
            let target = TARGET_PED.load(Ordering::Relaxed);
            target != 0 && ent == target
        };
    let orig_addr = ORIG_ANIM_DIR_UPDATE_MOTION.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "win64" fn(usize, f32, usize) = unsafe { std::mem::transmute(orig_addr) };
        orig(anim_dir, dt, arg2);
    }
    // Keep Stage-4 `SyncNodeFlags` running (so `crmtNodeCloth` / `crmtNodeSecondaryMotion` switch
    // natively into pure skinned mode), then clear stale SecMo body colliders (`[secmo + 0xC4] = 0`).
    if is_target {
        unsafe { clear_stale_secmo_colliders(anim_dir) };
    }
}

pub fn install(b: usize) -> usize {
    let mut placed = 0usize;
    let hooks: &[(&str, usize, &[u8], usize, &AtomicUsize)] = &[
        (
            "crSkeleton::PoseUpdate",
            RVA_CR_SKELETON_POSE_UPDATE,
            ENTRY_CR_SKELETON_POSE_UPDATE,
            hook_pose_update as *const () as usize,
            &ORIG_POSE_UPDATE,
        ),
        (
            "crSkeleton::Update",
            RVA_CR_SKELETON_UPDATE,
            ENTRY_CR_SKELETON_UPDATE,
            hook_skel_update as *const () as usize,
            &ORIG_SKEL_UPDATE,
        ),
        (
            "smhGroom::UpdateBBox",
            RVA_SMH_UPDATE_BBOX,
            ENTRY_SMH_UPDATE_BBOX,
            hook_update_groom_bbox as *const () as usize,
            &ORIG_SMH_UPDATE_BBOX,
        ),
        (
            "smhGroom::BuildSimDispatch",
            RVA_SMH_BUILD_SIM_DISPATCH,
            ENTRY_SMH_BUILD_SIM_DISPATCH,
            hook_smh_build_sim_dispatch as *const () as usize,
            &ORIG_SMH_BUILD_SIM_DISPATCH,
        ),
        (
            "SecMo::SyncNodeFlags",
            RVA_SECMO_SYNC_NODE_FLAGS,
            ENTRY_SECMO_SYNC_NODE_FLAGS,
            hook_secmo_sync_node_flags as *const () as usize,
            &ORIG_SECMO_SYNC_NODE_FLAGS,
        ),
        (
            "SecMo::InitNodeFlags",
            RVA_SECMO_INIT_NODE_FLAGS,
            ENTRY_SECMO_INIT_NODE_FLAGS,
            hook_secmo_init_node_flags as *const () as usize,
            &ORIG_SECMO_INIT_NODE_FLAGS,
        ),
        (
            "AnimDir::UpdateSecMo",
            RVA_ANIM_DIR_UPDATE_MOTION,
            ENTRY_ANIM_DIR_UPDATE_MOTION,
            hook_anim_dir_update_motion as *const () as usize,
            &ORIG_ANIM_DIR_UPDATE_MOTION,
        ),
    ];
    for &(name, rva, entry, hook, orig) in hooks {
        match unsafe { detour::detour_or_chain(b + rva, entry, &[], hook, orig) } {
            Ok(mode) => {
                placed += 1;
                sdk::log(&format!("lucia_emotes[panim]: hooked {name} ({mode})"));
            }
            Err(e) => sdk::log(&format!("lucia_emotes[panim]: FAILED {name}: {e}")),
        }
    }
    placed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::BoneTrack;

    #[test]
    fn floor_lift_only_lifts_deep_lying_poses() {
        let standing = ActorClip {
            root_offset: Vec3::new(0.0, 0.0, 0.02),
            root_yaw: 0.0,
            rig_kind: 1,
            tracks: vec![BoneTrack {
                bone_hash: joaat32("SKEL_ROOT"),
                rot: None,
                trans: Some(vec![Vec3::new(0.0, 0.0, -0.65)]),
            }],
        };
        assert_eq!(compute_solo_floor_lift_z(&standing), 0.0);

        let lying = ActorClip {
            root_offset: Vec3::new(0.0, 0.0, 0.008),
            root_yaw: 0.0,
            rig_kind: 1,
            tracks: vec![BoneTrack {
                bone_hash: joaat32("SKEL_ROOT"),
                rot: None,
                trans: Some(vec![Vec3::new(0.0, 0.0, -0.847)]),
            }],
        };
        let lift = compute_solo_floor_lift_z(&lying);
        assert!((lift - 0.079).abs() < 1e-4, "expected ~0.079m lift, got {lift}");
    }

    #[test]
    fn groom_tracker_suppresses_while_active_and_resets_once_on_exit() {
        clear_groom_tables();
        let g1 = 0x2796_E70C8usize;
        let g2 = 0x2796_E83A0usize;
        let other = 0x2796_FFFF0usize;

        track_active_groom(g1);
        track_active_groom(g1);
        track_active_groom(g2);
        assert!(is_active_groom(g1));
        assert!(is_active_groom(g2));
        assert!(!is_active_groom(other));

        arm_post_exit_groom_resets();
        assert!(!is_active_groom(g1));
        assert!(!is_active_groom(g2));

        assert!(take_reset_groom(g1));
        assert!(!take_reset_groom(g1));
        assert!(take_reset_groom(g2));
        assert!(!take_reset_groom(g2));
        assert!(!take_reset_groom(other));
    }
}
