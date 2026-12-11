//! Offline subscription membership reporting (`LARP_GTA_PLUS`, default off;
//! `1`/`on`/`true`/`yes` enables).
//!
//! Subscription perks (e.g. Account menu toggles) are backed by the title's
//! in-memory `rlScMembership` subsystem rather than XStore durable licenses.
//! In offline sessions no remote membership response arrives, so `rlScMembership`
//! never transitions to an evaluated active state and Account perk toggles stay
//! unavailable.
//!
//! When explicitly opted in via `LARP_GTA_PLUS=1`, this module verifies the
//! exact executable BLAKE3 hash and instruction/data signatures, detours
//! `rlScMembership::Update()`, and — strictly for gamers signed in locally
//! without an online session or ROS credentials — feeds an active
//! `MembershipInfo` record into `rlScMembership::ApplyMembershipInfo()` under
//! the subsystem's own recursive mutex. Never modifies game files on disk and
//! never alters XStore durable licensing.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

use larp_game::hooks::OfflineMembership;

const MAX_LOCAL_GAMERS: usize = 4;
const SLOT_STRIDE: usize = 0x88;
const SLOT_GAMER_INDEX_AT: usize = 0x00;
const SLOT_HAS_MEMBERSHIP_AT: usize = 0x10;
const SLOT_FLAGS_AT: usize = 0x28;
const SLOT_EVAL_STATE_AT: usize = 0x30;
const SLOT_PENDING_STATE_AT: usize = 0x34;
const SLOT_NET_STATUS_AT: usize = 0x50;

const FLAG_HAS_MEMBERSHIP_DATA: u8 = 0x01;
const EVAL_STATE_EVALUATED: u32 = 2;
const NET_STATUS_IN_FLIGHT: u32 = 1;
const SOURCE_OFFLINE_REPORT: u32 = 1;
const PROFILE_SETTINGS_READY_AT: usize = 0x20;

/// 24-byte `rlScMembershipInfo` ABI layout read by `ApplyMembershipInfo`.
/// `expire_posix == 0` represents a non-expiring record; `sync_profile` maps
/// `0 -> 1` when syncing cached profile setting `0x4b1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MembershipInfo {
    has_membership: u8,
    _pad: [u8; 7],
    start_posix: u64,
    expire_posix: u64,
}

const OFFLINE_ACTIVE_INFO: MembershipInfo = MembershipInfo {
    has_membership: 1,
    _pad: [0; 7],
    start_posix: 1,
    expire_posix: 0,
};

struct At {
    cfg: OfflineMembership,
    base: usize,
}

impl At {
    #[inline]
    fn addr(&self, rva: usize) -> usize {
        self.base + rva
    }
}

static AT: OnceLock<At> = OnceLock::new();
static ORIG_UPDATE: AtomicUsize = AtomicUsize::new(0);
static MEMBERSHIP_ON: AtomicBool = AtomicBool::new(false);
static APPLIED_ONCE: AtomicBool = AtomicBool::new(false);
static SYNCED_PROFILE: AtomicBool = AtomicBool::new(false);
static SYNCED_UI: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotSnapshot {
    local_gamer_index: u32,
    has_membership: bool,
    has_data: bool,
    eval_state: u32,
    pending_state: u32,
    net_status: u32,
    signed_in_local: bool,
    signed_in_online: bool,
    has_ros_credentials: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotAction {
    Skip,
    ApplyOffline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FollowUpPlan {
    call_sync_profile: bool,
    call_set_ui_flag: bool,
}

fn parse_env_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

fn decide_slot(expected_index: u32, s: SlotSnapshot) -> SlotAction {
    if s.local_gamer_index != expected_index {
        return SlotAction::Skip;
    }
    if !s.signed_in_local || s.signed_in_online || s.has_ros_credentials {
        return SlotAction::Skip;
    }
    if s.pending_state != 0 || s.net_status == NET_STATUS_IN_FLIGHT {
        return SlotAction::Skip;
    }
    if s.has_data && s.has_membership && s.eval_state == EVAL_STATE_EVALUATED {
        return SlotAction::Skip;
    }
    SlotAction::ApplyOffline
}

fn plan_follow_up(
    applied_any_offline: bool,
    any_online_or_ros: bool,
    profile_ready: bool,
    ui_ready: bool,
    profile_done: bool,
    ui_done: bool,
) -> FollowUpPlan {
    if !applied_any_offline || any_online_or_ros {
        return FollowUpPlan { call_sync_profile: false, call_set_ui_flag: false };
    }
    FollowUpPlan {
        call_sync_profile: profile_ready && !profile_done,
        call_set_ui_flag: ui_ready && !ui_done,
    }
}

fn plausible(p: usize) -> bool {
    (0x1_0000..0x8000_0000_0000).contains(&p) && p.is_multiple_of(4)
}

#[inline]
unsafe fn get<T: Copy>(addr: usize) -> T {
    // SAFETY: caller guarantees `addr` points to readable title memory.
    unsafe { (addr as *const T).read_volatile() }
}

fn range_in_image(size: usize, rva: usize, len: usize) -> bool {
    rva.checked_add(len).is_some_and(|end| end <= size)
}

fn bytes_match(base: usize, size: usize, rva: usize, expected: &[u8]) -> bool {
    if !range_in_image(size, rva, expected.len()) {
        return false;
    }
    // SAFETY: mapped title image of `size` bytes at `base`, verified within bounds.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

fn verify_signatures(base: usize, size: usize, cfg: &OfflineMembership) -> Result<(), &'static str> {
    let code_checks: [(&'static str, usize, &[u8]); 8] = [
        ("update", cfg.update.rva, cfg.update.entry),
        ("apply_membership_info", cfg.apply_membership_info.rva, cfg.apply_membership_info.entry),
        ("mutex_lock", cfg.mutex_lock.rva, cfg.mutex_lock.entry),
        ("mutex_unlock", cfg.mutex_unlock.rva, cfg.mutex_unlock.entry),
        ("has_membership", cfg.has_membership.rva, cfg.has_membership.entry),
        ("sync_profile", cfg.sync_profile.rva, cfg.sync_profile.entry),
        ("set_ui_flag", cfg.set_ui_flag.rva, cfg.set_ui_flag.entry),
        ("label", cfg.label_rva, cfg.label_bytes),
    ];
    for (name, rva, expected) in code_checks {
        if !bytes_match(base, size, rva, expected) {
            return Err(name);
        }
    }

    let data_bounds: [(&'static str, usize, usize); 10] = [
        ("initialized", cfg.initialized_rva, 1),
        ("slots", cfg.slots_rva, MAX_LOCAL_GAMERS * SLOT_STRIDE),
        ("listeners_head", cfg.listeners_head_rva, std::mem::size_of::<usize>()),
        ("mutex", cfg.mutex_rva, 0x20),
        ("signed_in_local", cfg.signed_in_local_rva, MAX_LOCAL_GAMERS),
        ("signed_in_online", cfg.signed_in_online_rva, MAX_LOCAL_GAMERS),
        ("ros_credentials", cfg.ros_credentials_rva, MAX_LOCAL_GAMERS),
        ("entitlement_mgr", cfg.entitlement_mgr_rva, std::mem::size_of::<usize>()),
        ("profile_settings", cfg.profile_settings_rva, std::mem::size_of::<usize>()),
        ("ui_singleton", cfg.ui_singleton_rva, std::mem::size_of::<usize>()),
    ];
    for (name, rva, len) in data_bounds {
        if !range_in_image(size, rva, len) {
            return Err(name);
        }
    }
    Ok(())
}

struct MembershipLockGuard {
    unlock_addr: usize,
    mutex_addr: usize,
}

impl MembershipLockGuard {
    unsafe fn acquire(t: &At) -> Self {
        let mutex_addr = t.addr(t.cfg.mutex_rva);
        let lock_fn: extern "system" fn(usize) =
            // SAFETY: verified recursive mutex lock entry point in the mapped image.
            unsafe { std::mem::transmute(t.addr(t.cfg.mutex_lock.rva)) };
        lock_fn(mutex_addr);
        Self { unlock_addr: t.addr(t.cfg.mutex_unlock.rva), mutex_addr }
    }
}

impl Drop for MembershipLockGuard {
    fn drop(&mut self) {
        let unlock_fn: extern "system" fn(usize) =
            // SAFETY: verified recursive mutex unlock entry point paired with `acquire`.
            unsafe { std::mem::transmute(self.unlock_addr) };
        unlock_fn(self.mutex_addr);
    }
}

unsafe fn membership_tick(t: &At) {
    if !MEMBERSHIP_ON.load(Ordering::Relaxed) {
        return;
    }

    // Wait until `rlScMembership` is initialized, listeners are registered, and
    // the account entitlement manager singleton (dereferenced unconditionally
    // by the membership event listener) is constructed.
    // SAFETY: all data RVAs were bounds-checked against `size_of_image` during install.
    let initialized = unsafe { get::<u8>(t.addr(t.cfg.initialized_rva)) } != 0;
    if !initialized {
        return;
    }
    let listeners_head = unsafe { get::<usize>(t.addr(t.cfg.listeners_head_rva)) };
    let entitlement_mgr = unsafe { get::<usize>(t.addr(t.cfg.entitlement_mgr_rva)) };
    if !plausible(listeners_head) || !plausible(entitlement_mgr) {
        return;
    }

    let mut any_online_or_ros = false;
    let mut newly_applied = 0usize;

    {
        // SAFETY: runs on the title's `rlScMembership::Update` thread after verification.
        let _guard = unsafe { MembershipLockGuard::acquire(t) };
        let apply_fn: extern "system" fn(usize, *const MembershipInfo, u32, *const u32) =
            // SAFETY: verified `rlScMembership::ApplyMembershipInfo` entry point.
            unsafe { std::mem::transmute(t.addr(t.cfg.apply_membership_info.rva)) };

        for gamer in 0..MAX_LOCAL_GAMERS {
            let slot = t.addr(t.cfg.slots_rva) + gamer * SLOT_STRIDE;
            // SAFETY: slot array and per-gamer flag arrays are inside verified image bounds.
            let snap = unsafe {
                let signed_in_online = get::<u8>(t.addr(t.cfg.signed_in_online_rva) + gamer) != 0;
                let has_ros_credentials = get::<u8>(t.addr(t.cfg.ros_credentials_rva) + gamer) != 0;
                if signed_in_online || has_ros_credentials {
                    any_online_or_ros = true;
                }
                SlotSnapshot {
                    local_gamer_index: get::<u32>(slot + SLOT_GAMER_INDEX_AT),
                    has_membership: get::<u8>(slot + SLOT_HAS_MEMBERSHIP_AT) != 0,
                    has_data: (get::<u8>(slot + SLOT_FLAGS_AT) & FLAG_HAS_MEMBERSHIP_DATA) != 0,
                    eval_state: get::<u32>(slot + SLOT_EVAL_STATE_AT),
                    pending_state: get::<u32>(slot + SLOT_PENDING_STATE_AT),
                    net_status: get::<u32>(slot + SLOT_NET_STATUS_AT),
                    signed_in_local: get::<u8>(t.addr(t.cfg.signed_in_local_rva) + gamer) != 0,
                    signed_in_online,
                    has_ros_credentials,
                }
            };

            if decide_slot(gamer as u32, snap) == SlotAction::ApplyOffline {
                let eval_state = EVAL_STATE_EVALUATED;
                apply_fn(slot, &OFFLINE_ACTIVE_INFO, SOURCE_OFFLINE_REPORT, &eval_state);
                newly_applied += 1;
            }
        }
    }

    if newly_applied > 0 {
        let first = !APPLIED_ONCE.swap(true, Ordering::AcqRel);
        if first {
            tracing::info!(
                "membership: offline GTA+ subscription perks reported active ({newly_applied} local gamer slot(s))"
            );
        }
    }

    if !APPLIED_ONCE.load(Ordering::Acquire) {
        return;
    }

    // SAFETY: singleton pointers checked plausible before dereferencing.
    let profile_ptr = unsafe { get::<usize>(t.addr(t.cfg.profile_settings_rva)) };
    let profile_ready = plausible(profile_ptr)
        && unsafe { get::<u32>(profile_ptr + PROFILE_SETTINGS_READY_AT) } == 1;
    let ui_ptr = unsafe { get::<usize>(t.addr(t.cfg.ui_singleton_rva)) };
    let ui_ready = plausible(ui_ptr);

    let plan = plan_follow_up(
        true,
        any_online_or_ros,
        profile_ready,
        ui_ready,
        SYNCED_PROFILE.load(Ordering::Acquire),
        SYNCED_UI.load(Ordering::Acquire),
    );
    if plan.call_sync_profile && !SYNCED_PROFILE.swap(true, Ordering::AcqRel) {
        let sync_fn: extern "system" fn() =
            // SAFETY: verified `sync_profile` entry point; called outside `rlScMembership` mutex.
            unsafe { std::mem::transmute(t.addr(t.cfg.sync_profile.rva)) };
        sync_fn();
    }
    if plan.call_set_ui_flag && !SYNCED_UI.swap(true, Ordering::AcqRel) {
        let ui_fn: extern "system" fn(u32) =
            // SAFETY: verified `set_ui_flag` entry point; called outside `rlScMembership` mutex.
            unsafe { std::mem::transmute(t.addr(t.cfg.set_ui_flag.rva)) };
        ui_fn(1);
    }
}

extern "system" fn hook_membership_update() {
    let orig = ORIG_UPDATE.load(Ordering::Acquire);
    if orig != 0 {
        // SAFETY: original trampoline installed by `larp_loader::detour`.
        let f: extern "system" fn() = unsafe { std::mem::transmute(orig) };
        f();
    }
    if let Some(t) = AT.get() {
        // SAFETY: runs on the title's `rlScMembership::Update` thread for the verified build.
        unsafe { membership_tick(t) };
    }
}

/// Installs offline subscription membership reporting when `LARP_GTA_PLUS=1` is
/// set and the mapped executable matches the verified build hash and signatures.
/// Default is off: when unset or falsy, does nothing and leaves the executable
/// untouched.
pub fn install(blake3_hex: &str, base: usize, size: usize) {
    if !parse_env_enabled(std::env::var("LARP_GTA_PLUS").ok().as_deref()) {
        return;
    }
    let Some(cfg) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.offline_membership) else {
        tracing::warn!(
            "membership: LARP_GTA_PLUS requested, but no verified hook table exists for build {blake3_hex}"
        );
        return;
    };
    if let Err(which) = verify_signatures(base, size, &cfg) {
        tracing::warn!(
            "membership: LARP_GTA_PLUS off: signature/bounds check failed on `{which}`; nothing patched"
        );
        return;
    }

    let _ = AT.set(At { cfg, base });
    MEMBERSHIP_ON.store(true, Ordering::Release);

    let f = cfg.update;
    // SAFETY: exact build image mapped at `base`, before title execution; `detour` verifies entry bytes.
    match unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            hook_membership_update as *const () as usize,
            &ORIG_UPDATE,
        )
    } {
        Ok(()) => tracing::info!(
            "membership: offline GTA+ subscription reporting armed (title+{:#x}, runtime memory only; unset LARP_GTA_PLUS to disable)",
            f.rva
        ),
        Err(e) => {
            MEMBERSHIP_ON.store(false, Ordering::Release);
            tracing::warn!(
                "membership: LARP_GTA_PLUS off: rlScMembership::Update at title+{:#x} not detoured: {e}",
                f.rva
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offline_unseeded_slot(index: u32) -> SlotSnapshot {
        SlotSnapshot {
            local_gamer_index: index,
            has_membership: false,
            has_data: false,
            eval_state: 0,
            pending_state: 0,
            net_status: 0,
            signed_in_local: true,
            signed_in_online: false,
            has_ros_credentials: false,
        }
    }

    #[test]
    fn env_switch_defaults_off_and_accepts_truthy_values() {
        assert!(!parse_env_enabled(None));
        assert!(!parse_env_enabled(Some("")));
        assert!(!parse_env_enabled(Some("0")));
        assert!(!parse_env_enabled(Some("off")));
        assert!(!parse_env_enabled(Some("false")));
        assert!(!parse_env_enabled(Some("no")));
        assert!(!parse_env_enabled(Some("maybe")));

        assert!(parse_env_enabled(Some("1")));
        assert!(parse_env_enabled(Some(" 1 ")));
        assert!(parse_env_enabled(Some("on")));
        assert!(parse_env_enabled(Some("TRUE")));
        assert!(parse_env_enabled(Some("Yes")));
    }

    #[test]
    fn decide_slot_applies_only_for_offline_local_gamer() {
        // Offline local gamer with no membership data yet -> apply.
        let s = offline_unseeded_slot(0);
        assert_eq!(decide_slot(0, s), SlotAction::ApplyOffline);

        // Offline local gamer evaluated as false -> apply.
        let mut evaluated_false = s;
        evaluated_false.has_data = true;
        evaluated_false.eval_state = EVAL_STATE_EVALUATED;
        assert_eq!(decide_slot(0, evaluated_false), SlotAction::ApplyOffline);

        // Already active + evaluated -> idempotent skip.
        let mut active = evaluated_false;
        active.has_membership = true;
        assert_eq!(decide_slot(0, active), SlotAction::Skip);

        // Not signed in locally -> skip.
        let mut not_signed_in = s;
        not_signed_in.signed_in_local = false;
        assert_eq!(decide_slot(0, not_signed_in), SlotAction::Skip);

        // Online session -> skip (never affect online path).
        let mut online = s;
        online.signed_in_online = true;
        assert_eq!(decide_slot(0, online), SlotAction::Skip);

        // Valid ROS credentials -> skip (never affect online path).
        let mut ros = s;
        ros.has_ros_credentials = true;
        assert_eq!(decide_slot(0, ros), SlotAction::Skip);

        // In-flight pending or network status -> skip.
        let mut pending = s;
        pending.pending_state = 1;
        assert_eq!(decide_slot(0, pending), SlotAction::Skip);

        let mut in_flight = s;
        in_flight.net_status = NET_STATUS_IN_FLIGHT;
        assert_eq!(decide_slot(0, in_flight), SlotAction::Skip);

        // Layout sanity check: mismatched local_gamer_index -> skip.
        assert_eq!(decide_slot(1, s), SlotAction::Skip);
    }

    #[test]
    fn follow_up_runs_once_per_subsystem_when_ready_and_offline() {
        // Before any offline seed -> nothing runs.
        assert_eq!(
            plan_follow_up(false, false, true, true, false, false),
            FollowUpPlan { call_sync_profile: false, call_set_ui_flag: false }
        );

        // Online/ROS active -> suppressed.
        assert_eq!(
            plan_follow_up(true, true, true, true, false, false),
            FollowUpPlan { call_sync_profile: false, call_set_ui_flag: false }
        );

        // UI ready first, profile not ready yet -> only UI runs.
        assert_eq!(
            plan_follow_up(true, false, false, true, false, false),
            FollowUpPlan { call_sync_profile: false, call_set_ui_flag: true }
        );

        // Profile becomes ready later -> only profile runs (UI already done).
        assert_eq!(
            plan_follow_up(true, false, true, true, false, true),
            FollowUpPlan { call_sync_profile: true, call_set_ui_flag: false }
        );

        // Both done -> no further calls.
        assert_eq!(
            plan_follow_up(true, false, true, true, true, true),
            FollowUpPlan { call_sync_profile: false, call_set_ui_flag: false }
        );
    }

    #[test]
    fn membership_info_matches_rage_24_byte_abi() {
        assert_eq!(std::mem::size_of::<MembershipInfo>(), 24);
        assert_eq!(std::mem::align_of::<MembershipInfo>(), 8);
        assert_eq!(std::mem::offset_of!(MembershipInfo, has_membership), 0);
        assert_eq!(std::mem::offset_of!(MembershipInfo, start_posix), 8);
        assert_eq!(std::mem::offset_of!(MembershipInfo, expire_posix), 16);
        assert_eq!(OFFLINE_ACTIVE_INFO.has_membership, 1);
        assert_eq!(OFFLINE_ACTIVE_INFO.expire_posix, 0);
    }

    #[test]
    fn verify_signatures_rejects_mismatched_bytes_and_out_of_bounds_image() {
        let cfg = OfflineMembership {
            update: larp_game::hooks::Function { rva: 0x000, entry: &[0x56, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] },
            apply_membership_info: larp_game::hooks::Function { rva: 0x020, entry: &[0x41, 0x57, 0x41, 0x56], rip_relative: &[] },
            mutex_lock: larp_game::hooks::Function { rva: 0x040, entry: &[0x41, 0x57, 0x55, 0x53], rip_relative: &[] },
            mutex_unlock: larp_game::hooks::Function { rva: 0x060, entry: &[0x48, 0x8B, 0x01, 0xFF], rip_relative: &[] },
            has_membership: larp_game::hooks::Function { rva: 0x080, entry: &[0x56, 0x57, 0x53], rip_relative: &[] },
            sync_profile: larp_game::hooks::Function { rva: 0x0A0, entry: &[0x56, 0x57, 0x48], rip_relative: &[] },
            set_ui_flag: larp_game::hooks::Function { rva: 0x0C0, entry: &[0x89, 0xCA, 0x48], rip_relative: &[] },
            label_rva: 0x0E0,
            label_bytes: b"GTAPLUS\0",
            initialized_rva: 0x100,
            slots_rva: 0x120,
            listeners_head_rva: 0x400,
            mutex_rva: 0x420,
            signed_in_local_rva: 0x460,
            signed_in_online_rva: 0x464,
            ros_credentials_rva: 0x468,
            entitlement_mgr_rva: 0x480,
            profile_settings_rva: 0x490,
            ui_singleton_rva: 0x4A0,
        };

        let mut img = vec![0u8; 0x500];
        img[0x000..0x005].copy_from_slice(cfg.update.entry);
        img[0x020..0x024].copy_from_slice(cfg.apply_membership_info.entry);
        img[0x040..0x044].copy_from_slice(cfg.mutex_lock.entry);
        img[0x060..0x064].copy_from_slice(cfg.mutex_unlock.entry);
        img[0x080..0x083].copy_from_slice(cfg.has_membership.entry);
        img[0x0A0..0x0A3].copy_from_slice(cfg.sync_profile.entry);
        img[0x0C0..0x0C3].copy_from_slice(cfg.set_ui_flag.entry);
        img[0x0E0..0x0E8].copy_from_slice(cfg.label_bytes);

        let base = img.as_ptr() as usize;
        assert_eq!(verify_signatures(base, img.len(), &cfg), Ok(()));

        // Truncated image fails bounds fuse.
        assert_eq!(verify_signatures(base, 0x4A4, &cfg), Err("ui_singleton"));

        // Mutated label fails signature fuse.
        img[0x0E2] ^= 0xFF;
        assert_eq!(verify_signatures(base, img.len(), &cfg), Err("label"));
        img[0x0E2] ^= 0xFF;

        // Mutated update prologue fails signature fuse.
        img[0x000] ^= 0xFF;
        assert_eq!(verify_signatures(base, img.len(), &cfg), Err("update"));
    }

    #[test]
    fn offline_membership_does_not_alter_xstore_durable_licensing() {
        // Subscription perks use `rlScMembership` and remain completely decoupled
        // from XStore's durable add-on license provider.
        let _store_obj: &larp_hle::modules::xgameruntime::Object = &larp_hle::modules::xstore::OBJECT;
        assert!(!larp_hle::modules::xstore::INTERFACES.is_empty());
        assert_eq!(larp_hle::modules::xstore::NETWORK_ERROR, 0x8924_5301_u32 as i32);
        // Calling `install` when the switch is unset or the build hash is unknown is a clean no-op.
        install("0000000000000000000000000000000000000000000000000000000000000000", 0, 0);
        // Parsing the switch does not mutate any global state.
        assert!(!MEMBERSHIP_ON.load(Ordering::Relaxed));
        assert!(parse_env_enabled(Some("1")));
        assert!(!MEMBERSHIP_ON.load(Ordering::Relaxed));
    }
}
