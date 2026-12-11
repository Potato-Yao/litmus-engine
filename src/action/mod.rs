//! Closed-loop 20Hz basic actions (locomotion, camera scanning, and block manipulation).
//!
//! Every action executes one concrete Minecraft maneuver to completion or failure,
//! enforces timeout/stuck limits, and clears Carpet's sticky inputs on finish or abort.

pub mod block_ops;
pub mod camera;
pub mod locomotion;

pub use block_ops::{
    BreakBlock, EdgePlaceBlock, InteractBlock, PillarUp, PlaceBlock, SneakToEdge,
};
pub use camera::{LookAt, LookTarget, ScanAround};
pub use locomotion::{Climb, DropDown, JumpGap, JumpUp, MoveStraight, Swim};

use crate::control::{BotActionBuilder, HeldAction, MovementInput};
use crate::ipc::bot_eye_height;
use crate::ipc::proto::v1;
use crate::nav::BlockPos;
use crate::vision::{FogOfWar, NavCell, strip_mc_namespace};

/// Structured failure reason returned by a basic [`Action`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ActionFailure {
    Timeout,
    Stuck,
    NoPlaceableBlock,
    TargetOutOfReach,
    TargetUnbreakable,
    RaycastMismatch,
    InvalidState,
}

/// Per-tick status of an executing [`Action`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ActionStatus {
    Running,
    Succeeded,
    Failed(ActionFailure),
}

/// Read-only per-tick snapshot provided to an [`Action`].
pub struct TickContext<'a> {
    pub state: &'a v1::BotTickState,
    pub fog: &'a FogOfWar,
}

impl<'a> TickContext<'a> {
    #[inline]
    pub const fn new(state: &'a v1::BotTickState, fog: &'a FogOfWar) -> Self {
        Self { state, fog }
    }

    #[inline]
    pub const fn pos(&self) -> [f64; 3] {
        [self.state.x, self.state.y, self.state.z]
    }

    #[inline]
    pub fn eye_pos(&self) -> [f64; 3] {
        let eye_h = bot_eye_height(&self.state.pose, self.state.is_sneaking) as f64;
        [self.state.x, self.state.y + eye_h, self.state.z]
    }

    #[inline]
    pub fn feet_block(&self) -> BlockPos {
        BlockPos::from_f64(self.state.x, self.state.y, self.state.z)
    }

    /// Minecraft disables sprinting whenever food level is `<= 6`.
    #[inline]
    pub const fn can_sprint(&self) -> bool {
        self.state.food > 6
    }

    /// Distance from the bot's eye to the center of `target`.
    #[inline]
    pub fn eye_distance_to_block(&self, target: BlockPos) -> f64 {
        let eye = self.eye_pos();
        let c = target.voxel_center();
        let dx = c[0] - eye[0];
        let dy = c[1] - eye[1];
        let dz = c[2] - eye[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// Returns `true` if `BotTickState.raycast` is absent (server raycast disabled) or
    /// confirms the crosshair hits `pos` (and `expected_face`, if specified).
    pub fn raycast_matches(&self, pos: BlockPos, expected_face: Option<&str>) -> bool {
        let Some(hit) = self.state.raycast.as_ref() else {
            return true;
        };
        if hit.hit_type != v1::RaycastHitType::RaycastBlock as i32 {
            return false;
        }
        if hit.block_x != pos.x || hit.block_y != pos.y || hit.block_z != pos.z {
            return false;
        }
        if let Some(face) = expected_face {
            hit.block_face.eq_ignore_ascii_case(face)
        } else {
            true
        }
    }

    /// Finds a hotbar slot (`0..=8`) containing a solid building block suitable for bridging/pillaring.
    pub fn find_placeable_hotbar_slot(&self) -> Option<u32> {
        let inv = self.state.inventory.as_ref()?;
        // Prefer currently selected slot if it is already a placeable block.
        let selected = inv.selected_slot;
        if inv
            .main_slots
            .iter()
            .any(|s| s.slot == selected as i32 && s.count > 0 && is_placeable_building_item(&s.item_id))
        {
            return Some(selected.min(8));
        }
        inv.main_slots
            .iter()
            .find(|s| (0..=8).contains(&s.slot) && s.count > 0 && is_placeable_building_item(&s.item_id))
            .map(|s| s.slot as u32)
    }

    /// Finds a hotbar slot (`0..=8`) holding a suitable mining tool for `cell`, if present.
    pub fn find_best_tool_slot(&self, cell: NavCell) -> Option<u32> {
        let inv = self.state.inventory.as_ref()?;
        let preferred = match cell {
            NavCell::Fence | NavCell::Door => &["axe", "pickaxe", "shovel"][..],
            _ => &["pickaxe", "shovel", "axe"][..],
        };
        for tool_kind in preferred {
            if let Some(slot) = inv.main_slots.iter().find(|s| {
                (0..=8).contains(&s.slot)
                    && s.count > 0
                    && strip_mc_namespace(&s.item_id).ends_with(tool_kind)
            }) {
                return Some(slot.slot as u32);
            }
        }
        None
    }
}

/// Conservative check for hotbar items that place a full solid block.
pub fn is_placeable_building_item(item_id: &str) -> bool {
    let name = strip_mc_namespace(item_id);
    if name.is_empty() || name == "air" {
        return false;
    }
    // Exclude non-block consumables, tools, weapons, armor, and utility items.
    const EXCLUDED_SUFFIXES: &[&str] = &[
        "_pickaxe",
        "_shovel",
        "_axe",
        "_hoe",
        "_sword",
        "_helmet",
        "_chestplate",
        "_leggings",
        "_boots",
        "_bucket",
        "_ingot",
        "_nugget",
        "_seeds",
        "_sapling",
        "_door",
        "_trapdoor",
        "_fence",
        "_fence_gate",
        "_sign",
        "_button",
        "_pressure_plate",
        "_torch",
        "_carpet",
        "_rail",
        "_boat",
        "_minecart",
        "_dye",
        "_potion",
        "_spawn_egg",
        "_bed",
        "_slab",
        "_stairs",
        "_wall",
    ];
    if EXCLUDED_SUFFIXES.iter().any(|s| name.ends_with(s)) {
        return false;
    }
    !matches!(
        name,
        "stick"
            | "torch"
            | "soul_torch"
            | "redstone_torch"
            | "bread"
            | "apple"
            | "golden_apple"
            | "cooked_beef"
            | "cooked_porkchop"
            | "cooked_chicken"
            | "cooked_mutton"
            | "baked_potato"
            | "carrot"
            | "potato"
            | "wheat"
            | "coal"
            | "charcoal"
            | "diamond"
            | "emerald"
            | "redstone"
            | "lapis_lazuli"
            | "flint"
            | "flint_and_steel"
            | "bow"
            | "crossbow"
            | "arrow"
            | "shield"
            | "ender_pearl"
            | "compass"
            | "clock"
            | "shears"
            | "fishing_rod"
            | "bucket"
            | "water_bucket"
            | "lava_bucket"
            | "sand"
            | "red_sand"
            | "gravel"
            | "tnt"
    )
}

/// Core trait implemented by all closed-loop Stage 3 basic actions.
pub trait Action {
    /// Advances the action by one 20Hz tick and writes control directives into `out`.
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus;

    /// Aborts the action and ensures all sticky Carpet movement/held controls are cleared.
    fn abort(&mut self, out: &mut BotActionBuilder) {
        emit_clean_stop(out);
    }
}

/// Clears all sticky Carpet movement and held action channels on `out`.
#[inline]
pub fn emit_clean_stop(out: &mut BotActionBuilder) {
    let bot_id = out.bot_id();
    let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
    *out = prev
        .stop_movement()
        .attack(HeldAction::Stop)
        .use_item(HeldAction::Stop);
}

/// Wraps an angle in degrees into `[-180.0, 180.0]`.
#[inline]
pub fn wrap_angle_deg(mut deg: f32) -> f32 {
    deg %= 360.0;
    if deg > 180.0 {
        deg -= 360.0;
    } else if deg < -180.0 {
        deg += 360.0;
    }
    deg
}

/// Shortest signed angular difference `target - current` in `[-180.0, 180.0]`.
#[inline]
pub fn angle_diff_deg(current: f32, target: f32) -> f32 {
    wrap_angle_deg(target - current)
}

/// Horizontal Minecraft yaw in degrees from `from` toward `to` (`None` if coincident).
#[inline]
pub fn horizontal_yaw_to(from: [f64; 3], to: [f64; 3]) -> Option<f32> {
    let dx = to[0] - from[0];
    let dz = to[2] - from[2];
    if dx.abs() < 1e-9 && dz.abs() < 1e-9 {
        return None;
    }
    Some((-dx).atan2(dz).to_degrees() as f32)
}

/// Idle action that holds still for `ticks` ticks.
#[derive(Clone, Debug)]
pub struct WaitTicks {
    remaining: u32,
}

impl WaitTicks {
    pub const fn new(ticks: u32) -> Self {
        Self { remaining: ticks }
    }
}

impl Action for WaitTicks {
    fn tick(&mut self, _ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        let bot_id = out.bot_id();
        let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
        *out = prev.movement(MovementInput::stop());
        if self.remaining == 0 {
            ActionStatus::Succeeded
        } else {
            self.remaining -= 1;
            if self.remaining == 0 {
                ActionStatus::Succeeded
            } else {
                ActionStatus::Running
            }
        }
    }
}

/// Selects a hotbar slot (`0..=8`) and confirms via `InventoryState` when available.
#[derive(Clone, Debug)]
pub struct SelectHotbarSlot {
    slot: u32,
    sent: bool,
    ticks: u32,
}

impl SelectHotbarSlot {
    pub fn new(slot: u32) -> Self {
        Self {
            slot: slot.min(8),
            sent: false,
            ticks: 0,
        }
    }
}

impl Action for SelectHotbarSlot {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        if let Some(inv) = ctx.state.inventory.as_ref()
            && inv.selected_slot == self.slot
        {
            return ActionStatus::Succeeded;
        }
        if !self.sent {
            self.sent = true;
            let bot_id = out.bot_id();
            let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
            *out = prev.select_hotbar_slot(self.slot);
            if ctx.state.inventory.is_none() {
                return ActionStatus::Succeeded;
            }
            return ActionStatus::Running;
        }
        if self.ticks >= 10 {
            ActionStatus::Failed(ActionFailure::Timeout)
        } else {
            ActionStatus::Running
        }
    }
}

/// Concrete zero-allocation enum wrapping every Stage 3 basic action.
#[derive(Clone, Debug)]
pub enum BasicAction {
    MoveStraight(MoveStraight),
    JumpUp(JumpUp),
    JumpGap(JumpGap),
    DropDown(DropDown),
    Climb(Climb),
    Swim(Swim),
    LookAt(LookAt),
    ScanAround(ScanAround),
    SneakToEdge(SneakToEdge),
    EdgePlaceBlock(EdgePlaceBlock),
    PlaceBlock(PlaceBlock),
    PillarUp(PillarUp),
    BreakBlock(BreakBlock),
    InteractBlock(InteractBlock),
    SelectHotbarSlot(SelectHotbarSlot),
    WaitTicks(WaitTicks),
}

impl Action for BasicAction {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        match self {
            Self::MoveStraight(a) => a.tick(ctx, out),
            Self::JumpUp(a) => a.tick(ctx, out),
            Self::JumpGap(a) => a.tick(ctx, out),
            Self::DropDown(a) => a.tick(ctx, out),
            Self::Climb(a) => a.tick(ctx, out),
            Self::Swim(a) => a.tick(ctx, out),
            Self::LookAt(a) => a.tick(ctx, out),
            Self::ScanAround(a) => a.tick(ctx, out),
            Self::SneakToEdge(a) => a.tick(ctx, out),
            Self::EdgePlaceBlock(a) => a.tick(ctx, out),
            Self::PlaceBlock(a) => a.tick(ctx, out),
            Self::PillarUp(a) => a.tick(ctx, out),
            Self::BreakBlock(a) => a.tick(ctx, out),
            Self::InteractBlock(a) => a.tick(ctx, out),
            Self::SelectHotbarSlot(a) => a.tick(ctx, out),
            Self::WaitTicks(a) => a.tick(ctx, out),
        }
    }

    fn abort(&mut self, out: &mut BotActionBuilder) {
        match self {
            Self::MoveStraight(a) => a.abort(out),
            Self::JumpUp(a) => a.abort(out),
            Self::JumpGap(a) => a.abort(out),
            Self::DropDown(a) => a.abort(out),
            Self::Climb(a) => a.abort(out),
            Self::Swim(a) => a.abort(out),
            Self::LookAt(a) => a.abort(out),
            Self::ScanAround(a) => a.abort(out),
            Self::SneakToEdge(a) => a.abort(out),
            Self::EdgePlaceBlock(a) => a.abort(out),
            Self::PlaceBlock(a) => a.abort(out),
            Self::PillarUp(a) => a.abort(out),
            Self::BreakBlock(a) => a.abort(out),
            Self::InteractBlock(a) => a.abort(out),
            Self::SelectHotbarSlot(a) => a.abort(out),
            Self::WaitTicks(a) => a.abort(out),
        }
    }
}
