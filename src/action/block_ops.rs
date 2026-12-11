//! Block manipulation & interaction actions:
//! `SneakToEdge`, `EdgePlaceBlock`, `PlaceBlock`, `PillarUp`, `BreakBlock`, `InteractBlock`.

use crate::action::{
    Action, ActionFailure, ActionStatus, TickContext, angle_diff_deg, emit_clean_stop,
    horizontal_yaw_to,
};
use crate::control::{BotActionBuilder, HeldAction, MovementInput, look_angles_to};
use crate::nav::BlockPos;
use crate::vision::NavCell;

const MAX_BLOCK_REACH: f64 = 4.6;

/// Holds `sneak` and walks safely to the specified cardinal edge of `stand`.
#[derive(Clone, Debug)]
pub struct SneakToEdge {
    pub stand: BlockPos,
    pub dir_x: i32,
    pub dir_z: i32,
    pub max_ticks: u32,
    ticks: u32,
    clamped_ticks: u8,
    last_pos: Option<[f64; 3]>,
}

impl SneakToEdge {
    pub fn new(stand: BlockPos, dir_x: i32, dir_z: i32) -> Self {
        Self {
            stand,
            dir_x: dir_x.signum(),
            dir_z: dir_z.signum(),
            max_ticks: 40,
            ticks: 0,
            clamped_ticks: 0,
            last_pos: None,
        }
    }

    fn edge_target(&self) -> [f64; 3] {
        // Player hitbox half-width is 0.30, so Minecraft's sneak edge-clamp lets
        // the bot overhang ~0.22 past the block boundary (`0.5 + 0.72 = 1.22`),
        // exposing the side face of the standing block to the eye ray.
        [
            self.stand.x as f64 + 0.5 + 0.72 * self.dir_x as f64,
            self.stand.y as f64,
            self.stand.z as f64 + 0.5 + 0.72 * self.dir_z as f64,
        ]
    }
}

impl Action for SneakToEdge {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        let target = self.edge_target();
        let dist = (target[0] - pos[0]).hypot(target[2] - pos[2]);

        // Succeed once at the edge or once Minecraft's sneak-clamp stops further progress near the edge.
        if let Some(prev) = self.last_pos {
            let moved = (pos[0] - prev[0]).hypot(pos[2] - prev[2]);
            if moved < 0.01 && dist < 0.35 {
                self.clamped_ticks += 1;
            } else {
                self.clamped_ticks = 0;
            }
        }
        self.last_pos = Some(pos);

        if dist <= 0.16 || self.clamped_ticks >= 2 {
            let bot_id = out.bot_id();
            let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
            *out = prev.movement(MovementInput {
                forward: 0.0,
                strafe: 0.0,
                sneak: true,
                sprint: false,
                jump: false,
            });
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let yaw = horizontal_yaw_to(pos, target);
        let bot_id = out.bot_id();
        let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id)).movement(
            MovementInput {
                forward: 0.8,
                strafe: 0.0,
                sneak: true,
                sprint: false,
                jump: false,
            },
        );
        if let Some(y) = yaw {
            builder = builder.look_at_angles(y, 20.0);
        }
        *out = builder;
        ActionStatus::Running
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum EdgePlacePhase {
    SelectSlot,
    SneakEdge,
    AimAndPlace,
    VerifyAndStep,
}

/// Sneaks to the edge of `stand`, aims at the exposed side face of the supporting block,
/// places a block at `place_at`, and optionally steps onto `step_target`.
#[derive(Clone, Debug)]
pub struct EdgePlaceBlock {
    pub stand: BlockPos,
    pub place_at: BlockPos,
    pub step_target: Option<BlockPos>,
    pub max_ticks: u32,
    phase: EdgePlacePhase,
    sneak_action: SneakToEdge,
    ticks: u32,
    place_wait_ticks: u8,
}

impl EdgePlaceBlock {
    pub fn new(stand: BlockPos, place_at: BlockPos, step_target: Option<BlockPos>) -> Self {
        let dir_x = (place_at.x - stand.x).signum();
        let dir_z = (place_at.z - stand.z).signum();
        Self {
            stand,
            place_at,
            step_target,
            max_ticks: 80,
            phase: EdgePlacePhase::SelectSlot,
            sneak_action: SneakToEdge::new(stand, dir_x, dir_z),
            ticks: 0,
            place_wait_ticks: 0,
        }
    }

    fn support_block(&self) -> BlockPos {
        self.stand.offset(0, -1, 0)
    }

    fn side_face_point(&self) -> ([f64; 3], &'static str) {
        let sup = self.support_block();
        let dx = (self.place_at.x - sup.x).signum();
        let dz = (self.place_at.z - sup.z).signum();
        let face = match (dx, dz) {
            (1, 0) => "east",
            (-1, 0) => "west",
            (0, 1) => "south",
            (0, -1) => "north",
            _ => "up",
        };
        let pt = [
            sup.x as f64 + 0.5 + 0.49 * dx as f64,
            sup.y as f64 + 0.5,
            sup.z as f64 + 0.5 + 0.49 * dz as f64,
        ];
        (pt, face)
    }
}

impl Action for EdgePlaceBlock {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        match self.phase {
            EdgePlacePhase::SelectSlot => {
                // If inventory is provided, require a valid placeable block.
                if ctx.state.inventory.is_some() {
                    let Some(slot) = ctx.find_placeable_hotbar_slot() else {
                        emit_clean_stop(out);
                        return ActionStatus::Failed(ActionFailure::NoPlaceableBlock);
                    };
                    let bot_id = out.bot_id();
                    let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
                    *out = prev.select_hotbar_slot(slot);
                }
                self.phase = EdgePlacePhase::SneakEdge;
                ActionStatus::Running
            }
            EdgePlacePhase::SneakEdge => match self.sneak_action.tick(ctx, out) {
                ActionStatus::Running => ActionStatus::Running,
                ActionStatus::Succeeded => {
                    self.phase = EdgePlacePhase::AimAndPlace;
                    ActionStatus::Running
                }
                ActionStatus::Failed(err) => {
                    emit_clean_stop(out);
                    ActionStatus::Failed(err)
                }
            },
            EdgePlacePhase::AimAndPlace => {
                let (face_pt, face_name) = self.side_face_point();
                let Some((yaw, pitch)) = look_angles_to(ctx.eye_pos(), face_pt) else {
                    emit_clean_stop(out);
                    return ActionStatus::Failed(ActionFailure::InvalidState);
                };
                let aimed = angle_diff_deg(ctx.state.yaw, yaw).abs() <= 3.5
                    && (ctx.state.pitch - pitch).abs() <= 3.5;
                let ray_ok = ctx.raycast_matches(self.support_block(), Some(face_name));

                let bot_id = out.bot_id();
                let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
                let mut builder = prev
                    .movement(MovementInput {
                        forward: 0.0,
                        strafe: 0.0,
                        sneak: true,
                        sprint: false,
                        jump: false,
                    })
                    .look_at_angles(yaw, pitch);

                if aimed && ray_ok {
                    builder = builder.use_item(HeldAction::Once);
                    self.phase = EdgePlacePhase::VerifyAndStep;
                    self.place_wait_ticks = 0;
                }
                *out = builder;
                ActionStatus::Running
            }
            EdgePlacePhase::VerifyAndStep => {
                if !ctx.fog.get(self.place_at.x, self.place_at.y, self.place_at.z).is_standable_floor() {
                    self.place_wait_ticks += 1;
                    if self.place_wait_ticks >= 8 {
                        emit_clean_stop(out);
                        return ActionStatus::Failed(ActionFailure::RaycastMismatch);
                    }
                    let bot_id = out.bot_id();
                    let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
                    *out = prev.movement(MovementInput {
                        sneak: true,
                        ..MovementInput::stop()
                    });
                    return ActionStatus::Running;
                }

                let Some(step_target) = self.step_target else {
                    emit_clean_stop(out);
                    return ActionStatus::Succeeded;
                };

                let pos = ctx.pos();
                let center = step_target.feet_center();
                let dist = (center[0] - pos[0]).hypot(center[2] - pos[2]);
                if dist <= 0.3 {
                    emit_clean_stop(out);
                    return ActionStatus::Succeeded;
                }
                let yaw = horizontal_yaw_to(pos, center);
                let bot_id = out.bot_id();
                let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id)).movement(
                    MovementInput {
                        forward: 0.85,
                        strafe: 0.0,
                        sneak: false,
                        sprint: false,
                        jump: false,
                    },
                );
                if let Some(y) = yaw {
                    builder = builder.look_at_angles(y, 0.0);
                }
                *out = builder;
                ActionStatus::Running
            }
        }
    }
}

/// General block placement at `target` against an exposed face of `support`.
#[derive(Clone, Debug)]
pub struct PlaceBlock {
    pub target: BlockPos,
    pub support: BlockPos,
    pub max_ticks: u32,
    selected: bool,
    placed: bool,
    ticks: u32,
}

impl PlaceBlock {
    pub fn new(target: BlockPos, support: BlockPos) -> Self {
        Self {
            target,
            support,
            max_ticks: 30,
            selected: false,
            placed: false,
            ticks: 0,
        }
    }

    fn aim_point_and_face(&self) -> ([f64; 3], &'static str) {
        let dx = (self.target.x - self.support.x).signum();
        let dy = (self.target.y - self.support.y).signum();
        let dz = (self.target.z - self.support.z).signum();
        let face = match (dx, dy, dz) {
            (1, 0, 0) => "east",
            (-1, 0, 0) => "west",
            (0, 1, 0) => "up",
            (0, -1, 0) => "down",
            (0, 0, 1) => "south",
            (0, 0, -1) => "north",
            _ => "up",
        };
        let pt = [
            self.support.x as f64 + 0.5 + 0.49 * dx as f64,
            self.support.y as f64 + 0.5 + 0.49 * dy as f64,
            self.support.z as f64 + 0.5 + 0.49 * dz as f64,
        ];
        (pt, face)
    }
}

impl Action for PlaceBlock {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        if ctx.fog.get(self.target.x, self.target.y, self.target.z).is_standable_floor() {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }
        if ctx.eye_distance_to_block(self.support) > MAX_BLOCK_REACH {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::TargetOutOfReach);
        }

        if !self.selected {
            self.selected = true;
            if ctx.state.inventory.is_some() {
                let Some(slot) = ctx.find_placeable_hotbar_slot() else {
                    emit_clean_stop(out);
                    return ActionStatus::Failed(ActionFailure::NoPlaceableBlock);
                };
                let bot_id = out.bot_id();
                let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
                *out = prev.stop_movement().select_hotbar_slot(slot);
                return ActionStatus::Running;
            }
        }

        let (pt, face) = self.aim_point_and_face();
        let Some((yaw, pitch)) = look_angles_to(ctx.eye_pos(), pt) else {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::InvalidState);
        };
        let aimed = angle_diff_deg(ctx.state.yaw, yaw).abs() <= 3.5
            && (ctx.state.pitch - pitch).abs() <= 3.5;

        let bot_id = out.bot_id();
        let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id))
            .stop_movement()
            .look_at_angles(yaw, pitch);

        if aimed && !self.placed && ctx.raycast_matches(self.support, Some(face)) {
            builder = builder.use_item(HeldAction::Once);
            self.placed = true;
        }
        *out = builder;
        ActionStatus::Running
    }
}

/// Jumps on `stand` and places a block underneath to rise by +1 block to `target`.
#[derive(Clone, Debug)]
pub struct PillarUp {
    pub stand: BlockPos,
    pub target: BlockPos,
    pub max_ticks: u32,
    selected: bool,
    placed: bool,
    ticks: u32,
}

impl PillarUp {
    pub fn new(stand: BlockPos) -> Self {
        Self {
            stand,
            target: stand.offset(0, 1, 0),
            max_ticks: 40,
            selected: false,
            placed: false,
            ticks: 0,
        }
    }
}

impl Action for PillarUp {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        if pos[1] >= self.target.y as f64 - 0.1 && ctx.state.on_ground {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        if !self.selected {
            self.selected = true;
            if ctx.state.inventory.is_some() {
                let Some(slot) = ctx.find_placeable_hotbar_slot() else {
                    emit_clean_stop(out);
                    return ActionStatus::Failed(ActionFailure::NoPlaceableBlock);
                };
                let bot_id = out.bot_id();
                let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
                *out = prev
                    .stop_movement()
                    .select_hotbar_slot(slot)
                    .look_at_angles(ctx.state.yaw, 89.0);
                return ActionStatus::Running;
            }
        }

        let bot_id = out.bot_id();
        let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id))
            .look_at_angles(ctx.state.yaw, 89.0);

        let aimed_down = (ctx.state.pitch - 89.0).abs() <= 4.0;
        let jump = aimed_down && ctx.state.on_ground;
        let place_now = aimed_down && !self.placed && pos[1] >= self.stand.y as f64 + 0.55;
        if place_now {
            self.placed = true;
            builder = builder.use_item(HeldAction::Once);
        }
        builder = builder.movement(MovementInput {
            jump,
            ..MovementInput::stop()
        });
        *out = builder;
        ActionStatus::Running
    }
}

/// Equips the best hotbar tool, aims at `target`, and holds `attack(Continuous)` until broken.
#[derive(Clone, Debug)]
pub struct BreakBlock {
    pub target: BlockPos,
    pub max_ticks: u32,
    selected_tool: bool,
    mining: bool,
    ticks: u32,
}

impl BreakBlock {
    pub fn new(target: BlockPos) -> Self {
        Self {
            target,
            max_ticks: 120,
            selected_tool: false,
            mining: false,
            ticks: 0,
        }
    }
}

impl Action for BreakBlock {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let cell = ctx.fog.get(self.target.x, self.target.y, self.target.z);
        if !cell.blocks_movement() && !cell.is_unknown() {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if cell == NavCell::Unbreakable {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::TargetUnbreakable);
        }
        if ctx.eye_distance_to_block(self.target) > MAX_BLOCK_REACH {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::TargetOutOfReach);
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let bot_id = out.bot_id();
        let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id)).stop_movement();

        if !self.selected_tool {
            self.selected_tool = true;
            if let Some(slot) = ctx.find_best_tool_slot(cell) {
                builder = builder.select_hotbar_slot(slot);
            }
        }

        let Some((yaw, pitch)) = look_angles_to(ctx.eye_pos(), self.target.voxel_center()) else {
            emit_clean_stop(&mut builder);
            *out = builder;
            return ActionStatus::Failed(ActionFailure::InvalidState);
        };
        builder = builder.look_at_angles(yaw, pitch);

        let aimed = angle_diff_deg(ctx.state.yaw, yaw).abs() <= 4.0
            && (ctx.state.pitch - pitch).abs() <= 4.0;
        if aimed && ctx.raycast_matches(self.target, None) {
            if !self.mining {
                builder = builder.attack(HeldAction::Continuous);
                self.mining = true;
            }
        } else if self.mining {
            builder = builder.attack(HeldAction::Stop);
            self.mining = false;
        }

        *out = builder;
        ActionStatus::Running
    }
}

/// Aims at an interactable block (door, gate, lever, chest, bed) and triggers `use_item(Once)`.
#[derive(Clone, Debug)]
pub struct InteractBlock {
    pub target: BlockPos,
    pub max_ticks: u32,
    clicked: bool,
    ticks: u32,
}

impl InteractBlock {
    pub fn new(target: BlockPos) -> Self {
        Self {
            target,
            max_ticks: 25,
            clicked: false,
            ticks: 0,
        }
    }
}

impl Action for InteractBlock {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        if self.clicked {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if ctx.eye_distance_to_block(self.target) > MAX_BLOCK_REACH {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::TargetOutOfReach);
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let Some((yaw, pitch)) = look_angles_to(ctx.eye_pos(), self.target.voxel_center()) else {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::InvalidState);
        };
        let aimed = angle_diff_deg(ctx.state.yaw, yaw).abs() <= 4.0
            && (ctx.state.pitch - pitch).abs() <= 4.0;

        let bot_id = out.bot_id();
        let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id))
            .stop_movement()
            .look_at_angles(yaw, pitch);

        if aimed && ctx.raycast_matches(self.target, None) {
            builder = builder.use_item(HeldAction::Once);
            self.clicked = true;
        }
        *out = builder;
        ActionStatus::Running
    }
}
