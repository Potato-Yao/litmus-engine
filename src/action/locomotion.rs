//! Locomotion basic actions: straight movement, step-up, parkour gap jump, drop, climb, swim.

use crate::action::{
    Action, ActionFailure, ActionStatus, TickContext, angle_diff_deg, emit_clean_stop,
    horizontal_yaw_to,
};
use crate::control::{BotActionBuilder, MovementInput};
use crate::nav::{BlockPos, GaitPolicy};

#[inline]
fn apply_move_and_look(
    out: &mut BotActionBuilder,
    movement: MovementInput,
    yaw: Option<f32>,
    pitch: f32,
) {
    let bot_id = out.bot_id();
    let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id)).movement(movement);
    if let Some(y) = yaw {
        builder = builder.look_at_angles(y, pitch);
    }
    *out = builder;
}

/// Straight-line steering to a target point under a [`GaitPolicy`].
#[derive(Clone, Debug)]
pub struct MoveStraight {
    pub target: [f64; 3],
    pub gait: GaitPolicy,
    pub tolerance: f64,
    pub max_ticks: u32,
    ticks: u32,
    best_dist: f64,
    stalled_ticks: u32,
}

impl MoveStraight {
    pub fn to_block(target: BlockPos, gait: GaitPolicy) -> Self {
        Self::to_point(target.feet_center(), gait)
    }

    pub fn to_point(target: [f64; 3], gait: GaitPolicy) -> Self {
        Self {
            target,
            gait,
            tolerance: 0.28,
            max_ticks: 80,
            ticks: 0,
            best_dist: f64::INFINITY,
            stalled_ticks: 0,
        }
    }
}

impl Action for MoveStraight {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        let dist = (self.target[0] - pos[0]).hypot(self.target[2] - pos[2]);

        if dist <= self.tolerance {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        if dist + 0.03 < self.best_dist {
            self.best_dist = dist;
            self.stalled_ticks = 0;
        } else {
            self.stalled_ticks += 1;
            if self.stalled_ticks >= 20 {
                emit_clean_stop(out);
                return ActionStatus::Failed(ActionFailure::Stuck);
            }
        }

        let yaw = horizontal_yaw_to(pos, self.target);
        let sharp_turn = yaw.is_some_and(|y| angle_diff_deg(ctx.state.yaw, y).abs() > 45.0);

        // Downgrade speed near target, on sharp turns, or when food <= 6 disables sprinting.
        let (sneak, sprint, jump) = match self.gait {
            GaitPolicy::Sneak => (true, false, false),
            GaitPolicy::Walk => (false, false, false),
            GaitPolicy::Sprint => {
                let can_run = ctx.can_sprint() && !sharp_turn && dist > 1.1;
                (false, can_run, false)
            }
            GaitPolicy::SprintJump => {
                let can_run = ctx.can_sprint() && !sharp_turn && dist > 1.25;
                let should_jump = can_run && ctx.state.on_ground && dist > 1.6;
                (false, can_run, should_jump)
            }
        };

        apply_move_and_look(
            out,
            MovementInput {
                forward: 1.0,
                strafe: 0.0,
                sneak,
                sprint,
                jump,
            },
            yaw,
            0.0,
        );
        ActionStatus::Running
    }
}

/// Ascends a 1-block ledge (`dy = +1`).
#[derive(Clone, Debug)]
pub struct JumpUp {
    pub target: BlockPos,
    pub gait: GaitPolicy,
    pub max_ticks: u32,
    ticks: u32,
}

impl JumpUp {
    pub fn new(target: BlockPos, gait: GaitPolicy) -> Self {
        Self {
            target,
            gait,
            max_ticks: 50,
            ticks: 0,
        }
    }
}

impl Action for JumpUp {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        let center = self.target.feet_center();
        let dist = (center[0] - pos[0]).hypot(center[2] - pos[2]);

        if dist <= 0.35 && pos[1] >= self.target.y as f64 - 0.1 && ctx.state.on_ground {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let yaw = horizontal_yaw_to(pos, center);
        let should_jump =
            ctx.state.on_ground && pos[1] < self.target.y as f64 - 0.1 && dist <= 1.35;
        let sprint = matches!(self.gait, GaitPolicy::Sprint | GaitPolicy::SprintJump)
            && ctx.can_sprint()
            && dist > 0.6;

        apply_move_and_look(
            out,
            MovementInput {
                forward: 1.0,
                strafe: 0.0,
                sneak: false,
                sprint,
                jump: should_jump,
            },
            yaw,
            0.0,
        );
        ActionStatus::Running
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum JumpGapPhase {
    AlignTakeoff,
    RunAndJump,
    Airborne,
}

/// Parkour jump across a 1–3 block horizontal gap from `takeoff` to `landing`.
#[derive(Clone, Debug)]
pub struct JumpGap {
    pub takeoff: BlockPos,
    pub landing: BlockPos,
    pub gait: GaitPolicy,
    pub max_ticks: u32,
    phase: JumpGapPhase,
    ticks: u32,
}

impl JumpGap {
    pub fn new(takeoff: BlockPos, landing: BlockPos, gait: GaitPolicy) -> Self {
        Self {
            takeoff,
            landing,
            gait,
            max_ticks: 80,
            phase: JumpGapPhase::AlignTakeoff,
            ticks: 0,
        }
    }
}

impl Action for JumpGap {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        let landing_center = self.landing.feet_center();
        let takeoff_center = self.takeoff.feet_center();
        let land_dist = (landing_center[0] - pos[0]).hypot(landing_center[2] - pos[2]);

        if land_dist <= 0.42
            && pos[1] >= self.landing.y as f64 - 0.15
            && ctx.state.on_ground
            && self.phase == JumpGapPhase::Airborne
        {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if pos[1] < self.landing.y.min(self.takeoff.y) as f64 - 1.5 {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Stuck);
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let gap_dx = (self.landing.x - self.takeoff.x) as f64;
        let gap_dz = (self.landing.z - self.takeoff.z) as f64;
        let gap_len = gap_dx.hypot(gap_dz).max(1.0);
        let dir_x = gap_dx / gap_len;
        let dir_z = gap_dz / gap_len;
        let needs_sprint = gap_len >= 2.5;
        if needs_sprint && !ctx.can_sprint() {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::InvalidState);
        }

        match self.phase {
            JumpGapPhase::AlignTakeoff => {
                // For sprint-gaps (>= 2 empty blocks), step slightly back on takeoff/runway.
                let back_offset = if needs_sprint { 0.85 } else { 0.15 };
                let align_pt = [
                    takeoff_center[0] - dir_x * back_offset,
                    takeoff_center[1],
                    takeoff_center[2] - dir_z * back_offset,
                ];
                let d_align = (align_pt[0] - pos[0]).hypot(align_pt[2] - pos[2]);
                if d_align <= 0.35 {
                    self.phase = JumpGapPhase::RunAndJump;
                    let yaw = horizontal_yaw_to(pos, landing_center);
                    apply_move_and_look(
                        out,
                        MovementInput {
                            forward: 1.0,
                            strafe: 0.0,
                            sneak: false,
                            sprint: needs_sprint || matches!(self.gait, GaitPolicy::Sprint | GaitPolicy::SprintJump),
                            jump: false,
                        },
                        yaw,
                        0.0,
                    );
                } else {
                    let yaw = horizontal_yaw_to(pos, align_pt);
                    apply_move_and_look(
                        out,
                        MovementInput {
                            forward: 1.0,
                            strafe: 0.0,
                            sneak: false,
                            sprint: false,
                            jump: false,
                        },
                        yaw,
                        0.0,
                    );
                }
            }
            JumpGapPhase::RunAndJump => {
                let yaw = horizontal_yaw_to(pos, landing_center);
                // Progress along jump axis relative to takeoff block center.
                let along =
                    (pos[0] - takeoff_center[0]) * dir_x + (pos[2] - takeoff_center[2]) * dir_z;
                let should_jump = along >= 0.28 && ctx.state.on_ground;
                if should_jump || !ctx.state.on_ground {
                    self.phase = JumpGapPhase::Airborne;
                }
                apply_move_and_look(
                    out,
                    MovementInput {
                        forward: 1.0,
                        strafe: 0.0,
                        sneak: false,
                        sprint: ctx.can_sprint()
                            && (needs_sprint
                                || matches!(self.gait, GaitPolicy::Sprint | GaitPolicy::SprintJump)),
                        jump: should_jump,
                    },
                    yaw,
                    0.0,
                );
            }
            JumpGapPhase::Airborne => {
                let yaw = horizontal_yaw_to(pos, landing_center);
                let forward = if land_dist > 0.25 { 1.0 } else { 0.0 };
                apply_move_and_look(
                    out,
                    MovementInput {
                        forward,
                        strafe: 0.0,
                        sneak: false,
                        sprint: false,
                        jump: false,
                    },
                    yaw,
                    0.0,
                );
            }
        }
        ActionStatus::Running
    }
}

/// Safely drops 1..=N blocks onto `target` while centering horizontally in mid-air.
#[derive(Clone, Debug)]
pub struct DropDown {
    pub target: BlockPos,
    pub max_ticks: u32,
    ticks: u32,
}

impl DropDown {
    pub fn new(target: BlockPos) -> Self {
        Self {
            target,
            max_ticks: 60,
            ticks: 0,
        }
    }
}

impl Action for DropDown {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        let center = self.target.feet_center();
        let dist = (center[0] - pos[0]).hypot(center[2] - pos[2]);

        if dist <= 0.4
            && pos[1] <= self.target.y as f64 + 0.25
            && (ctx.state.on_ground || ctx.state.in_water)
        {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let yaw = horizontal_yaw_to(pos, center);
        let forward = if dist > 0.18 { 0.7 } else { 0.0 };
        apply_move_and_look(
            out,
            MovementInput {
                forward,
                strafe: 0.0,
                sneak: false,
                sprint: false,
                jump: false,
            },
            yaw,
            0.0,
        );
        ActionStatus::Running
    }
}

/// Ascends or descends a climbable column (ladder, vine, scaffolding).
#[derive(Clone, Debug)]
pub struct Climb {
    pub target: BlockPos,
    pub max_ticks: u32,
    ticks: u32,
}

impl Climb {
    pub fn new(target: BlockPos) -> Self {
        Self {
            target,
            max_ticks: 60,
            ticks: 0,
        }
    }
}

impl Action for Climb {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        let center = self.target.feet_center();
        let horiz = (center[0] - pos[0]).hypot(center[2] - pos[2]);
        let dy = self.target.y as f64 - pos[1];

        if horiz <= 0.4 && dy.abs() <= 0.25 {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let yaw = horizontal_yaw_to(pos, center);
        let ascending = dy > 0.1;
        apply_move_and_look(
            out,
            MovementInput {
                forward: if horiz > 0.15 { 0.8 } else { 0.2 },
                strafe: 0.0,
                sneak: false,
                sprint: false,
                jump: ascending,
            },
            yaw,
            if ascending { -30.0 } else { 30.0 },
        );
        ActionStatus::Running
    }
}

/// Swims toward `target`, keeping head above water when air is low.
#[derive(Clone, Debug)]
pub struct Swim {
    pub target: BlockPos,
    pub max_ticks: u32,
    ticks: u32,
}

impl Swim {
    pub fn new(target: BlockPos) -> Self {
        Self {
            target,
            max_ticks: 80,
            ticks: 0,
        }
    }
}

impl Action for Swim {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let pos = ctx.pos();
        let center = self.target.feet_center();
        let horiz = (center[0] - pos[0]).hypot(center[2] - pos[2]);
        let dy = self.target.y as f64 - pos[1];

        if horiz <= 0.45 && dy.abs() <= 0.55 {
            emit_clean_stop(out);
            return ActionStatus::Succeeded;
        }
        if self.ticks > self.max_ticks {
            emit_clean_stop(out);
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let yaw = horizontal_yaw_to(pos, center);
        let need_rise = dy > -0.1 || ctx.state.air < 120;
        apply_move_and_look(
            out,
            MovementInput {
                forward: 1.0,
                strafe: 0.0,
                sneak: false,
                sprint: false,
                jump: need_rise,
            },
            yaw,
            0.0,
        );
        ActionStatus::Running
    }
}
