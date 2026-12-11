//! `GoTo` navigation behavior with policy-driven obstacle recovery and Look-Before-You-Step safety.

use std::collections::VecDeque;

use crate::action::{
    Action, ActionFailure, ActionStatus, BasicAction, BreakBlock, Climb, DropDown, EdgePlaceBlock,
    InteractBlock, JumpGap, JumpUp, LookAt, MoveStraight, PillarUp, ScanAround, Swim, TickContext,
    emit_clean_stop,
};
use crate::behavior::{
    Behavior, BehaviorFailure, BehaviorStatus, BotRuntime, ObstaclePolicy, TargetPos,
};
use crate::control::BotActionBuilder;
use crate::nav::{
    BlockPos, GaitPolicy, MoveProfile, PathStep, PlanResult, UnknownPolicy, find_frontiers,
};

/// Configuration for the [`GoTo`] navigation behavior.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GoToConfig {
    pub target: TargetPos,
    /// Acceptable distance (in blocks) from `target` to count as arrived (`0` = exact block).
    pub arrival_radius: u32,
    pub gait: GaitPolicy,
    pub obstacle_policy: ObstaclePolicy,
    pub max_drop: u8,
    pub allow_parkour: bool,
    /// When `true`, pauses and aims at any `Unknown` landing/floor voxel before stepping onto it.
    pub look_before_step: bool,
    pub max_replans: u32,
    pub max_ticks: u32,
}

impl GoToConfig {
    pub const fn new(target: TargetPos, gait: GaitPolicy, obstacle_policy: ObstaclePolicy) -> Self {
        Self {
            target,
            arrival_radius: 0,
            gait,
            obstacle_policy,
            max_drop: 3,
            allow_parkour: true,
            look_before_step: true,
            max_replans: 32,
            max_ticks: 1200,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NavMode {
    Direct,
    ScanningForRecovery,
    ExploringFrontier { target: BlockPos },
    ModifyingTerrain,
}

/// Goal-directed navigation behavior combining `FogOfWar`, `NavPlanner`, and Stage 3 basic actions.
#[derive(Clone, Debug)]
pub struct GoTo {
    config: GoToConfig,
    anchored_goal: Option<BlockPos>,
    mode: NavMode,
    plan: VecDeque<PathStep>,
    active_step: Option<PathStep>,
    active_action: Option<BasicAction>,
    looking_at_voxel: Option<BlockPos>,
    last_looked_voxel: Option<BlockPos>,
    scanned_for_escalation: bool,
    visited_frontiers: Vec<BlockPos>,
    replans: u32,
    ticks: u32,
}

impl GoTo {
    pub fn new(config: GoToConfig) -> Self {
        Self {
            config,
            anchored_goal: None,
            mode: NavMode::Direct,
            plan: VecDeque::new(),
            active_step: None,
            active_action: None,
            looking_at_voxel: None,
            last_looked_voxel: None,
            scanned_for_escalation: false,
            visited_frontiers: Vec::new(),
            replans: 0,
            ticks: 0,
        }
    }

    /// Returns the anchored world destination once the behavior has started.
    #[inline]
    pub const fn anchored_goal(&self) -> Option<BlockPos> {
        self.anchored_goal
    }

    fn base_profile(&self) -> MoveProfile {
        let mut p = MoveProfile::direct(self.config.gait);
        p.max_drop = self.config.max_drop;
        p.allow_parkour = self.config.allow_parkour;
        p
    }

    fn check_arrived(&self, feet: BlockPos, goal: BlockPos, on_ground: bool, in_water: bool) -> bool {
        let r = self.config.arrival_radius as i64;
        feet.dist_sq(goal) <= r * r && (on_ground || in_water)
    }

    /// Returns the first `Unknown` voxel (floor or landing) that must be observed before executing `step`.
    fn unknown_voxel_for_step(
        &self,
        step: PathStep,
        fog: &crate::vision::FogOfWar,
    ) -> Option<BlockPos> {
        let target = match step {
            PathStep::MoveTo { target }
            | PathStep::StepUp { target }
            | PathStep::FallTo { target } => target,
            PathStep::ParkourJump { landing, .. } => landing,
            _ => return None,
        };
        let floor = target.offset(0, -1, 0);
        if fog.get(floor.x, floor.y, floor.z).is_unknown() {
            return Some(floor);
        }
        if fog.get(target.x, target.y, target.z).is_unknown() {
            return Some(target);
        }
        None
    }

    /// Returns `true` if newly revealed fog makes `step` unsafe or impossible.
    fn step_invalidated(&self, step: PathStep, fog: &crate::vision::FogOfWar) -> bool {
        match step {
            PathStep::MoveTo { target } | PathStep::StepUp { target } => {
                let floor = fog.get(target.x, target.y - 1, target.z);
                let feet = fog.get(target.x, target.y, target.z);
                let head = fog.get(target.x, target.y + 1, target.z);
                (!floor.is_unknown() && !floor.is_standable_floor())
                    || (!feet.is_unknown() && !feet.is_passable())
                    || (!head.is_unknown() && !head.is_passable())
            }
            PathStep::ParkourJump { landing, .. } => {
                let floor = fog.get(landing.x, landing.y - 1, landing.z);
                let feet = fog.get(landing.x, landing.y, landing.z);
                (!floor.is_unknown() && !floor.is_standable_floor())
                    || (!feet.is_unknown() && !feet.is_passable())
            }
            _ => false,
        }
    }

    fn action_for_step(&self, step: PathStep) -> BasicAction {
        match step {
            PathStep::MoveTo { target } => {
                BasicAction::MoveStraight(MoveStraight::to_block(target, self.config.gait))
            }
            PathStep::StepUp { target } => BasicAction::JumpUp(JumpUp::new(target, self.config.gait)),
            PathStep::FallTo { target } => BasicAction::DropDown(DropDown::new(target)),
            PathStep::ParkourJump { takeoff, landing } => {
                BasicAction::JumpGap(JumpGap::new(takeoff, landing, self.config.gait))
            }
            PathStep::ClimbTo { target } => BasicAction::Climb(Climb::new(target)),
            PathStep::SwimTo { target } => BasicAction::Swim(Swim::new(target)),
            PathStep::OpenDoor { door, .. } => BasicAction::InteractBlock(InteractBlock::new(door)),
            PathStep::EdgeBridge {
                stand,
                place_at,
                target,
            } => BasicAction::EdgePlaceBlock(EdgePlaceBlock::new(stand, place_at, Some(target))),
            PathStep::PillarUp { stand, .. } => BasicAction::PillarUp(PillarUp::new(stand)),
            PathStep::BreakBlock { target } => BasicAction::BreakBlock(BreakBlock::new(target)),
        }
    }

    fn escalate_when_unreachable(
        &mut self,
        rt: &mut BotRuntime<'_>,
        feet: BlockPos,
        goal: BlockPos,
        out: &mut BotActionBuilder,
    ) -> BehaviorStatus {
        match self.config.obstacle_policy {
            ObstaclePolicy::DirectOnly => {
                emit_clean_stop(out);
                BehaviorStatus::Failed(BehaviorFailure::Unreachable)
            }
            ObstaclePolicy::ExploreDetour {
                max_radius,
                max_frontiers,
            } => {
                if !self.scanned_for_escalation {
                    self.scanned_for_escalation = true;
                    self.mode = NavMode::ScanningForRecovery;
                    self.active_action =
                        Some(BasicAction::ScanAround(ScanAround::full_horizon(rt.state.yaw)));
                    return BehaviorStatus::Running;
                }

                if self.visited_frontiers.len() >= max_frontiers as usize {
                    emit_clean_stop(out);
                    return BehaviorStatus::Failed(BehaviorFailure::BlockedAfterExplore);
                }

                let candidates = find_frontiers(
                    rt.fog,
                    feet,
                    goal,
                    max_radius,
                    (max_frontiers as usize).saturating_add(4),
                );
                for frontier in candidates {
                    if self.visited_frontiers.contains(&frontier) {
                        continue;
                    }
                    let mut known_profile = self.base_profile();
                    known_profile.unknown_policy = UnknownPolicy::Blocked;
                    if let PlanResult::Complete { steps, .. } =
                        rt.planner.plan(rt.fog, feet, frontier, 0, &known_profile)
                        && !steps.is_empty()
                    {
                        self.visited_frontiers.push(frontier);
                        self.mode = NavMode::ExploringFrontier { target: frontier };
                        self.plan = steps.into();
                        return BehaviorStatus::Running;
                    }
                }

                emit_clean_stop(out);
                BehaviorStatus::Failed(BehaviorFailure::BlockedAfterExplore)
            }
            ObstaclePolicy::ModifyTerrain {
                allow_place,
                allow_break,
                max_edits,
                explore_first_radius,
            } => {
                if explore_first_radius > 0 && !self.scanned_for_escalation {
                    self.scanned_for_escalation = true;
                    self.mode = NavMode::ScanningForRecovery;
                    self.active_action =
                        Some(BasicAction::ScanAround(ScanAround::full_horizon(rt.state.yaw)));
                    return BehaviorStatus::Running;
                }

                let ctx = TickContext::new(rt.state, rt.fog);
                let has_blocks =
                    rt.state.inventory.is_none() || ctx.find_placeable_hotbar_slot().is_some();
                let effective_place = allow_place && has_blocks;

                let mut edit_profile = MoveProfile::with_terrain_edits(
                    self.config.gait,
                    effective_place,
                    allow_break,
                    max_edits,
                );
                edit_profile.max_drop = self.config.max_drop;
                edit_profile.allow_parkour = self.config.allow_parkour;

                match rt.planner.plan(
                    rt.fog,
                    feet,
                    goal,
                    self.config.arrival_radius,
                    &edit_profile,
                ) {
                    PlanResult::Complete { steps, .. } | PlanResult::Partial { steps, .. }
                        if !steps.is_empty() =>
                    {
                        self.mode = NavMode::ModifyingTerrain;
                        self.plan = steps.into();
                        BehaviorStatus::Running
                    }
                    _ => {
                        emit_clean_stop(out);
                        if allow_place && !has_blocks {
                            BehaviorStatus::Failed(BehaviorFailure::NoBuildingBlocks)
                        } else {
                            BehaviorStatus::Failed(BehaviorFailure::Unreachable)
                        }
                    }
                }
            }
        }
    }
}

impl Behavior for GoTo {
    fn tick(&mut self, rt: &mut BotRuntime<'_>, out: &mut BotActionBuilder) -> BehaviorStatus {
        self.ticks += 1;
        if self.ticks > self.config.max_ticks {
            self.cancel(out);
            return BehaviorStatus::Failed(BehaviorFailure::Timeout);
        }

        let feet = BlockPos::from_f64(rt.state.x, rt.state.y, rt.state.z);
        let goal = *self
            .anchored_goal
            .get_or_insert_with(|| self.config.target.resolve(feet));

        if self.check_arrived(feet, goal, rt.state.on_ground, rt.state.in_water) {
            self.cancel(out);
            return BehaviorStatus::Succeeded;
        }

        // 1. Tick active basic action (after checking whether newly revealed fog invalidated the step).
        if let Some(mut action) = self.active_action.take() {
            if let Some(step) = self.active_step
                && self.looking_at_voxel.is_none()
                && self.step_invalidated(step, rt.fog)
            {
                action.abort(out);
                self.active_step = None;
                self.plan.clear();
                self.replans += 1;
                if self.replans > self.config.max_replans {
                    return BehaviorStatus::Failed(BehaviorFailure::Stuck);
                }
                return BehaviorStatus::Running;
            }

            let status = {
                let ctx = TickContext::new(rt.state, rt.fog);
                action.tick(&ctx, out)
            };

            match status {
                ActionStatus::Running => {
                    self.active_action = Some(action);
                    return BehaviorStatus::Running;
                }
                ActionStatus::Succeeded => {
                    if let Some(looked) = self.looking_at_voxel.take() {
                        self.last_looked_voxel = Some(looked);
                        // If the newly observed block invalidates our queued front step, drop plan & replan.
                        if let Some(&front) = self.plan.front()
                            && self.step_invalidated(front, rt.fog)
                        {
                            self.plan.clear();
                        }
                        return BehaviorStatus::Running;
                    }

                    if let Some(PathStep::OpenDoor { door, .. }) = self.active_step {
                        rt.fog.set(door.x, door.y, door.z, crate::vision::NavCell::Passable);
                        if rt.fog.get(door.x, door.y + 1, door.z).is_door() {
                            rt.fog
                                .set(door.x, door.y + 1, door.z, crate::vision::NavCell::Passable);
                        }
                    }
                    self.active_step = None;
                    if self.mode == NavMode::ScanningForRecovery {
                        self.mode = NavMode::Direct;
                    }
                    // Continue immediately into planning/next step if plan is empty, or next tick.
                    if !self.plan.is_empty() {
                        return BehaviorStatus::Running;
                    }
                }
                ActionStatus::Failed(ActionFailure::NoPlaceableBlock) => {
                    emit_clean_stop(out);
                    return BehaviorStatus::Failed(BehaviorFailure::NoBuildingBlocks);
                }
                ActionStatus::Failed(err) => {
                    self.active_step = None;
                    self.looking_at_voxel = None;
                    self.plan.clear();
                    self.replans += 1;
                    if self.replans > self.config.max_replans {
                        emit_clean_stop(out);
                        return BehaviorStatus::Failed(BehaviorFailure::ActionFailed(err));
                    }
                    return BehaviorStatus::Running;
                }
            }
        }

        // 2. If plan is empty, handle frontier completion or run A*.
        if self.plan.is_empty() {
            if let NavMode::ExploringFrontier { .. } = self.mode {
                self.mode = NavMode::ScanningForRecovery;
                self.active_action =
                    Some(BasicAction::ScanAround(ScanAround::full_horizon(rt.state.yaw)));
                return BehaviorStatus::Running;
            }

            let profile = self.base_profile();
            match rt
                .planner
                .plan(rt.fog, feet, goal, self.config.arrival_radius, &profile)
            {
                PlanResult::Complete { steps, .. } | PlanResult::Partial { steps, .. }
                    if !steps.is_empty() =>
                {
                    self.mode = NavMode::Direct;
                    self.scanned_for_escalation = false;
                    self.plan = steps.into();
                }
                _ => {
                    return self.escalate_when_unreachable(rt, feet, goal, out);
                }
            }
        }

        // 3. Pop next step and dispatch (enforcing Look-Before-You-Step on Unknown voxels).
        if let Some(next_step) = self.plan.pop_front() {
            if self.config.look_before_step
                && let Some(unknown_voxel) = self.unknown_voxel_for_step(next_step, rt.fog)
                && self.last_looked_voxel != Some(unknown_voxel)
            {
                self.plan.push_front(next_step);
                self.looking_at_voxel = Some(unknown_voxel);
                let mut look = BasicAction::LookAt(LookAt::block(unknown_voxel));
                let ctx = TickContext::new(rt.state, rt.fog);
                if look.tick(&ctx, out) == ActionStatus::Running {
                    self.active_action = Some(look);
                }
                return BehaviorStatus::Running;
            }

            self.last_looked_voxel = None;
            let mut action = self.action_for_step(next_step);
            let ctx = TickContext::new(rt.state, rt.fog);
            match action.tick(&ctx, out) {
                ActionStatus::Running => {
                    self.active_step = Some(next_step);
                    self.active_action = Some(action);
                }
                ActionStatus::Succeeded => {
                    if let PathStep::OpenDoor { door, .. } = next_step {
                        rt.fog.set(door.x, door.y, door.z, crate::vision::NavCell::Passable);
                        if rt.fog.get(door.x, door.y + 1, door.z).is_door() {
                            rt.fog
                                .set(door.x, door.y + 1, door.z, crate::vision::NavCell::Passable);
                        }
                    }
                    self.active_step = None;
                }
                ActionStatus::Failed(ActionFailure::NoPlaceableBlock) => {
                    emit_clean_stop(out);
                    return BehaviorStatus::Failed(BehaviorFailure::NoBuildingBlocks);
                }
                ActionStatus::Failed(err) => {
                    self.plan.clear();
                    self.replans += 1;
                    if self.replans > self.config.max_replans {
                        emit_clean_stop(out);
                        return BehaviorStatus::Failed(BehaviorFailure::ActionFailed(err));
                    }
                }
            }
        }

        BehaviorStatus::Running
    }

    fn cancel(&mut self, out: &mut BotActionBuilder) {
        if let Some(mut act) = self.active_action.take() {
            act.abort(out);
        } else {
            emit_clean_stop(out);
        }
        self.active_step = None;
        self.looking_at_voxel = None;
        self.plan.clear();
    }
}
