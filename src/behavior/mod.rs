//! Agent-level behaviors, runner, and 0ms survival reflex guard.
//!
//! A [`Behavior`] is the basic operating unit assigned by an agent. It coordinates
//! `FogOfWar`, `NavPlanner`, and Stage 3 basic actions under configurable policies.

pub mod navigate;
pub mod reflex;

pub use navigate::{GoTo, GoToConfig};
pub use reflex::{ReflexAlert, check_survival_reflex};

use crate::action::{ActionFailure, emit_clean_stop};
use crate::control::BotActionBuilder;
use crate::ipc::proto::v1;
use crate::nav::{BlockPos, NavPlanner};
use crate::vision::FogOfWar;

/// Destination coordinate accepted by navigation behaviors.
///
/// [`TargetPos::Relative`] is anchored to a fixed world [`BlockPos`] on the first tick
/// so replanning never causes goal drift.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TargetPos {
    Absolute(BlockPos),
    Relative([i32; 3]),
}

impl TargetPos {
    #[inline]
    pub const fn resolve(self, origin: BlockPos) -> BlockPos {
        match self {
            Self::Absolute(pos) => pos,
            Self::Relative([dx, dy, dz]) => origin.offset(dx, dy, dz),
        }
    }
}

/// Three-tier obstacle recovery policy when simple movement cannot reach the destination.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ObstaclePolicy {
    /// Tier 1: Terminate immediately when no walkable path exists.
    #[default]
    DirectOnly,
    /// Tier 2: Scan around and walk to nearby unexplored frontier viewpoints within
    /// `max_radius` to find a non-destructive detour; terminate if none succeeds.
    ExploreDetour { max_radius: u16, max_frontiers: u16 },
    /// Tier 3: Try direct movement (and optional quick local scan) first, then allow
    /// placing/breaking blocks within `max_edits` to forge a path.
    ModifyTerrain {
        allow_place: bool,
        allow_break: bool,
        max_edits: u16,
        explore_first_radius: u16,
    },
}

/// Structured failure reason returned by a [`Behavior`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BehaviorFailure {
    Unreachable,
    BlockedAfterExplore,
    NoBuildingBlocks,
    ActionFailed(ActionFailure),
    Stuck,
    Timeout,
    InterruptedByReflex(ReflexAlert),
    Cancelled,
}

/// Per-tick status of a [`Behavior`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BehaviorStatus {
    Running,
    Succeeded,
    Failed(BehaviorFailure),
}

/// Per-tick mutable runtime context passed to a [`Behavior`].
pub struct BotRuntime<'a> {
    pub state: &'a v1::BotTickState,
    pub fog: &'a mut FogOfWar,
    pub planner: &'a mut NavPlanner,
}

impl<'a> BotRuntime<'a> {
    pub fn new(
        state: &'a v1::BotTickState,
        fog: &'a mut FogOfWar,
        planner: &'a mut NavPlanner,
    ) -> Self {
        Self {
            state,
            fog,
            planner,
        }
    }
}

/// Core trait implemented by all agent-facing behaviors.
pub trait Behavior {
    fn tick(&mut self, rt: &mut BotRuntime<'_>, out: &mut BotActionBuilder) -> BehaviorStatus;
    fn cancel(&mut self, out: &mut BotActionBuilder);
}

/// Runs one active [`Behavior`] per bot with tactile fog updates, clean switching,
/// and an optional 0ms survival reflex guard.
#[derive(Debug)]
pub struct BehaviorRunner<B: Behavior> {
    bot_id: u32,
    active: Option<B>,
    reflex_enabled: bool,
}

impl<B: Behavior> BehaviorRunner<B> {
    pub const fn new(bot_id: u32) -> Self {
        Self {
            bot_id,
            active: None,
            reflex_enabled: true,
        }
    }

    pub fn set_reflex_enabled(&mut self, enabled: bool) {
        self.reflex_enabled = enabled;
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    #[inline]
    pub fn active(&self) -> Option<&B> {
        self.active.as_ref()
    }

    /// Replaces any currently running behavior, cleanly cancelling the previous one.
    pub fn set_behavior(&mut self, behavior: B) -> BotActionBuilder {
        let mut out = BotActionBuilder::new(self.bot_id);
        if let Some(mut prev) = self.active.take() {
            prev.cancel(&mut out);
        }
        self.active = Some(behavior);
        out
    }

    /// Cancels the active behavior and emits a clean stop frame.
    pub fn cancel(&mut self) -> BotActionBuilder {
        let mut out = BotActionBuilder::new(self.bot_id);
        if let Some(mut prev) = self.active.take() {
            prev.cancel(&mut out);
        } else {
            emit_clean_stop(&mut out);
        }
        out
    }

    /// Advances the runner by one 20Hz tick.
    pub fn tick(&mut self, rt: &mut BotRuntime<'_>) -> (Option<BehaviorStatus>, BotActionBuilder) {
        let mut out = BotActionBuilder::new(self.bot_id);
        let feet = BlockPos::from_f64(rt.state.x, rt.state.y, rt.state.z);
        rt.fog.record_bot_contact(
            feet.x,
            feet.y,
            feet.z,
            rt.state.on_ground,
            rt.state.in_water,
            rt.state.in_lava,
        );

        if self.reflex_enabled
            && let Some(alert) = check_survival_reflex(rt.state, rt.fog, &mut out)
        {
            // Drop active behavior without overwriting the reflex escape frame.
            self.active = None;
            return (
                Some(BehaviorStatus::Failed(
                    BehaviorFailure::InterruptedByReflex(alert),
                )),
                out,
            );
        }

        let Some(mut behavior) = self.active.take() else {
            return (None, out);
        };

        let status = behavior.tick(rt, &mut out);
        if status == BehaviorStatus::Running {
            self.active = Some(behavior);
        }
        (Some(status), out)
    }
}
