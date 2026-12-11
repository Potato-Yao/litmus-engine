//! Camera orientation and active-vision scanning actions (`LookAt`, `ScanAround`).

use crate::action::{Action, ActionFailure, ActionStatus, TickContext, angle_diff_deg};
use crate::control::{BotActionBuilder, look_angles_to};
use crate::nav::BlockPos;

/// Target orientation for [`LookAt`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LookTarget {
    Point([f64; 3]),
    Angles { yaw: f32, pitch: f32 },
}

/// Aims the bot's camera at a point or `(yaw, pitch)` and optionally dwells for `settle_ticks`
/// so server raycast and DDA vision update before proceeding.
#[derive(Clone, Debug)]
pub struct LookAt {
    pub target: LookTarget,
    pub tolerance_deg: f32,
    pub settle_ticks: u8,
    pub max_ticks: u32,
    ticks: u32,
    settled: u8,
}

impl LookAt {
    pub fn point(point: [f64; 3]) -> Self {
        Self {
            target: LookTarget::Point(point),
            tolerance_deg: 2.5,
            settle_ticks: 1,
            max_ticks: 15,
            ticks: 0,
            settled: 0,
        }
    }

    pub fn block(pos: BlockPos) -> Self {
        Self::point(pos.voxel_center())
    }

    pub fn angles(yaw: f32, pitch: f32) -> Self {
        Self {
            target: LookTarget::Angles { yaw, pitch },
            tolerance_deg: 2.5,
            settle_ticks: 1,
            max_ticks: 15,
            ticks: 0,
            settled: 0,
        }
    }
}

impl Action for LookAt {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        self.ticks += 1;
        let (target_yaw, target_pitch) = match self.target {
            LookTarget::Angles { yaw, pitch } => (yaw, pitch.clamp(-90.0, 90.0)),
            LookTarget::Point(pt) => {
                let Some(angles) = look_angles_to(ctx.eye_pos(), pt) else {
                    return ActionStatus::Succeeded;
                };
                angles
            }
        };

        let bot_id = out.bot_id();
        let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
        *out = prev.look_at_angles(target_yaw, target_pitch);

        let dyaw = angle_diff_deg(ctx.state.yaw, target_yaw).abs();
        let dpitch = (ctx.state.pitch - target_pitch).abs();

        if dyaw <= self.tolerance_deg && dpitch <= self.tolerance_deg {
            self.settled += 1;
            if self.settled >= self.settle_ticks {
                return ActionStatus::Succeeded;
            }
        } else {
            self.settled = 0;
        }

        if self.ticks > self.max_ticks {
            ActionStatus::Failed(ActionFailure::Timeout)
        } else {
            ActionStatus::Running
        }
    }
}

/// Sweeps the camera across a list of `(yaw, pitch)` viewpoints to populate `FogOfWar`.
#[derive(Clone, Debug)]
pub struct ScanAround {
    viewpoints: Vec<(f32, f32)>,
    index: usize,
    dwell_ticks: u8,
    dwell_count: u8,
    ticks: u32,
    max_ticks: u32,
}

impl ScanAround {
    /// Creates a custom camera sweep.
    pub fn new(viewpoints: Vec<(f32, f32)>, dwell_ticks: u8) -> Self {
        let max_ticks = (viewpoints.len() as u32).saturating_mul(dwell_ticks.max(1) as u32 + 6) + 10;
        Self {
            viewpoints,
            index: 0,
            dwell_ticks: dwell_ticks.max(1),
            dwell_count: 0,
            ticks: 0,
            max_ticks,
        }
    }

    /// Standard 360-degree horizon sweep centered on `base_yaw` (slightly pitched down to reveal ground).
    pub fn full_horizon(base_yaw: f32) -> Self {
        let offsets = [0.0, 72.0, -72.0, 144.0, -144.0];
        let vps = offsets
            .into_iter()
            .map(|off| (base_yaw + off, 12.0))
            .collect();
        Self::new(vps, 2)
    }
}

impl Action for ScanAround {
    fn tick(&mut self, ctx: &TickContext<'_>, out: &mut BotActionBuilder) -> ActionStatus {
        if self.index >= self.viewpoints.len() {
            return ActionStatus::Succeeded;
        }
        self.ticks += 1;
        if self.ticks > self.max_ticks {
            return ActionStatus::Failed(ActionFailure::Timeout);
        }

        let (yaw, pitch) = self.viewpoints[self.index];
        let bot_id = out.bot_id();
        let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
        *out = prev.stop_movement().look_at_angles(yaw, pitch);

        let dyaw = angle_diff_deg(ctx.state.yaw, yaw).abs();
        let dpitch = (ctx.state.pitch - pitch).abs();
        if dyaw <= 4.0 && dpitch <= 4.0 {
            self.dwell_count += 1;
            if self.dwell_count >= self.dwell_ticks {
                self.index += 1;
                self.dwell_count = 0;
                if self.index >= self.viewpoints.len() {
                    return ActionStatus::Succeeded;
                }
            }
        }
        ActionStatus::Running
    }
}
