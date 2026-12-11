//! 0ms deterministic survival reflex guard wrapping behavior execution.

use crate::action::horizontal_yaw_to;
use crate::control::{BotActionBuilder, HeldAction, MovementInput};
use crate::ipc::proto::v1;
use crate::nav::BlockPos;
use crate::vision::FogOfWar;

/// High-priority survival condition that preempted the active behavior.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReflexAlert {
    InLava,
    Drowning,
    UnexpectedFall,
}

const CARDINALS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Evaluates immediate survival hazards and, if triggered, writes an emergency escape
/// frame into `out` and returns `Some(ReflexAlert)`.
pub fn check_survival_reflex(
    state: &v1::BotTickState,
    fog: &FogOfWar,
    out: &mut BotActionBuilder,
) -> Option<ReflexAlert> {
    // 1. Standing in lava: jump and scramble toward nearest known non-hazard standable block.
    if state.in_lava {
        let feet = BlockPos::from_f64(state.x, state.y, state.z);
        let escape_target = CARDINALS.into_iter().find_map(|(dx, dz)| {
            for dy in [0, 1] {
                let cand = feet.offset(dx, dy, dz);
                if fog.is_standable(cand.x, cand.y, cand.z)
                    && !fog.get(cand.x, cand.y, cand.z).is_hazard()
                {
                    return Some(cand.feet_center());
                }
            }
            None
        });
        let yaw = escape_target.and_then(|pt| horizontal_yaw_to([state.x, state.y, state.z], pt));
        let bot_id = out.bot_id();
        let mut builder = std::mem::replace(out, BotActionBuilder::new(bot_id))
            .attack(HeldAction::Stop)
            .use_item(HeldAction::Stop)
            .movement(MovementInput {
                forward: 1.0,
                strafe: 0.0,
                sneak: false,
                sprint: state.food > 6,
                jump: true,
            });
        if let Some(y) = yaw {
            builder = builder.look_at_angles(y, 0.0);
        }
        *out = builder;
        return Some(ReflexAlert::InLava);
    }

    // 2. Low oxygen in water: immediately surface.
    if state.in_water && state.air < 60 {
        let bot_id = out.bot_id();
        let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
        *out = prev
            .attack(HeldAction::Stop)
            .use_item(HeldAction::Stop)
            .movement(MovementInput {
                forward: 0.0,
                strafe: 0.0,
                sneak: false,
                sprint: false,
                jump: true,
            });
        return Some(ReflexAlert::Drowning);
    }

    // 3. High-velocity unexpected fall (> ~4 blocks): stop horizontal sprint/drift.
    if !state.on_ground && !state.in_water && !state.is_flying && state.vy < -0.75 {
        let bot_id = out.bot_id();
        let prev = std::mem::replace(out, BotActionBuilder::new(bot_id));
        *out = prev
            .stop_movement()
            .attack(HeldAction::Stop)
            .use_item(HeldAction::Stop);
        return Some(ReflexAlert::UnexpectedFall);
    }

    None
}
