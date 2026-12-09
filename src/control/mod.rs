//! Typed bot action builders and aiming helpers for `litmus-server`'s `BotActionFrame`.

use crate::ipc::proto::v1;

/// Movement axes and posture flags for a single tick.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MovementInput {
    /// Forward/backward throttle in `[-1.0, 1.0]`.
    pub forward: f32,
    /// Left/right strafe throttle in `[-1.0, 1.0]`.
    pub strafe: f32,
    pub sneak: bool,
    pub sprint: bool,
    pub jump: bool,
}

impl MovementInput {
    /// Returns a zeroed movement input that stops locomotion and clears posture flags.
    #[inline]
    pub const fn stop() -> Self {
        Self {
            forward: 0.0,
            strafe: 0.0,
            sneak: false,
            sprint: false,
            jump: false,
        }
    }

    /// Returns a copy with `forward` and `strafe` clamped to `[-1.0, 1.0]` (non-finite -> `0.0`).
    #[inline]
    pub fn clamped(self) -> Self {
        Self {
            forward: clamp_unit(self.forward),
            strafe: clamp_unit(self.strafe),
            sneak: self.sneak,
            sprint: self.sprint,
            jump: self.jump,
        }
    }
}

/// Camera look directive for a bot action frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LookCommand {
    /// Sets absolute Minecraft `(yaw, pitch)` in degrees.
    Absolute { yaw: f32, pitch: f32 },
    /// Turns relative to the bot's current orientation by `(dyaw, dpitch)` degrees.
    Relative { dyaw: f32, dpitch: f32 },
}

/// Computes Minecraft `(yaw_deg, pitch_deg)` to look from `eye` toward `target`.
///
/// Matches `vision::CameraBasis` conventions:
/// - `yaw = 0°` faces `+Z` (South), `yaw = 90°` faces `-X` (West)
/// - `pitch = -90°` looks straight up (`+Y`), `pitch = +90°` looks straight down (`-Y`)
///
/// Returns `None` if any coordinate is non-finite or `eye == target`.
pub fn look_angles_to(eye: [f64; 3], target: [f64; 3]) -> Option<(f32, f32)> {
    if !eye.iter().all(|v| v.is_finite()) || !target.iter().all(|v| v.is_finite()) {
        return None;
    }
    let dx = target[0] - eye[0];
    let dy = target[1] - eye[1];
    let dz = target[2] - eye[2];
    if dx == 0.0 && dy == 0.0 && dz == 0.0 {
        return None;
    }

    let horiz = dx.hypot(dz);
    let yaw = (-dx).atan2(dz).to_degrees() as f32;
    let pitch = ((-dy).atan2(horiz).to_degrees() as f32).clamp(-90.0, 90.0);
    Some((yaw, pitch))
}

/// Held action mode for `attack` and `use_item` channels.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HeldAction {
    /// Leave the server's current Carpet action state unchanged.
    #[default]
    Unchanged,
    /// Stop any active continuous/interval action (`HELD_ACTION_NONE`).
    Stop,
    /// Trigger the action once on this tick (`HELD_ACTION_ONCE`).
    Once,
    /// Hold the action continuously until stopped (`HELD_ACTION_CONTINUOUS`).
    Continuous,
    /// Repeat the action every `n` ticks (`HELD_ACTION_INTERVAL`, clamped to `>= 1`).
    Interval(u32),
}

impl HeldAction {
    fn to_proto(self) -> (i32, u32) {
        match self {
            Self::Unchanged => (v1::HeldActionMode::HeldActionUnchanged as i32, 0),
            Self::Stop => (v1::HeldActionMode::HeldActionNone as i32, 0),
            Self::Once => (v1::HeldActionMode::HeldActionOnce as i32, 0),
            Self::Continuous => (v1::HeldActionMode::HeldActionContinuous as i32, 0),
            Self::Interval(ticks) => (
                v1::HeldActionMode::HeldActionInterval as i32,
                ticks.max(1),
            ),
        }
    }
}

/// Ergonomic builder for a `v1::BotActionFrame` covering movement, look, held actions,
/// and all discrete server-side bot actions.
#[derive(Clone, Debug, PartialEq)]
pub struct BotActionBuilder {
    bot_id: u32,
    movement: Option<MovementInput>,
    look: Option<LookCommand>,
    attack: HeldAction,
    use_item: HeldAction,
    discrete_actions: Vec<v1::DiscreteAction>,
}

impl BotActionBuilder {
    /// Creates an empty action builder targeting `bot_id`.
    pub fn new(bot_id: u32) -> Self {
        Self {
            bot_id,
            movement: None,
            look: None,
            attack: HeldAction::Unchanged,
            use_item: HeldAction::Unchanged,
            discrete_actions: Vec::new(),
        }
    }

    /// Returns the target `bot_id`.
    #[inline]
    pub const fn bot_id(&self) -> u32 {
        self.bot_id
    }

    /// Returns `true` if no movement, look, held action, or discrete action has been set.
    pub fn is_empty(&self) -> bool {
        self.movement.is_none()
            && self.look.is_none()
            && self.attack == HeldAction::Unchanged
            && self.use_item == HeldAction::Unchanged
            && self.discrete_actions.is_empty()
    }

    /// Sets locomotion axes and posture flags (clamping `forward` and `strafe` to `[-1.0, 1.0]`).
    pub fn movement(mut self, input: MovementInput) -> Self {
        self.movement = Some(input.clamped());
        self
    }

    /// Clears movement axes and posture flags on the server.
    pub fn stop_movement(self) -> Self {
        self.movement(MovementInput::stop())
    }

    /// Sets a raw [`LookCommand`].
    pub fn look(mut self, cmd: LookCommand) -> Self {
        self.look = Some(match cmd {
            LookCommand::Absolute { yaw, pitch } => LookCommand::Absolute {
                yaw: finite_or_zero(yaw),
                pitch: finite_or_zero(pitch).clamp(-90.0, 90.0),
            },
            LookCommand::Relative { dyaw, dpitch } => LookCommand::Relative {
                dyaw: finite_or_zero(dyaw),
                dpitch: finite_or_zero(dpitch),
            },
        });
        self
    }

    /// Sets an absolute Minecraft `(yaw, pitch)` in degrees (clamping pitch to `[-90.0, 90.0]`).
    pub fn look_at_angles(self, yaw: f32, pitch: f32) -> Self {
        self.look(LookCommand::Absolute { yaw, pitch })
    }

    /// Turns relative to the current look angles by `(dyaw, dpitch)` degrees.
    pub fn turn(self, dyaw: f32, dpitch: f32) -> Self {
        self.look(LookCommand::Relative { dyaw, dpitch })
    }

    /// Aims directly from `eye` toward `target`. No-op if `eye == target` or non-finite.
    pub fn look_at_point(self, eye: [f64; 3], target: [f64; 3]) -> Self {
        if let Some((yaw, pitch)) = look_angles_to(eye, target) {
            self.look_at_angles(yaw, pitch)
        } else {
            self
        }
    }

    /// Configures the `attack` held action channel.
    pub fn attack(mut self, action: HeldAction) -> Self {
        self.attack = action;
        self
    }

    /// Configures the `use_item` held action channel.
    pub fn use_item(mut self, action: HeldAction) -> Self {
        self.use_item = action;
        self
    }

    /// Selects hotbar slot `0..=8` (values `> 8` are clamped to `8`).
    pub fn select_hotbar_slot(self, slot: u32) -> Self {
        self.discrete_action(v1::discrete_action::Action::SelectHotbarSlot(
            v1::SelectHotbarSlot {
                slot: slot.min(8),
            },
        ))
    }

    /// Drops one item (`all_stack = false`) or the entire stack (`all_stack = true`) from the active hotbar slot.
    pub fn drop_item(self, all_stack: bool) -> Self {
        self.discrete_action(v1::discrete_action::Action::DropItem(v1::DropItem {
            all_stack,
        }))
    }

    /// Swaps main-hand and off-hand items.
    pub fn swap_hands(self) -> Self {
        self.discrete_action(v1::discrete_action::Action::SwapHands(v1::SwapHands {}))
    }

    /// Mounts a nearby rideable entity.
    pub fn mount(self, only_riders: bool) -> Self {
        self.discrete_action(v1::discrete_action::Action::Mount(v1::MountAction {
            only_riders,
        }))
    }

    /// Dismounts the currently ridden entity.
    pub fn dismount(self) -> Self {
        self.discrete_action(v1::discrete_action::Action::Dismount(
            v1::DismountAction {},
        ))
    }

    /// Clicks a slot in an open container menu.
    pub fn click_container_slot(
        self,
        container_id: i32,
        slot: i32,
        button: i32,
        click_type: v1::ContainerClickType,
    ) -> Self {
        self.discrete_action(v1::discrete_action::Action::ClickContainerSlot(
            v1::ClickContainerSlot {
                container_id,
                slot,
                button,
                click_type: click_type as i32,
            },
        ))
    }

    /// Closes the currently open container menu.
    pub fn close_container(self) -> Self {
        self.discrete_action(v1::discrete_action::Action::CloseContainer(
            v1::CloseContainer {},
        ))
    }

    /// Broadcasts a chat message as the bot.
    pub fn send_chat(self, text: impl Into<String>) -> Self {
        self.discrete_action(v1::discrete_action::Action::SendChat(v1::SendChat {
            text: text.into(),
        }))
    }

    /// Executes a Minecraft command as the bot.
    pub fn run_command(self, command: impl Into<String>) -> Self {
        self.discrete_action(v1::discrete_action::Action::RunCommand(v1::RunCommand {
            command: command.into(),
        }))
    }

    /// Respawns the bot if it is currently dead.
    pub fn respawn(self) -> Self {
        self.discrete_action(v1::discrete_action::Action::Respawn(v1::RespawnAction {}))
    }

    /// Stops all active Carpet actions on the bot.
    pub fn stop_all(self) -> Self {
        self.discrete_action(v1::discrete_action::Action::StopAll(v1::StopAllActions {}))
    }

    /// Appends a raw protobuf discrete action.
    pub fn discrete_action(mut self, action: v1::discrete_action::Action) -> Self {
        self.discrete_actions.push(v1::DiscreteAction {
            action: Some(action),
        });
        self
    }

    /// Builds the wire-ready [`v1::BotActionFrame`].
    pub fn build(self) -> v1::BotActionFrame {
        self.into()
    }
}

impl From<&BotActionBuilder> for v1::BotActionFrame {
    fn from(builder: &BotActionBuilder) -> Self {
        let (has_movement, forward, strafe, sneak, sprint, jump) = match builder.movement {
            Some(m) => (true, m.forward, m.strafe, m.sneak, m.sprint, m.jump),
            None => (false, 0.0, 0.0, false, false, false),
        };
        let (has_look, yaw, pitch, look_relative) = match builder.look {
            Some(LookCommand::Absolute { yaw, pitch }) => (true, yaw, pitch, false),
            Some(LookCommand::Relative { dyaw, dpitch }) => (true, dyaw, dpitch, true),
            None => (false, 0.0, 0.0, false),
        };
        let (attack_mode, attack_interval) = builder.attack.to_proto();
        let (use_mode, use_interval) = builder.use_item.to_proto();

        v1::BotActionFrame {
            bot_id: builder.bot_id,
            has_movement,
            forward,
            strafe,
            sneak,
            sprint,
            jump,
            has_look,
            yaw,
            pitch,
            look_relative,
            attack_mode,
            attack_interval,
            use_mode,
            use_interval,
            discrete_actions: builder.discrete_actions.clone(),
        }
    }
}

impl From<BotActionBuilder> for v1::BotActionFrame {
    fn from(builder: BotActionBuilder) -> Self {
        let (has_movement, forward, strafe, sneak, sprint, jump) = match builder.movement {
            Some(m) => (true, m.forward, m.strafe, m.sneak, m.sprint, m.jump),
            None => (false, 0.0, 0.0, false, false, false),
        };
        let (has_look, yaw, pitch, look_relative) = match builder.look {
            Some(LookCommand::Absolute { yaw, pitch }) => (true, yaw, pitch, false),
            Some(LookCommand::Relative { dyaw, dpitch }) => (true, dyaw, dpitch, true),
            None => (false, 0.0, 0.0, false),
        };
        let (attack_mode, attack_interval) = builder.attack.to_proto();
        let (use_mode, use_interval) = builder.use_item.to_proto();

        v1::BotActionFrame {
            bot_id: builder.bot_id,
            has_movement,
            forward,
            strafe,
            sneak,
            sprint,
            jump,
            has_look,
            yaw,
            pitch,
            look_relative,
            attack_mode,
            attack_interval,
            use_mode,
            use_interval,
            discrete_actions: builder.discrete_actions,
        }
    }
}

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    finite_or_zero(v).clamp(-1.0, 1.0)
}
