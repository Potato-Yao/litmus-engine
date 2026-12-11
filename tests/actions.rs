use litmus_engine::action::{
    Action, ActionFailure, ActionStatus, BreakBlock, EdgePlaceBlock, JumpGap, MoveStraight,
    PillarUp, ScanAround, TickContext,
};
use litmus_engine::control::BotActionBuilder;
use litmus_engine::ipc::proto::v1;
use litmus_engine::nav::{BlockPos, GaitPolicy};
use litmus_engine::vision::{FogOfWar, NavCell};

fn base_state(x: f64, y: f64, z: f64) -> v1::BotTickState {
    v1::BotTickState {
        bot_id: 1,
        x,
        y,
        z,
        on_ground: true,
        food: 20,
        health: 20.0,
        max_health: 20.0,
        air: 300,
        is_alive: true,
        ..Default::default()
    }
}

fn with_hotbar(state: &mut v1::BotTickState, items: &[(i32, &str, u32)]) {
    state.inventory = Some(v1::InventoryState {
        selected_slot: 0,
        main_slots: items
            .iter()
            .map(|&(slot, id, count)| v1::ItemStackState {
                slot,
                item_id: id.to_string(),
                count,
                damage: 0,
                max_damage: 0,
            })
            .collect(),
        ..Default::default()
    });
}

/// Simple 20Hz mock physics step applying a `BotActionFrame` to `state`.
fn step_mock_physics(state: &mut v1::BotTickState, frame: &v1::BotActionFrame) {
    if frame.has_look {
        if frame.look_relative {
            state.yaw += frame.yaw;
            state.pitch = (state.pitch + frame.pitch).clamp(-90.0, 90.0);
        } else {
            state.yaw = frame.yaw;
            state.pitch = frame.pitch.clamp(-90.0, 90.0);
        }
    }
    if frame.has_movement {
        state.is_sneaking = frame.sneak;
        state.is_sprinting = frame.sprint && state.food > 6;
        let speed = if frame.sneak {
            0.065
        } else if state.is_sprinting {
            0.28
        } else {
            0.215
        };
        let yaw_rad = (state.yaw as f64).to_radians();
        let fx = -yaw_rad.sin();
        let fz = yaw_rad.cos();
        state.x += fx * (frame.forward as f64) * speed;
        state.z += fz * (frame.forward as f64) * speed;
        if frame.jump && state.on_ground {
            state.vy = 0.42;
            state.on_ground = false;
        }
    }
    if !state.on_ground {
        state.y += state.vy;
        state.vy -= 0.08;
        if state.y <= 64.0 {
            state.y = 64.0;
            state.vy = 0.0;
            state.on_ground = true;
        }
    }
}

#[test]
fn move_straight_sprint_jumps_respects_low_food_and_clears_sticky_inputs() {
    let fog = FogOfWar::new();
    let mut state = base_state(0.5, 64.0, 0.5);
    let mut action = MoveStraight::to_block(BlockPos::new(6, 64, 0), GaitPolicy::SprintJump);

    let mut saw_sprint_jump = false;
    let mut last_frame = None;
    let mut status = ActionStatus::Running;
    for _ in 0..80 {
        let mut out = BotActionBuilder::new(1);
        status = action.tick(&TickContext::new(&state, &fog), &mut out);
        let frame = out.build();
        if frame.sprint && frame.jump {
            saw_sprint_jump = true;
        }
        step_mock_physics(&mut state, &frame);
        last_frame = Some(frame);
        if status != ActionStatus::Running {
            break;
        }
    }

    assert_eq!(status, ActionStatus::Succeeded);
    assert!(saw_sprint_jump);
    // Final frame must clear sticky movement & held channels
    let stop = last_frame.unwrap();
    assert!(stop.has_movement);
    assert_eq!(stop.forward, 0.0);
    assert!(!stop.sprint);
    assert!(!stop.jump);

    // Low food (<= 6) downgrades SprintJump to Walk instead of trying to sprint
    let mut hungry = base_state(0.5, 64.0, 0.5);
    hungry.food = 6;
    let mut walk_action = MoveStraight::to_block(BlockPos::new(5, 64, 0), GaitPolicy::SprintJump);
    let mut out = BotActionBuilder::new(1);
    let st = walk_action.tick(&TickContext::new(&hungry, &fog), &mut out);
    assert_eq!(st, ActionStatus::Running);
    let frame = out.build();
    assert!(!frame.sprint);
    assert!(!frame.jump);
}

#[test]
fn jump_gap_executes_runway_jump_and_fails_on_pit_fall() {
    let fog = FogOfWar::new();
    let mut state = base_state(2.5, 64.0, 0.5);
    let mut jump = JumpGap::new(
        BlockPos::new(2, 64, 0),
        BlockPos::new(5, 64, 0),
        GaitPolicy::SprintJump,
    );

    let mut jumped = false;
    let mut status = ActionStatus::Running;
    for _ in 0..60 {
        let mut out = BotActionBuilder::new(1);
        status = jump.tick(&TickContext::new(&state, &fog), &mut out);
        let frame = out.build();
        if frame.jump {
            jumped = true;
        }
        step_mock_physics(&mut state, &frame);
        if status != ActionStatus::Running {
            break;
        }
    }
    assert!(jumped);
    assert_eq!(status, ActionStatus::Succeeded);

    // Falling into pit triggers Stuck failure immediately
    let mut fell = base_state(3.5, 61.5, 0.5);
    fell.on_ground = false;
    let mut jump2 = JumpGap::new(
        BlockPos::new(2, 64, 0),
        BlockPos::new(5, 64, 0),
        GaitPolicy::SprintJump,
    );
    let mut out = BotActionBuilder::new(1);
    assert_eq!(
        jump2.tick(&TickContext::new(&fell, &fog), &mut out),
        ActionStatus::Failed(ActionFailure::Stuck)
    );
}

#[test]
fn edge_place_block_bridges_and_rejects_missing_blocks() {
    let mut fog = FogOfWar::new();
    fog.set(0, 63, 0, NavCell::Solid);
    fog.set(1, 63, 0, NavCell::Passable);

    // Without placeable blocks in hotbar -> fails with NoPlaceableBlock
    let mut no_blocks = base_state(0.5, 64.0, 0.5);
    with_hotbar(&mut no_blocks, &[(0, "minecraft:iron_pickaxe", 1), (1, "minecraft:bread", 4)]);
    let mut act_fail = EdgePlaceBlock::new(
        BlockPos::new(0, 64, 0),
        BlockPos::new(1, 63, 0),
        Some(BlockPos::new(1, 64, 0)),
    );
    let mut out = BotActionBuilder::new(1);
    assert_eq!(
        act_fail.tick(&TickContext::new(&no_blocks, &fog), &mut out),
        ActionStatus::Failed(ActionFailure::NoPlaceableBlock)
    );

    // With cobblestone in slot 2 -> selects slot, sneaks to edge, places block, steps across
    let mut state = base_state(0.5, 64.0, 0.5);
    with_hotbar(&mut state, &[(0, "minecraft:iron_pickaxe", 1), (2, "minecraft:cobblestone", 32)]);
    let mut act = EdgePlaceBlock::new(
        BlockPos::new(0, 64, 0),
        BlockPos::new(1, 63, 0),
        Some(BlockPos::new(1, 64, 0)),
    );

    let mut placed_once = false;
    let mut status = ActionStatus::Running;
    for _ in 0..80 {
        let mut out = BotActionBuilder::new(1);
        status = act.tick(&TickContext::new(&state, &fog), &mut out);
        let frame = out.build();
        if frame.use_mode == v1::HeldActionMode::HeldActionOnce as i32 {
            placed_once = true;
            fog.set(1, 63, 0, NavCell::Solid);
        }
        step_mock_physics(&mut state, &frame);
        if status != ActionStatus::Running {
            break;
        }
    }
    assert!(placed_once);
    assert_eq!(status, ActionStatus::Succeeded);
    assert!(state.x >= 1.2);
}

#[test]
fn break_block_selects_tool_holds_attack_stops_on_clear_and_rejects_unbreakable() {
    let mut fog = FogOfWar::new();
    fog.set(2, 64, 0, NavCell::Unbreakable);
    let mut state = base_state(0.5, 64.0, 0.5);
    with_hotbar(&mut state, &[(3, "minecraft:iron_pickaxe", 1)]);

    let mut unbreakable = BreakBlock::new(BlockPos::new(2, 64, 0));
    let mut out = BotActionBuilder::new(1);
    assert_eq!(
        unbreakable.tick(&TickContext::new(&state, &fog), &mut out),
        ActionStatus::Failed(ActionFailure::TargetUnbreakable)
    );

    // Breakable solid block
    fog.set(2, 64, 0, NavCell::Solid);
    let mut breaker = BreakBlock::new(BlockPos::new(2, 64, 0));
    let mut saw_pickaxe = false;
    let mut saw_continuous_attack = false;
    let mut mining_ticks = 0u32;
    let mut status = ActionStatus::Running;
    let mut final_frame = None;

    for _ in 0..30 {
        let mut out = BotActionBuilder::new(1);
        status = breaker.tick(&TickContext::new(&state, &fog), &mut out);
        let frame = out.build();
        if frame.discrete_actions.iter().any(|d| {
            matches!(
                d.action,
                Some(v1::discrete_action::Action::SelectHotbarSlot(
                    v1::SelectHotbarSlot { slot: 3 }
                ))
            )
        }) {
            saw_pickaxe = true;
        }
        if frame.attack_mode == v1::HeldActionMode::HeldActionContinuous as i32 {
            saw_continuous_attack = true;
            mining_ticks += 1;
        } else if saw_continuous_attack {
            mining_ticks += 1;
        }
        if mining_ticks >= 5 {
            fog.set(2, 64, 0, NavCell::Passable);
        }
        step_mock_physics(&mut state, &frame);
        final_frame = Some(frame);
        if status != ActionStatus::Running {
            break;
        }
    }

    assert!(saw_pickaxe);
    assert!(saw_continuous_attack);
    assert_eq!(status, ActionStatus::Succeeded);
    assert_eq!(
        final_frame.unwrap().attack_mode,
        v1::HeldActionMode::HeldActionNone as i32
    );
}

#[test]
fn pillar_up_and_scan_around_complete_cleanly() {
    let fog = FogOfWar::new();
    let mut state = base_state(0.5, 64.0, 0.5);
    with_hotbar(&mut state, &[(0, "minecraft:dirt", 16)]);

    let mut pillar = PillarUp::new(BlockPos::new(0, 64, 0));
    let mut floor_y = 64.0;
    let mut status = ActionStatus::Running;
    for _ in 0..40 {
        let mut out = BotActionBuilder::new(1);
        status = pillar.tick(&TickContext::new(&state, &fog), &mut out);
        let frame = out.build();
        if frame.use_mode == v1::HeldActionMode::HeldActionOnce as i32 && state.y >= 64.55 {
            floor_y = 65.0;
        }
        step_mock_physics(&mut state, &frame);
        if state.y <= floor_y && floor_y > 64.0 {
            state.y = floor_y;
            state.vy = 0.0;
            state.on_ground = true;
        }
        if status != ActionStatus::Running {
            break;
        }
    }
    assert_eq!(status, ActionStatus::Succeeded);
    assert_eq!(state.y, 65.0);

    // ScanAround completes full 360 sweep
    let mut scan = ScanAround::full_horizon(0.0);
    let mut scan_status = ActionStatus::Running;
    for _ in 0..30 {
        let mut out = BotActionBuilder::new(1);
        scan_status = scan.tick(&TickContext::new(&state, &fog), &mut out);
        let frame = out.build();
        step_mock_physics(&mut state, &frame);
        if scan_status != ActionStatus::Running {
            break;
        }
    }
    assert_eq!(scan_status, ActionStatus::Succeeded);
}
