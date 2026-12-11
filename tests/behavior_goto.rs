use std::collections::HashMap;

use litmus_engine::behavior::{
    BehaviorFailure, BehaviorRunner, BehaviorStatus, BotRuntime, GoTo, GoToConfig, ObstaclePolicy,
    ReflexAlert, TargetPos,
};
use litmus_engine::ipc::proto::v1;
use litmus_engine::nav::{BlockPos, GaitPolicy, NavPlanner};
use litmus_engine::vision::{CameraBasis, FogOfWar, NavCell};

/// Lightweight 3D ground-truth voxel world + vision + physics harness for end-to-end behavior tests.
struct SimWorld {
    blocks: HashMap<BlockPos, NavCell>,
    state: v1::BotTickState,
    fog: FogOfWar,
    planner: NavPlanner,
    break_progress: HashMap<BlockPos, u32>,
    attack_continuous: bool,
}

impl SimWorld {
    fn new(start: BlockPos) -> Self {
        Self {
            blocks: HashMap::new(),
            state: v1::BotTickState {
                bot_id: 1,
                x: start.x as f64 + 0.5,
                y: start.y as f64,
                z: start.z as f64 + 0.5,
                yaw: -90.0, // facing +X
                pitch: 0.0,
                on_ground: true,
                food: 20,
                health: 20.0,
                max_health: 20.0,
                air: 300,
                is_alive: true,
                ..Default::default()
            },
            fog: FogOfWar::new(),
            planner: NavPlanner::new(),
            break_progress: HashMap::new(),
            attack_continuous: false,
        }
    }

    fn set_block(&mut self, pos: BlockPos, cell: NavCell) {
        self.blocks.insert(pos, cell);
    }

    fn floor_top_under(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        let fy = (y - 0.05).floor() as i32;
        for ox in [-0.28, 0.28] {
            for oz in [-0.28, 0.28] {
                let b = BlockPos::new((x + ox).floor() as i32, fy, (z + oz).floor() as i32);
                if self.get_truth(b).is_standable_floor() {
                    return Some((fy + 1) as f64);
                }
            }
        }
        None
    }

    fn get_truth(&self, pos: BlockPos) -> NavCell {
        self.blocks.get(&pos).copied().unwrap_or(NavCell::Passable)
    }

    fn fill_floor(&mut self, xs: std::ops::RangeInclusive<i32>, zs: std::ops::RangeInclusive<i32>, y: i32) {
        for x in xs {
            for z in zs.clone() {
                self.set_block(BlockPos::new(x, y, z), NavCell::Solid);
            }
        }
    }

    fn give_hotbar(&mut self, items: &[(i32, &str, u32)]) {
        self.state.inventory = Some(v1::InventoryState {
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

    /// Simulates vision rays in a 90°×60° cone from the bot's eye, populating `self.fog`
    /// without revealing blocks occluded behind solids.
    fn update_vision(&mut self, max_dist: f32) {
        let eye = [
            self.state.x as f32,
            (self.state.y + 1.62) as f32,
            self.state.z as f32,
        ];
        let basis = CameraBasis::from_mc_degrees(self.state.yaw, self.state.pitch);
        let steps_u = 19;
        let steps_v = 11;
        for j in 0..steps_v {
            let v = 1.0 - 2.0 * (j as f32 + 0.5) / (steps_v as f32);
            for i in 0..steps_u {
                let u = 2.0 * (i as f32 + 0.5) / (steps_u as f32) - 1.0;
                let rx = u * 1.0; // ~90 deg horiz
                let ry = v * 0.65; // ~66 deg vert
                let dx = rx * basis.right[0] + ry * basis.up[0] + basis.forward[0];
                let dy = rx * basis.right[1] + ry * basis.up[1] + basis.forward[1];
                let dz = rx * basis.right[2] + ry * basis.up[2] + basis.forward[2];
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                let dir = [dx / len, dy / len, dz / len];

                let mut t = 0.2f32;
                while t <= max_dist {
                    let bx = (eye[0] + dir[0] * t).floor() as i32;
                    let by = (eye[1] + dir[1] * t).floor() as i32;
                    let bz = (eye[2] + dir[2] * t).floor() as i32;
                    let pos = BlockPos::new(bx, by, bz);
                    let truth = self.get_truth(pos);
                    self.fog.set(bx, by, bz, truth);
                    if truth.blocks_movement() || truth.is_hazard() {
                        break;
                    }
                    t += 0.35;
                }
            }
        }
    }

    /// Applies one `BotActionFrame` to mock physics + block placement/breaking.
    fn apply_frame(&mut self, frame: &v1::BotActionFrame) {
        if frame.has_look {
            if frame.look_relative {
                self.state.yaw += frame.yaw;
                self.state.pitch = (self.state.pitch + frame.pitch).clamp(-90.0, 90.0);
            } else {
                self.state.yaw = frame.yaw;
                self.state.pitch = frame.pitch.clamp(-90.0, 90.0);
            }
        }

        // Raycast along current look direction for block break / place
        let eye_h = litmus_engine::ipc::bot_eye_height(&self.state.pose, self.state.is_sneaking) as f64;
        let eye = [self.state.x, self.state.y + eye_h, self.state.z];
        let basis = CameraBasis::from_mc_degrees(self.state.yaw, self.state.pitch);
        let mut hit_block: Option<(BlockPos, BlockPos)> = None;
        let mut prev_pos = BlockPos::from_f64(eye[0], eye[1], eye[2]);
        let mut t = 0.15f64;
        while t <= 4.5 {
            let p = BlockPos::from_f64(
                eye[0] + basis.forward[0] as f64 * t,
                eye[1] + basis.forward[1] as f64 * t,
                eye[2] + basis.forward[2] as f64 * t,
            );
            if self.get_truth(p).blocks_movement() {
                hit_block = Some((p, prev_pos));
                break;
            }
            prev_pos = p;
            t += 0.12;
        }

        // Track Carpet's sticky attack_mode across ticks
        if frame.attack_mode == v1::HeldActionMode::HeldActionContinuous as i32 {
            self.attack_continuous = true;
        } else if frame.attack_mode == v1::HeldActionMode::HeldActionNone as i32 {
            self.attack_continuous = false;
        }

        // Handle block breaking
        if self.attack_continuous
            && let Some((target, _)) = hit_block
            && self.get_truth(target) != NavCell::Unbreakable
        {
            let count = self.break_progress.entry(target).or_insert(0);
            *count += 1;
            if *count >= 4 {
                self.set_block(target, NavCell::Passable);
                self.fog.set(target.x, target.y, target.z, NavCell::Passable);
                self.break_progress.remove(&target);
            }
        }

        // Handle block placement
        if frame.use_mode == v1::HeldActionMode::HeldActionOnce as i32
            && let Some((_support, place_pos)) = hit_block
        {
            self.set_block(place_pos, NavCell::Solid);
            self.fog
                .set(place_pos.x, place_pos.y, place_pos.z, NavCell::Solid);
        }

        // Handle movement + collision + gravity
        if frame.has_movement {
            self.state.is_sneaking = frame.sneak;
            self.state.is_sprinting = frame.sprint && self.state.food > 6;
            let speed = if frame.sneak {
                0.08
            } else if self.state.is_sprinting {
                0.28
            } else {
                0.21
            };
            let yaw_rad = (self.state.yaw as f64).to_radians();
            let nx = self.state.x + (-yaw_rad.sin()) * (frame.forward as f64) * speed;
            let nz = self.state.z + (yaw_rad.cos()) * (frame.forward as f64) * speed;
            let next_block = BlockPos::from_f64(nx, self.state.y, nz);

            // Prevent walking through solid walls
            let blocked = self.get_truth(next_block).blocks_movement()
                || self.get_truth(next_block.offset(0, 1, 0)).blocks_movement();
            // Sneak edge-clamp models Minecraft's 0.30 hitbox half-width overhang.
            let sneak_clamped = frame.sneak
                && self.state.on_ground
                && self.floor_top_under(nx, self.state.y, nz).is_none();

            if !blocked && !sneak_clamped {
                self.state.x = nx;
                self.state.z = nz;
            }
            if frame.jump && self.state.on_ground {
                self.state.vy = 0.42;
                self.state.on_ground = false;
            }
        }

        // Gravity & ground check (with hitbox support and solid floor snapping)
        if !self.state.on_ground
            || self
                .floor_top_under(self.state.x, self.state.y, self.state.z)
                .is_none()
        {
            self.state.y += self.state.vy;
            self.state.vy -= 0.08;
            if self.state.vy <= 0.0
                && let Some(top_y) = self.floor_top_under(self.state.x, self.state.y, self.state.z)
                && self.state.y <= top_y
            {
                self.state.y = top_y;
                self.state.vy = 0.0;
                self.state.on_ground = true;
            } else {
                self.state.on_ground = false;
            }
        }
    }

    fn run_goto(&mut self, config: GoToConfig, max_ticks: usize) -> BehaviorStatus {
        let mut runner = BehaviorRunner::new(1);
        runner.set_behavior(GoTo::new(config));
        let mut last_status = BehaviorStatus::Running;

        for _ in 0..max_ticks {
            self.update_vision(16.0);
            let (status, out) = {
                let mut rt = BotRuntime::new(&self.state, &mut self.fog, &mut self.planner);
                runner.tick(&mut rt)
            };
            let frame = out.build();
            self.apply_frame(&frame);
            if let Some(st) = status {
                last_status = st;
                if st != BehaviorStatus::Running {
                    break;
                }
            }
        }
        last_status
    }
}

#[test]
fn goto_anchors_relative_target_and_reaches_open_destination() {
    let mut world = SimWorld::new(BlockPos::new(0, 64, 0));
    world.fill_floor(-2..=15, -3..=3, 63);

    let cfg = GoToConfig::new(
        TargetPos::Relative([10, 0, 0]),
        GaitPolicy::SprintJump,
        ObstaclePolicy::DirectOnly,
    );
    let status = world.run_goto(cfg, 250);
    assert_eq!(status, BehaviorStatus::Succeeded);
    assert_eq!(
        BlockPos::from_f64(world.state.x, world.state.y, world.state.z),
        BlockPos::new(10, 64, 0)
    );
}

#[test]
fn goto_direct_only_terminates_immediately_on_sealed_wall() {
    let mut world = SimWorld::new(BlockPos::new(0, 64, 0));
    world.fill_floor(-3..=10, -4..=4, 63);
    // Fully sealed room around start
    for x in -2..=2 {
        for z in -2..=2 {
            if x == -2 || x == 2 || z == -2 || z == 2 {
                world.set_block(BlockPos::new(x, 64, z), NavCell::Solid);
                world.set_block(BlockPos::new(x, 65, z), NavCell::Solid);
                world.set_block(BlockPos::new(x, 66, z), NavCell::Solid);
            }
        }
    }
    // Pre-reveal the room walls so bot knows it is enclosed
    for yaw in [0.0, 90.0, 180.0, -90.0] {
        world.state.yaw = yaw;
        world.update_vision(10.0);
    }

    let cfg = GoToConfig::new(
        TargetPos::Absolute(BlockPos::new(6, 64, 0)),
        GaitPolicy::Walk,
        ObstaclePolicy::DirectOnly,
    );
    assert_eq!(
        world.run_goto(cfg, 100),
        BehaviorStatus::Failed(BehaviorFailure::Unreachable)
    );
}

#[test]
fn goto_explore_detour_finds_hidden_opening_and_fails_in_sealed_room() {
    // Wall at x = 3 from z = -5..=4, with a hidden opening at z = 5!
    let mut world = SimWorld::new(BlockPos::new(0, 64, 0));
    world.fill_floor(-4..=10, -6..=7, 63);
    for z in -5..=4 {
        for y in 64..=66 {
            world.set_block(BlockPos::new(3, y, z), NavCell::Solid);
        }
    }
    // Side walls at z = -6 and z = 7 so the only way through is the opening at (3, 64, 5)
    for x in -4..=10 {
        for y in 64..=66 {
            world.set_block(BlockPos::new(x, y, -6), NavCell::Solid);
            world.set_block(BlockPos::new(x, y, 7), NavCell::Solid);
        }
    }
    let cfg = GoToConfig::new(
        TargetPos::Absolute(BlockPos::new(7, 64, 0)),
        GaitPolicy::Walk,
        ObstaclePolicy::ExploreDetour {
            max_radius: 10,
            max_frontiers: 8,
        },
    );
    let status = world.run_goto(cfg, 500);
    assert_eq!(status, BehaviorStatus::Succeeded);
    assert_eq!(
        BlockPos::from_f64(world.state.x, world.state.y, world.state.z),
        BlockPos::new(7, 64, 0)
    );

    // Now test fully sealed room under ExploreDetour -> must fail with BlockedAfterExplore
    let mut sealed = SimWorld::new(BlockPos::new(0, 64, 0));
    sealed.fill_floor(-3..=8, -3..=3, 63);
    for x in -2..=2 {
        for z in -2..=2 {
            if x == -2 || x == 2 || z == -2 || z == 2 {
                for y in 64..=66 {
                    sealed.set_block(BlockPos::new(x, y, z), NavCell::Solid);
                }
            }
        }
    }
    let sealed_cfg = GoToConfig::new(
        TargetPos::Absolute(BlockPos::new(6, 64, 0)),
        GaitPolicy::Walk,
        ObstaclePolicy::ExploreDetour {
            max_radius: 6,
            max_frontiers: 4,
        },
    );
    assert_eq!(
        sealed.run_goto(sealed_cfg, 200),
        BehaviorStatus::Failed(BehaviorFailure::BlockedAfterExplore)
    );
}

#[test]
fn goto_modify_terrain_breaks_wall_and_bridges_chasm() {
    // 1. Sealed wall at x = 3 -> ModifyTerrain(allow_break) punches through and arrives
    let mut walled = SimWorld::new(BlockPos::new(0, 64, 0));
    walled.fill_floor(-2..=8, -2..=2, 63);
    walled.give_hotbar(&[(0, "minecraft:iron_pickaxe", 1)]);
    for x in -2..=8 {
        for z in [-2, 2] {
            for y in 64..=66 {
                walled.set_block(BlockPos::new(x, y, z), NavCell::Unbreakable);
            }
        }
    }
    for z in -1..=1 {
        for y in 64..=66 {
            walled.set_block(BlockPos::new(3, y, z), NavCell::Solid);
        }
    }
    // Pre-scan surroundings so walls are known
    for yaw in [0.0, 90.0, 180.0, -90.0] {
        walled.state.yaw = yaw;
        walled.update_vision(12.0);
    }

    let break_cfg = GoToConfig::new(
        TargetPos::Absolute(BlockPos::new(6, 64, 0)),
        GaitPolicy::Walk,
        ObstaclePolicy::ModifyTerrain {
            allow_place: false,
            allow_break: true,
            max_edits: 4,
            explore_first_radius: 0,
        },
    );
    assert_eq!(walled.run_goto(break_cfg, 350), BehaviorStatus::Succeeded);

    // 2. 3-block chasm at x = 3..=5 -> ModifyTerrain(allow_place) bridges with cobblestone
    let mut chasm = SimWorld::new(BlockPos::new(0, 64, 0));
    chasm.fill_floor(0..=2, 0..=0, 63);
    chasm.fill_floor(6..=8, 0..=0, 63);
    chasm.give_hotbar(&[(1, "minecraft:cobblestone", 16)]);
    // Reveal the chasm and surrounding void clearly
    for x in -1..=9 {
        for z in -1..=1 {
            for y in 60..=66 {
                let pos = BlockPos::new(x, y, z);
                let truth = chasm.get_truth(pos);
                chasm.fog.set(x, y, z, truth);
            }
        }
    }
    let mut bridge_cfg = GoToConfig::new(
        TargetPos::Absolute(BlockPos::new(7, 64, 0)),
        GaitPolicy::Walk,
        ObstaclePolicy::ModifyTerrain {
            allow_place: true,
            allow_break: false,
            max_edits: 6,
            explore_first_radius: 0,
        },
    );
    bridge_cfg.allow_parkour = false;
    let bridge_status = chasm.run_goto(bridge_cfg, 400);
    assert_eq!(
        bridge_status,
        BehaviorStatus::Succeeded,
        "pos=({:.2},{:.2},{:.2}) yaw={:.1} pitch={:.1} fog3={:?} fog4={:?} fog5={:?}",
        chasm.state.x,
        chasm.state.y,
        chasm.state.z,
        chasm.state.yaw,
        chasm.state.pitch,
        chasm.fog.get(3, 63, 0),
        chasm.fog.get(4, 63, 0),
        chasm.fog.get(5, 63, 0),
    );
    assert_eq!(chasm.get_truth(BlockPos::new(3, 63, 0)), NavCell::Solid);
    assert_eq!(chasm.get_truth(BlockPos::new(4, 63, 0)), NavCell::Solid);
    assert_eq!(chasm.get_truth(BlockPos::new(5, 63, 0)), NavCell::Solid);
}

#[test]
fn look_before_step_prevents_blind_cliff_fall_and_reflex_preempts_lava() {
    // 1. Cliff at x = 3 (floor ends at x = 2); bot initially knows ONLY x = 0..=2
    let mut cliff = SimWorld::new(BlockPos::new(0, 64, 0));
    cliff.fill_floor(0..=2, 0..=0, 63);
    for x in 0..=2 {
        cliff.fog.set(x, 63, 0, NavCell::Solid);
        cliff.fog.set(x, 64, 0, NavCell::Passable);
        cliff.fog.set(x, 65, 0, NavCell::Passable);
    }
    // Sides of the bridge are known void so bot can only look ahead into unknown x = 3
    for x in 0..=6 {
        for z in [-1, 1] {
            for y in 60..=66 {
                cliff.fog.set(x, y, z, NavCell::Passable);
            }
        }
    }

    let mut cfg = GoToConfig::new(
        TargetPos::Absolute(BlockPos::new(6, 64, 0)),
        GaitPolicy::Walk,
        ObstaclePolicy::DirectOnly,
    );
    cfg.look_before_step = true;
    let status = cliff.run_goto(cfg, 120);
    assert_eq!(status, BehaviorStatus::Failed(BehaviorFailure::Unreachable));
    // Bot stopped safely on the ledge without falling!
    assert!(cliff.state.y >= 64.0);
    assert!(cliff.state.on_ground);

    // 2. Survival reflex preempts active GoTo immediately when bot enters lava
    let mut lava_world = SimWorld::new(BlockPos::new(0, 64, 0));
    lava_world.state.in_lava = true;
    let mut runner = BehaviorRunner::new(1);
    runner.set_behavior(GoTo::new(GoToConfig::new(
        TargetPos::Relative([5, 0, 0]),
        GaitPolicy::Walk,
        ObstaclePolicy::DirectOnly,
    )));
    let (status, out) = {
        let mut rt = BotRuntime::new(
            &lava_world.state,
            &mut lava_world.fog,
            &mut lava_world.planner,
        );
        runner.tick(&mut rt)
    };
    assert_eq!(
        status,
        Some(BehaviorStatus::Failed(
            BehaviorFailure::InterruptedByReflex(ReflexAlert::InLava)
        ))
    );
    assert!(out.build().jump);
    assert!(!runner.is_active());
}
