use litmus_engine::nav::{
    BlockPos, GaitPolicy, MoveProfile, NavPlanner, PathStep, PlanResult, UnknownPolicy,
    find_frontiers,
};
use litmus_engine::vision::{FogOfWar, NavCell};

fn build_flat_floor(fog: &mut FogOfWar, x_range: std::ops::RangeInclusive<i32>, z_range: std::ops::RangeInclusive<i32>, floor_y: i32) {
    for x in x_range {
        for z in z_range.clone() {
            fog.set(x, floor_y, z, NavCell::Solid);
            for dy in 1..=4 {
                fog.set(x, floor_y + dy, z, NavCell::Passable);
            }
        }
    }
}

#[test]
fn plans_flat_stairs_drop_and_respects_diagonal_corners_and_fences() {
    let mut fog = FogOfWar::new();
    build_flat_floor(&mut fog, -5..=12, -5..=5, 63);

    // 1-block step up at x = 4..=6
    for x in 4..=6 {
        for z in -2..=2 {
            fog.set(x, 64, z, NavCell::Solid);
            fog.set(x, 65, z, NavCell::Passable);
            fog.set(x, 66, z, NavCell::Passable);
            fog.set(x, 67, z, NavCell::Passable);
        }
    }
    // 2-block step up drop back down at x = 7..=10 (already y = 64 standable)

    let mut planner = NavPlanner::new();
    let profile = MoveProfile::direct(GaitPolicy::Walk);
    let res = planner.plan(
        &fog,
        BlockPos::new(0, 64, 0),
        BlockPos::new(9, 64, 0),
        0,
        &profile,
    );

    let PlanResult::Complete { steps, .. } = res else {
        panic!("expected Complete plan, got {res:?}");
    };
    assert!(steps.iter().any(|s| matches!(s, PathStep::StepUp { .. })));
    assert!(steps.iter().any(|s| matches!(s, PathStep::FallTo { .. })));
    assert_eq!(steps.last().unwrap().end_pos(), BlockPos::new(9, 64, 0));

    // Sealed fence ring around (0, 64, 0) cannot be jumped over
    let mut fenced = FogOfWar::new();
    build_flat_floor(&mut fenced, -4..=4, -4..=4, 63);
    for x in -1..=1 {
        for z in -1..=1 {
            if x != 0 || z != 0 {
                fenced.set(x, 64, z, NavCell::Fence);
            }
        }
    }
    let blocked = planner.plan(
        &fenced,
        BlockPos::new(0, 64, 0),
        BlockPos::new(3, 64, 0),
        0,
        &MoveProfile::direct(GaitPolicy::SprintJump),
    );
    assert!(matches!(blocked, PlanResult::Unreachable { .. }));
}

#[test]
fn avoids_lava_hazards_and_validates_parkour_runway_and_headroom() {
    let mut fog = FogOfWar::new();
    build_flat_floor(&mut fog, -3..=10, -3..=3, 63);

    // Put lava across x = 4, z = -1..=1 (bot should detour around z = +-2)
    for z in -1..=1 {
        fog.set(4, 63, z, NavCell::Hazard);
        fog.set(4, 64, z, NavCell::Hazard);
    }

    let mut planner = NavPlanner::new();
    let mut profile = MoveProfile::direct(GaitPolicy::Walk);
    profile.allow_parkour = false;
    let res = planner.plan(
        &fog,
        BlockPos::new(0, 64, 0),
        BlockPos::new(8, 64, 0),
        0,
        &profile,
    );
    let PlanResult::Complete { steps, .. } = res else {
        panic!("expected detour around lava, got {res:?}");
    };
    assert!(steps.iter().all(|s| !fog.get(s.end_pos().x, s.end_pos().y, s.end_pos().z).is_hazard()));

    // Parkour 2-block gap: bridge at x = 0..=2 and x = 5..=7, void at x = 3..=4
    let mut gap_fog = FogOfWar::new();
    build_flat_floor(&mut gap_fog, 0..=7, 0..=0, 63);
    for x in 3..=4 {
        gap_fog.set(x, 63, 0, NavCell::Passable);
        gap_fog.set(x, 62, 0, NavCell::Passable);
        gap_fog.set(x, 61, 0, NavCell::Passable);
        gap_fog.set(x, 60, 0, NavCell::Passable);
    }
    // Side blocks are known void so bot cannot walk around
    for x in 0..=7 {
        for z in [-1, 1] {
            for y in 60..=67 {
                gap_fog.set(x, y, z, NavCell::Passable);
            }
        }
    }

    let mut sprint_profile = MoveProfile::direct(GaitPolicy::SprintJump);
    sprint_profile.unknown_policy = UnknownPolicy::Blocked;
    let parkour = planner.plan(
        &gap_fog,
        BlockPos::new(1, 64, 0),
        BlockPos::new(6, 64, 0),
        0,
        &sprint_profile,
    );
    let PlanResult::Complete { steps, .. } = parkour else {
        panic!("expected parkour jump across 2-block gap, got {parkour:?}");
    };
    assert!(steps.iter().any(|s| matches!(
        s,
        PathStep::ParkourJump {
            takeoff: BlockPos { x: 2, y: 64, z: 0 },
            landing: BlockPos { x: 5, y: 64, z: 0 }
        }
    )));

    // Add a low ceiling block over the gap -> parkour must be rejected!
    gap_fog.set(3, 66, 0, NavCell::Solid);
    let low_ceil = planner.plan(
        &gap_fog,
        BlockPos::new(1, 64, 0),
        BlockPos::new(6, 64, 0),
        0,
        &sprint_profile,
    );
    assert!(matches!(low_ceil, PlanResult::Unreachable { .. }));
}

#[test]
fn optimistic_unknown_routing_vs_strict_blocked_unknown() {
    let mut fog = FogOfWar::new();
    // Only the start pad x in 0..=2 is known; x = 3..=8 is Unknown
    build_flat_floor(&mut fog, 0..=2, -1..=1, 63);

    let mut planner = NavPlanner::new();
    let optimistic = MoveProfile::direct(GaitPolicy::Walk);
    let res = planner.plan(
        &fog,
        BlockPos::new(0, 64, 0),
        BlockPos::new(8, 64, 0),
        0,
        &optimistic,
    );
    let PlanResult::Complete {
        steps,
        contains_unknown,
        ..
    } = res
    else {
        panic!("expected optimistic path into unknown, got {res:?}");
    };
    assert!(contains_unknown);
    assert_eq!(steps.last().unwrap().end_pos(), BlockPos::new(8, 64, 0));

    let mut strict = optimistic;
    strict.unknown_policy = UnknownPolicy::Blocked;
    let strict_res = planner.plan(
        &fog,
        BlockPos::new(0, 64, 0),
        BlockPos::new(8, 64, 0),
        0,
        &strict,
    );
    assert!(matches!(strict_res, PlanResult::Unreachable { .. }));
}

#[test]
fn terrain_edits_plan_edge_bridge_pillar_and_wall_break_while_respecting_unbreakable() {
    // 1. 4-block chasm (too wide to jump) -> requires EdgeBridge
    let mut chasm = FogOfWar::new();
    build_flat_floor(&mut chasm, 0..=8, 0..=0, 63);
    for x in 2..=5 {
        for y in 60..=63 {
            chasm.set(x, y, 0, NavCell::Passable);
        }
    }
    for x in 0..=8 {
        for z in [-1, 1] {
            for y in 60..=67 {
                chasm.set(x, y, z, NavCell::Passable);
            }
        }
    }

    let mut planner = NavPlanner::new();
    let mut bridge_profile = MoveProfile::with_terrain_edits(GaitPolicy::Walk, true, false, 6);
    bridge_profile.unknown_policy = UnknownPolicy::Blocked;
    bridge_profile.allow_parkour = false;
    let res = planner.plan(
        &chasm,
        BlockPos::new(0, 64, 0),
        BlockPos::new(7, 64, 0),
        0,
        &bridge_profile,
    );
    let PlanResult::Complete { steps, .. } = res else {
        panic!("expected EdgeBridge plan, got {res:?}");
    };
    let bridges = steps
        .iter()
        .filter(|s| matches!(s, PathStep::EdgeBridge { .. }))
        .count();
    assert_eq!(bridges, 4);

    // 2. Sealed wall at x = 3 -> BreakBlock punches 2-high doorway
    let mut walled = FogOfWar::new();
    build_flat_floor(&mut walled, 0..=6, -2..=2, 63);
    for z in -2..=2 {
        for y in 64..=66 {
            walled.set(3, y, z, NavCell::Solid);
        }
    }
    // Enclose sides so bot cannot walk around in unknown space
    for x in 0..=6 {
        for z in [-3, 3] {
            for y in 64..=66 {
                walled.set(x, y, z, NavCell::Unbreakable);
            }
        }
    }
    let mut break_profile = MoveProfile::with_terrain_edits(GaitPolicy::Walk, false, true, 4);
    break_profile.unknown_policy = UnknownPolicy::Blocked;
    let res = planner.plan(
        &walled,
        BlockPos::new(1, 64, 0),
        BlockPos::new(5, 64, 0),
        0,
        &break_profile,
    );
    let PlanResult::Complete { steps, .. } = res else {
        panic!("expected BreakBlock plan, got {res:?}");
    };
    let breaks = steps
        .iter()
        .filter(|s| matches!(s, PathStep::BreakBlock { .. }))
        .count();
    assert_eq!(breaks, 2);

    // 3. Replace wall with Bedrock (Unbreakable) -> must stay Unreachable!
    for z in -2..=2 {
        for y in 64..=66 {
            walled.set(3, y, z, NavCell::Unbreakable);
        }
    }
    let bedrock_res = planner.plan(
        &walled,
        BlockPos::new(1, 64, 0),
        BlockPos::new(5, 64, 0),
        0,
        &break_profile,
    );
    assert!(matches!(bedrock_res, PlanResult::Unreachable { .. }));
}

#[test]
fn find_frontiers_returns_distinct_viewpoints_ordered_toward_goal() {
    let mut fog = FogOfWar::new();
    build_flat_floor(&mut fog, -4..=4, -4..=4, 63);
    // Goal is far in +X -> frontiers along x = 4 should rank first
    let frontiers = find_frontiers(
        &fog,
        BlockPos::new(0, 64, 0),
        BlockPos::new(20, 64, 0),
        8,
        4,
    );
    assert!(!frontiers.is_empty());
    assert_eq!(frontiers[0].x, 4);
    // Selected frontiers are spaced at least 2 blocks apart
    for i in 0..frontiers.len() {
        for j in (i + 1)..frontiers.len() {
            assert!(frontiers[i].dist_sq(frontiers[j]) >= 4);
        }
    }
}
