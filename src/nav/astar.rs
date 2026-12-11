//! Local-grid Weighted A* (`w = 1.25`) with generation counter and 4-ary min-heap.
//!
//! Operates strictly on [`FogOfWar`] so pathfinding never cheats with unseen blocks.

use crate::nav::{BlockPos, MoveProfile, PathStep, PlanResult, UnknownPolicy, UnreachableReason};
use crate::vision::{FogOfWar, NavCell};

const GRID_XZ: usize = 64;
const GRID_Y: usize = 32;
const GRID_SIZE: usize = GRID_XZ * GRID_Y * GRID_XZ; // 131,072 cells
const HALF_XZ: i32 = 32;
const HALF_Y: i32 = 16;

const COST_CARDINAL: u16 = 10;
const COST_DIAGONAL: u16 = 14;
const COST_STEP_UP_CARDINAL: u16 = 15;
const COST_STEP_UP_DIAGONAL: u16 = 19;
const COST_DOOR: u16 = 20;
const COST_CLIMB: u16 = 18;
const COST_SWIM: u16 = 35;

const CARDINALS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const HORIZ_8: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
enum EdgeKind {
    #[default]
    Start = 0,
    Move = 1,
    StepUp = 2,
    Fall = 3,
    Parkour = 4,
    Climb = 5,
    Swim = 6,
    Door = 7,
    EdgeBridge = 8,
    PillarUp = 9,
    BreakFeet = 10,
    BreakHead = 11,
    BreakBoth = 12,
}

#[derive(Copy, Clone, Debug, Default)]
struct AStarNode {
    generation: u16,
    g_score: u16,
    edits_used: u16,
    parent_idx: u32,
    edge_kind: EdgeKind,
    closed: bool,
    stepped_unknown: bool,
}

/// Reusable 4-ary min-heap storing packed `(f_score, h_score, node_idx)` keys in a `u64`.
#[derive(Debug, Default)]
struct QuadHeap {
    data: Vec<u64>,
}

impl QuadHeap {
    fn clear(&mut self) {
        self.data.clear();
    }

    #[inline(always)]
    fn pack(f_score: u16, h_score: u16, node_idx: u32) -> u64 {
        ((f_score as u64) << 48) | ((h_score as u64) << 32) | (node_idx as u64)
    }

    #[inline(always)]
    fn unpack_idx(key: u64) -> u32 {
        (key & 0xFFFF_FFFF) as u32
    }

    fn push(&mut self, key: u64) {
        let mut idx = self.data.len();
        self.data.push(key);
        while idx > 0 {
            let parent = (idx - 1) >> 2;
            if key < self.data[parent] {
                self.data[idx] = self.data[parent];
                idx = parent;
            } else {
                break;
            }
        }
        self.data[idx] = key;
    }

    fn pop(&mut self) -> Option<u64> {
        let first = *self.data.first()?;
        let last = self.data.pop().expect("non-empty");
        if !self.data.is_empty() {
            let len = self.data.len();
            let mut idx = 0;
            loop {
                let c0 = (idx << 2) + 1;
                if c0 >= len {
                    break;
                }
                let end = (c0 + 4).min(len);
                let mut best = c0;
                for c in (c0 + 1)..end {
                    if self.data[c] < self.data[best] {
                        best = c;
                    }
                }
                if self.data[best] < last {
                    self.data[idx] = self.data[best];
                    idx = best;
                } else {
                    break;
                }
            }
            self.data[idx] = last;
        }
        Some(first)
    }
}

/// Reusable, zero-allocation (after first creation) Weighted A* pathfinder.
pub struct NavPlanner {
    nodes: Box<[AStarNode]>,
    heap: QuadHeap,
    cur_gen: u16,
}

impl Default for NavPlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl NavPlanner {
    /// Preallocates the `64 × 32 × 64` local search grid and 4-ary heap.
    pub fn new() -> Self {
        Self {
            nodes: vec![AStarNode::default(); GRID_SIZE].into_boxed_slice(),
            heap: QuadHeap::default(),
            cur_gen: 0,
        }
    }

    fn next_generation(&mut self) -> u16 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            for n in self.nodes.iter_mut() {
                n.generation = 0;
            }
            self.cur_gen = 1;
        }
        self.cur_gen
    }

    /// Plans a path from `start` to within `arrival_radius` blocks of `goal` using only `fog`.
    pub fn plan(
        &mut self,
        fog: &FogOfWar,
        start: BlockPos,
        goal: BlockPos,
        arrival_radius: u32,
        profile: &MoveProfile,
    ) -> PlanResult {
        if within_arrival(start, goal, arrival_radius) {
            return PlanResult::Complete {
                steps: Vec::new(),
                total_cost: 0,
                contains_unknown: false,
            };
        }

        // Fast reject: if exact goal is explicitly known to be Hazard or Unbreakable (and radius == 0).
        if arrival_radius == 0 {
            let g_feet = fog.get(goal.x, goal.y, goal.z);
            let g_head = fog.get(goal.x, goal.y + 1, goal.z);
            if g_feet.is_hazard()
                || g_head.is_hazard()
                || g_feet == NavCell::Unbreakable
                || g_head == NavCell::Unbreakable
                || (!profile.allow_break
                    && (g_feet == NavCell::Solid
                        || g_head == NavCell::Solid
                        || g_feet == NavCell::Fence
                        || g_head == NavCell::Fence))
            {
                return PlanResult::Unreachable {
                    reason: UnreachableReason::GoalBlocked,
                };
            }
        }

        let origin = BlockPos::new(start.x - HALF_XZ, start.y - HALF_Y, start.z - HALF_XZ);
        let generation = self.next_generation();
        self.heap.clear();

        let start_idx = encode_local(start, origin).expect("start always at local grid center");
        let start_h = heuristic(start, goal);
        self.nodes[start_idx as usize] = AStarNode {
            generation,
            g_score: 0,
            edits_used: 0,
            parent_idx: start_idx,
            edge_kind: EdgeKind::Start,
            closed: false,
            stepped_unknown: false,
        };
        self.heap.push(QuadHeap::pack(
            weighted_f(0, start_h),
            start_h,
            start_idx,
        ));

        let mut best_idx = start_idx;
        let mut best_h = start_h;
        let mut expansions: u32 = 0;
        let mut hit_budget_or_bounds = false;

        let mut neighbors: Vec<(BlockPos, u16, EdgeKind, u16, bool)> = Vec::with_capacity(32);

        while let Some(key) = self.heap.pop() {
            let u_idx = QuadHeap::unpack_idx(key);
            let u_node = self.nodes[u_idx as usize];
            if u_node.generation != generation || u_node.closed {
                continue;
            }
            self.nodes[u_idx as usize].closed = true;

            let u_pos = decode_local(u_idx, origin);
            if within_arrival(u_pos, goal, arrival_radius) {
                let (steps, contains_unknown) =
                    self.reconstruct_path(u_idx, start_idx, origin);
                return PlanResult::Complete {
                    steps,
                    total_cost: u_node.g_score as u32,
                    contains_unknown,
                };
            }

            let u_h = heuristic(u_pos, goal);
            if u_h < best_h {
                best_h = u_h;
                best_idx = u_idx;
            }

            expansions += 1;
            if expansions >= profile.max_expansions {
                hit_budget_or_bounds = true;
                break;
            }

            neighbors.clear();
            collect_neighbors(
                fog,
                u_pos,
                u_node.edge_kind,
                u_node.edits_used,
                profile,
                &mut neighbors,
            );

            for &(v_pos, edge_cost, edge_kind, next_edits, stepped_unknown) in &neighbors {
                let Some(v_idx) = encode_local(v_pos, origin) else {
                    hit_budget_or_bounds = true;
                    continue;
                };
                let new_g = u_node.g_score.saturating_add(edge_cost);
                let v_slot = &mut self.nodes[v_idx as usize];
                if v_slot.generation == generation && (v_slot.closed || new_g >= v_slot.g_score) {
                    continue;
                }
                let v_h = heuristic(v_pos, goal);
                *v_slot = AStarNode {
                    generation,
                    g_score: new_g,
                    edits_used: next_edits,
                    parent_idx: u_idx,
                    edge_kind,
                    closed: false,
                    stepped_unknown,
                };
                self.heap
                    .push(QuadHeap::pack(weighted_f(new_g, v_h), v_h, v_idx));
            }
        }

        if hit_budget_or_bounds && best_idx != start_idx {
            let (steps, contains_unknown) =
                self.reconstruct_path(best_idx, start_idx, origin);
            return PlanResult::Partial {
                steps,
                frontier: decode_local(best_idx, origin),
                best_h: best_h as u32,
                contains_unknown,
            };
        }

        PlanResult::Unreachable {
            reason: UnreachableReason::ExhaustedSearch,
        }
    }

    fn reconstruct_path(
        &self,
        goal_idx: u32,
        start_idx: u32,
        origin: BlockPos,
    ) -> (Vec<PathStep>, bool) {
        let mut chain = Vec::new();
        let mut cur = goal_idx;
        let mut contains_unknown = false;

        while cur != start_idx {
            let node = self.nodes[cur as usize];
            contains_unknown |= node.stepped_unknown;
            chain.push((node.parent_idx, cur, node.edge_kind));
            cur = node.parent_idx;
        }
        chain.reverse();

        let mut steps = Vec::with_capacity(chain.len() + 4);
        for (parent_idx, child_idx, kind) in chain {
            let from = decode_local(parent_idx, origin);
            let to = decode_local(child_idx, origin);
            match kind {
                EdgeKind::Start => {}
                EdgeKind::Move => steps.push(PathStep::MoveTo { target: to }),
                EdgeKind::StepUp => steps.push(PathStep::StepUp { target: to }),
                EdgeKind::Fall => steps.push(PathStep::FallTo { target: to }),
                EdgeKind::Parkour => steps.push(PathStep::ParkourJump {
                    takeoff: from,
                    landing: to,
                }),
                EdgeKind::Climb => steps.push(PathStep::ClimbTo { target: to }),
                EdgeKind::Swim => steps.push(PathStep::SwimTo { target: to }),
                EdgeKind::Door => {
                    steps.push(PathStep::OpenDoor {
                        door: to,
                        through: to,
                    });
                    steps.push(PathStep::MoveTo { target: to });
                }
                EdgeKind::EdgeBridge => steps.push(PathStep::EdgeBridge {
                    stand: from,
                    place_at: to.offset(0, -1, 0),
                    target: to,
                }),
                EdgeKind::PillarUp => steps.push(PathStep::PillarUp {
                    stand: from,
                    place_at: from,
                    target: to,
                }),
                EdgeKind::BreakFeet => {
                    steps.push(PathStep::BreakBlock { target: to });
                    steps.push(PathStep::MoveTo { target: to });
                }
                EdgeKind::BreakHead => {
                    steps.push(PathStep::BreakBlock {
                        target: to.offset(0, 1, 0),
                    });
                    steps.push(PathStep::MoveTo { target: to });
                }
                EdgeKind::BreakBoth => {
                    steps.push(PathStep::BreakBlock {
                        target: to.offset(0, 1, 0),
                    });
                    steps.push(PathStep::BreakBlock { target: to });
                    steps.push(PathStep::MoveTo { target: to });
                }
            }
        }
        (steps, contains_unknown)
    }
}

#[inline(always)]
fn within_arrival(pos: BlockPos, goal: BlockPos, radius: u32) -> bool {
    if radius == 0 {
        pos == goal
    } else {
        let r = radius as i64;
        pos.dist_sq(goal) <= r * r
    }
}

#[inline(always)]
fn encode_local(pos: BlockPos, origin: BlockPos) -> Option<u32> {
    let lx = pos.x - origin.x;
    let ly = pos.y - origin.y;
    let lz = pos.z - origin.z;
    if !(0..GRID_XZ as i32).contains(&lx)
        || !(0..GRID_Y as i32).contains(&ly)
        || !(0..GRID_XZ as i32).contains(&lz)
    {
        return None;
    }
    Some(((ly as u32) << 12) | ((lz as u32) << 6) | (lx as u32))
}

#[inline(always)]
fn decode_local(idx: u32, origin: BlockPos) -> BlockPos {
    let lx = (idx & 63) as i32;
    let lz = ((idx >> 6) & 63) as i32;
    let ly = ((idx >> 12) & 31) as i32;
    BlockPos::new(origin.x + lx, origin.y + ly, origin.z + lz)
}

/// 3D Octile heuristic in fixed-point tenths (`×10`).
#[inline(always)]
fn heuristic(a: BlockPos, b: BlockPos) -> u16 {
    let dx = a.x.abs_diff(b.x);
    let dy = a.y.abs_diff(b.y);
    let dz = a.z.abs_diff(b.z);
    let (h_min, h_max) = if dx < dz { (dx, dz) } else { (dz, dx) };
    let h = 10 * h_max + 4 * h_min + 10 * dy;
    h.min(u16::MAX as u32) as u16
}

/// Weighted A* evaluation (`w = 1.25`): `f = g + h + (h >> 2)`.
#[inline(always)]
fn weighted_f(g: u16, h: u16) -> u16 {
    g.saturating_add(h).saturating_add(h >> 2)
}

#[inline]
fn hazard_penalty(fog: &FogOfWar, pos: BlockPos, penalty: u16) -> u16 {
    if penalty == 0 {
        return 0;
    }
    for (dx, dz) in CARDINALS {
        if fog.get(pos.x + dx, pos.y, pos.z + dz).is_hazard()
            || fog.get(pos.x + dx, pos.y - 1, pos.z + dz).is_hazard()
        {
            return penalty;
        }
    }
    0
}

fn collect_neighbors(
    fog: &FogOfWar,
    u: BlockPos,
    u_edge: EdgeKind,
    edits_used: u16,
    profile: &MoveProfile,
    out: &mut Vec<(BlockPos, u16, EdgeKind, u16, bool)>,
) {
    let u_below = fog.get(u.x, u.y - 1, u.z);
    let u_feet = fog.get(u.x, u.y, u.z);
    let u_head_above = fog.get(u.x, u.y + 2, u.z);
    let standing_on_solid =
        u_below.is_standable_floor() || matches!(u_edge, EdgeKind::EdgeBridge | EdgeKind::PillarUp);

    // 1. 8 horizontal directions: flat walk, door, swim, optimistic unknown, step-up, drop, bridge, break
    for (dx, dz) in HORIZ_8 {
        let is_diag = dx != 0 && dz != 0;
        let base_cost = if is_diag {
            COST_DIAGONAL
        } else {
            COST_CARDINAL
        };
        let next = u.offset(dx, 0, dz);

        // Diagonal corner clearance prevents hitbox snagging on walls/fences.
        if is_diag {
            let c1_ok = fog.has_body_clearance(u.x + dx, u.y, u.z);
            let c2_ok = fog.has_body_clearance(u.x, u.y, u.z + dz);
            if !c1_ok || !c2_ok {
                continue;
            }
        }

        let n_below = fog.get(next.x, next.y - 1, next.z);
        let n_feet = fog.get(next.x, next.y, next.z);
        let n_head = fog.get(next.x, next.y + 1, next.z);

        // 1a. Normal flat walk on known standable ground
        if n_below.is_standable_floor() && n_feet.is_passable() && n_head.is_passable() {
            let cost = base_cost + hazard_penalty(fog, next, profile.hazard_adjacent_penalty);
            out.push((next, cost, EdgeKind::Move, edits_used, false));
            continue;
        }

        // 1b. Hand-openable door (cardinal only)
        if !is_diag
            && profile.allow_doors
            && n_below.is_standable_floor()
            && (n_feet.is_door() || n_head.is_door())
            && (n_feet.is_door() || n_feet.is_passable())
            && (n_head.is_door() || n_head.is_passable())
        {
            out.push((next, COST_DOOR, EdgeKind::Door, edits_used, false));
            continue;
        }

        // 1c. Swimming in water (cardinal or diagonal)
        if profile.allow_water
            && (n_feet.is_water() || n_below.is_water())
            && !n_feet.is_hazard()
            && !n_head.is_hazard()
            && (n_feet.is_water() || n_feet.is_passable())
            && (n_head.is_water() || n_head.is_passable())
        {
            out.push((next, COST_SWIM, EdgeKind::Swim, edits_used, false));
            continue;
        }

        // 1d. Optimistic horizontal step into Unknown fog (if enabled)
        if let UnknownPolicy::OptimisticHorizontal {
            cost_multiplier_tenths,
        } = profile.unknown_policy
        {
            let any_unknown = n_below.is_unknown() || n_feet.is_unknown() || n_head.is_unknown();
            let floor_plausible = n_below.is_unknown() || n_below.is_standable_floor();
            let feet_plausible = n_feet.is_unknown() || n_feet.is_passable();
            let head_plausible = n_head.is_unknown() || n_head.is_passable();
            if any_unknown && floor_plausible && feet_plausible && head_plausible {
                let cost = ((base_cost as u32 * cost_multiplier_tenths.max(10) as u32) / 10)
                    .min(u16::MAX as u32) as u16;
                out.push((next, cost, EdgeKind::Move, edits_used, true));
                continue;
            }
        }

        // 1e. Step up 1 block (requires headroom above current position; cannot jump over Fence)
        if (standing_on_solid || u_feet.is_water())
            && u_head_above.is_passable()
            && n_feet.is_standable_floor()
            && fog.has_body_clearance(next.x, next.y + 1, next.z)
        {
            let diag_up_ok = !is_diag
                || (fog.has_body_clearance(u.x + dx, u.y + 1, u.z)
                    && fog.has_body_clearance(u.x, u.y + 1, u.z + dz));
            if diag_up_ok {
                let target = next.offset(0, 1, 0);
                let step_cost = if is_diag {
                    COST_STEP_UP_DIAGONAL
                } else {
                    COST_STEP_UP_CARDINAL
                } + hazard_penalty(fog, target, profile.hazard_adjacent_penalty);
                out.push((target, step_cost, EdgeKind::StepUp, edits_used, false));
                continue;
            }
        }

        // 1f. Controlled drop (1..=max_drop blocks down)
        if n_feet.is_passable() && n_head.is_passable() && n_below.is_passable() {
            let max_drop = profile.max_drop as i32;
            for drop in 1..=max_drop {
                let land_y = u.y - drop;
                let cell_at = fog.get(next.x, land_y, next.z);
                if cell_at.is_hazard() {
                    break;
                }
                if cell_at.is_water() && profile.allow_water {
                    let target = BlockPos::new(next.x, land_y, next.z);
                    out.push((
                        target,
                        COST_SWIM + (drop as u16) * 2,
                        EdgeKind::Fall,
                        edits_used,
                        false,
                    ));
                    break;
                }
                if !cell_at.is_passable() {
                    break;
                }
                let below_land = fog.get(next.x, land_y - 1, next.z);
                if below_land.is_standable_floor() {
                    let target = BlockPos::new(next.x, land_y, next.z);
                    let cost = base_cost
                        + (drop as u16) * 2
                        + hazard_penalty(fog, target, profile.hazard_adjacent_penalty);
                    out.push((target, cost, EdgeKind::Fall, edits_used, false));
                    break;
                }
            }
        }

        // 1g. Terrain modification: EdgeBridge (cardinal only, requires standing on solid + budget)
        if !is_diag
            && profile.allow_place
            && standing_on_solid
            && edits_used < profile.max_edits
            && n_feet.is_passable()
            && n_head.is_passable()
            && (n_below.is_passable() || n_below.is_water())
        {
            let cost = COST_CARDINAL.saturating_add(profile.place_cost);
            out.push((next, cost, EdgeKind::EdgeBridge, edits_used + 1, false));
        }

        // 1h. Terrain modification: BreakBlock horizontally (cardinal only)
        if !is_diag
            && profile.allow_break
            && n_below.is_standable_floor()
            && !n_feet.is_hazard()
            && !n_head.is_hazard()
            && n_feet != NavCell::Unbreakable
            && n_head != NavCell::Unbreakable
        {
            let break_feet = n_feet.is_breakable();
            let break_head = n_head.is_breakable();
            let feet_ok = break_feet || n_feet.is_passable();
            let head_ok = break_head || n_head.is_passable();
            let needed = (break_feet as u16) + (break_head as u16);
            if feet_ok && head_ok && needed > 0 && edits_used + needed <= profile.max_edits {
                let kind = match (break_feet, break_head) {
                    (true, true) => EdgeKind::BreakBoth,
                    (true, false) => EdgeKind::BreakFeet,
                    (false, true) => EdgeKind::BreakHead,
                    (false, false) => unreachable!(),
                };
                let cost = COST_CARDINAL
                    .saturating_add(profile.break_cost.saturating_mul(needed))
                    .saturating_add(hazard_penalty(fog, next, profile.hazard_adjacent_penalty));
                out.push((next, cost, kind, edits_used + needed, false));
            }
        }
    }

    // 2. Cardinal Parkour Jumps across 1..=max_gap empty air blocks
    let max_gap = if profile.allow_parkour {
        profile.gait.max_parkour_gap()
    } else {
        0
    };
    if max_gap > 0 && standing_on_solid && u_head_above.is_passable() {
        for (dx, dz) in CARDINALS {
            // Check runway behind takeoff for sprint-jumps (gap >= 2)
            let back = u.offset(-dx, 0, -dz);
            let has_runway = fog.is_standable(back.x, back.y, back.z);

            for gap in 1..=max_gap {
                if gap >= 2 && !has_runway {
                    break;
                }
                // All gap cells must be clear from y..=y+2 (so head doesn't hit ceiling)
                let mut gap_clear = true;
                let mut all_empty_below = true;
                for step in 1..=gap {
                    let gx = u.x + dx * step;
                    let gz = u.z + dz * step;
                    if !fog.get(gx, u.y, gz).is_passable()
                        || !fog.get(gx, u.y + 1, gz).is_passable()
                        || !fog.get(gx, u.y + 2, gz).is_passable()
                    {
                        gap_clear = false;
                        break;
                    }
                    if fog.get(gx, u.y - 1, gz).is_standable_floor() {
                        all_empty_below = false;
                    }
                }
                if !gap_clear {
                    break;
                }
                // Only emit parkour when there's actually a gap or hazard to jump over
                if !all_empty_below {
                    continue;
                }

                let lx = u.x + dx * (gap + 1);
                let lz = u.z + dz * (gap + 1);

                // Flat landing (dy = 0)
                if fog.is_standable(lx, u.y, lz) && fog.get(lx, u.y + 2, lz).is_passable() {
                    let landing = BlockPos::new(lx, u.y, lz);
                    let cost = 22 + (gap as u16) * 8
                        + hazard_penalty(fog, landing, profile.hazard_adjacent_penalty);
                    out.push((landing, cost, EdgeKind::Parkour, edits_used, false));
                }

                // Step-up parkour landing (dy = +1) only for 1-block gaps
                if gap == 1
                    && fog.is_standable(lx, u.y + 1, lz)
                    && fog.get(u.x + dx, u.y + 2, u.z + dz).is_passable()
                {
                    let landing = BlockPos::new(lx, u.y + 1, lz);
                    let cost = 34 + hazard_penalty(fog, landing, profile.hazard_adjacent_penalty);
                    out.push((landing, cost, EdgeKind::Parkour, edits_used, false));
                }
            }
        }
    }

    // 3. Vertical climb (ladders/vines/scaffolding)
    if profile.allow_climb {
        let up = u.offset(0, 1, 0);
        if (u_feet.is_climbable() || fog.get(up.x, up.y, up.z).is_climbable())
            && fog.has_body_clearance(up.x, up.y, up.z)
        {
            out.push((up, COST_CLIMB, EdgeKind::Climb, edits_used, false));
        }
        let down = u.offset(0, -1, 0);
        if (u_feet.is_climbable() || u_below.is_climbable())
            && fog.get(down.x, down.y, down.z).is_passable()
            && !fog.get(down.x, down.y - 1, down.z).is_hazard()
        {
            out.push((down, COST_CLIMB, EdgeKind::Climb, edits_used, false));
        }
    }

    // 4. Vertical swim (rising out of water)
    if profile.allow_water && u_feet.is_water() {
        let up = u.offset(0, 1, 0);
        let up_feet = fog.get(up.x, up.y, up.z);
        let up_head = fog.get(up.x, up.y + 1, up.z);
        if (up_feet.is_water() || up_feet.is_passable())
            && (up_head.is_water() || up_head.is_passable())
        {
            out.push((up, COST_SWIM, EdgeKind::Swim, edits_used, false));
        }
    }

    // 5. PillarUp (jump + place block underfoot)
    if profile.allow_place
        && standing_on_solid
        && edits_used < profile.max_edits
        && u_feet.is_passable()
        && u_head_above.is_passable()
    {
        let up = u.offset(0, 1, 0);
        let cost = COST_STEP_UP_CARDINAL.saturating_add(profile.place_cost);
        out.push((up, cost, EdgeKind::PillarUp, edits_used + 1, false));
    }
}
