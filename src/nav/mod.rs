//! Fog-of-War navigation planner: cost-parameterized Weighted A* and frontier discovery.

pub mod astar;
pub mod frontier;

pub use astar::NavPlanner;
pub use frontier::find_frontiers;

/// Integer world block coordinate `(x, y, z)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BlockPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl BlockPos {
    #[inline(always)]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// Creates a `BlockPos` by flooring continuous world coordinates.
    #[inline]
    pub fn from_f64(x: f64, y: f64, z: f64) -> Self {
        Self {
            x: x.floor() as i32,
            y: y.floor() as i32,
            z: z.floor() as i32,
        }
    }

    #[inline(always)]
    pub const fn offset(self, dx: i32, dy: i32, dz: i32) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            z: self.z + dz,
        }
    }

    /// World-space center of the bottom face (where a bot's feet rest on this block cell).
    #[inline(always)]
    pub const fn feet_center(self) -> [f64; 3] {
        [self.x as f64 + 0.5, self.y as f64, self.z as f64 + 0.5]
    }

    /// World-space geometric center of this voxel.
    #[inline(always)]
    pub const fn voxel_center(self) -> [f64; 3] {
        [
            self.x as f64 + 0.5,
            self.y as f64 + 0.5,
            self.z as f64 + 0.5,
        ]
    }

    #[inline(always)]
    pub const fn manhattan_dist(self, other: Self) -> u32 {
        self.x.abs_diff(other.x) + self.y.abs_diff(other.y) + self.z.abs_diff(other.z)
    }

    #[inline(always)]
    pub const fn chebyshev_xz(self, other: Self) -> u32 {
        let dx = self.x.abs_diff(other.x);
        let dz = self.z.abs_diff(other.z);
        if dx > dz { dx } else { dz }
    }

    #[inline(always)]
    pub const fn dist_sq(self, other: Self) -> i64 {
        let dx = (self.x - other.x) as i64;
        let dy = (self.y - other.y) as i64;
        let dz = (self.z - other.z) as i64;
        dx * dx + dy * dy + dz * dz
    }
}

impl From<[i32; 3]> for BlockPos {
    #[inline(always)]
    fn from([x, y, z]: [i32; 3]) -> Self {
        Self { x, y, z }
    }
}

impl From<BlockPos> for [i32; 3] {
    #[inline(always)]
    fn from(p: BlockPos) -> Self {
        [p.x, p.y, p.z]
    }
}

/// Maximum locomotion speed/posture permitted during navigation.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GaitPolicy {
    Sneak,
    #[default]
    Walk,
    Sprint,
    SprintJump,
}

impl GaitPolicy {
    /// Maximum horizontal parkour gap (in empty air blocks) safely jumpable under this gait.
    #[inline(always)]
    pub const fn max_parkour_gap(self) -> i32 {
        match self {
            Self::Sneak => 0,
            Self::Walk => 1,
            Self::Sprint | Self::SprintJump => 3,
        }
    }
}

/// How A* treats [`crate::vision::NavCell::Unknown`] voxels in `FogOfWar`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnknownPolicy {
    /// Never expand into `Unknown` voxels (strict known-only Frontier A*).
    Blocked,
    /// Allow tentative horizontal (`dy = 0`) expansion into `Unknown` cells with a cost
    /// multiplier in tenths (e.g. `25` = `2.5x` normal walk cost).
    ///
    /// Behaviors must pair this with a "Look Before You Step" check before stepping onto
    /// any `Unknown` voxel.
    OptimisticHorizontal { cost_multiplier_tenths: u16 },
}

impl Default for UnknownPolicy {
    fn default() -> Self {
        Self::OptimisticHorizontal {
            cost_multiplier_tenths: 25,
        }
    }
}

/// Navigation rules and costs supplied by a Behavior to [`NavPlanner`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MoveProfile {
    pub gait: GaitPolicy,
    pub unknown_policy: UnknownPolicy,
    /// Maximum safe vertical fall height in blocks (default `3`, zero fall damage).
    pub max_drop: u8,
    pub allow_parkour: bool,
    pub allow_water: bool,
    pub allow_doors: bool,
    pub allow_climb: bool,
    pub allow_place: bool,
    pub allow_break: bool,
    /// Maximum number of terrain edits (`EdgeBridge` + `PillarUp` + `BreakBlock`) in one plan.
    pub max_edits: u16,
    /// Cost penalty (in tenths of a block) for placing a bridge/pillar block.
    pub place_cost: u16,
    /// Cost penalty (in tenths of a block) for breaking one solid block.
    pub break_cost: u16,
    /// Cost penalty for stepping adjacent to a `Hazard` voxel.
    pub hazard_adjacent_penalty: u16,
    /// Maximum A* node expansions before returning a `Partial` frontier plan.
    pub max_expansions: u32,
}

impl Default for MoveProfile {
    fn default() -> Self {
        Self::direct(GaitPolicy::Walk)
    }
}

impl MoveProfile {
    /// Non-destructive movement profile (no block placing or breaking).
    pub const fn direct(gait: GaitPolicy) -> Self {
        Self {
            gait,
            unknown_policy: UnknownPolicy::OptimisticHorizontal {
                cost_multiplier_tenths: 25,
            },
            max_drop: 3,
            allow_parkour: true,
            allow_water: true,
            allow_doors: true,
            allow_climb: true,
            allow_place: false,
            allow_break: false,
            max_edits: 0,
            place_cost: 60,
            break_cost: 70,
            hazard_adjacent_penalty: 50,
            max_expansions: 4000,
        }
    }

    /// Terrain-modifying profile enabling bridging, pillaring, and/or breaking blocks.
    pub const fn with_terrain_edits(
        gait: GaitPolicy,
        allow_place: bool,
        allow_break: bool,
        max_edits: u16,
    ) -> Self {
        let mut p = Self::direct(gait);
        p.allow_place = allow_place;
        p.allow_break = allow_break;
        p.max_edits = max_edits;
        p
    }
}

/// One atomic navigation step emitted by [`NavPlanner`], mapping 1:1 to a Stage 3 Action.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PathStep {
    /// Walk/run/sprint-jump flat to an adjacent cell.
    MoveTo { target: BlockPos },
    /// Jump up 1 block to an adjacent ledge.
    StepUp { target: BlockPos },
    /// Controlled drop of 1..=max_drop blocks onto `target`.
    FallTo { target: BlockPos },
    /// Jump across a 1–3 block horizontal gap from `takeoff` to `landing`.
    ParkourJump {
        takeoff: BlockPos,
        landing: BlockPos,
    },
    /// Ascend or descend a climbable column to `target`.
    ClimbTo { target: BlockPos },
    /// Swim into or across water to `target`.
    SwimTo { target: BlockPos },
    /// Interact with `door` to open it, then step onto `through`.
    OpenDoor { door: BlockPos, through: BlockPos },
    /// Sneak to the edge of `stand`, place a solid block at `place_at`, then step onto `target`.
    EdgeBridge {
        stand: BlockPos,
        place_at: BlockPos,
        target: BlockPos,
    },
    /// Jump on `stand` and place a block at `place_at` underfoot to rise to `target`.
    PillarUp {
        stand: BlockPos,
        place_at: BlockPos,
        target: BlockPos,
    },
    /// Break the solid block at `target` before moving through it.
    BreakBlock { target: BlockPos },
}

impl PathStep {
    /// Returns the bot's feet position after completing this step (or the broken block for `BreakBlock`).
    #[inline(always)]
    pub const fn end_pos(self) -> BlockPos {
        match self {
            Self::MoveTo { target }
            | Self::StepUp { target }
            | Self::FallTo { target }
            | Self::ClimbTo { target }
            | Self::SwimTo { target }
            | Self::EdgeBridge { target, .. }
            | Self::PillarUp { target, .. }
            | Self::BreakBlock { target } => target,
            Self::ParkourJump { landing, .. } => landing,
            Self::OpenDoor { through, .. } => through,
        }
    }

    /// Returns `true` if this step modifies the world (placing or breaking a block).
    #[inline(always)]
    pub const fn is_terrain_edit(self) -> bool {
        matches!(
            self,
            Self::EdgeBridge { .. } | Self::PillarUp { .. } | Self::BreakBlock { .. }
        )
    }
}

/// Reason why [`NavPlanner::plan`] could not find any path.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnreachableReason {
    /// Start is not standable/valid or goal is known to be permanently blocked (e.g., `Unbreakable` / `Hazard`).
    GoalBlocked,
    /// Open set emptied without reaching the goal (all reachable space explored).
    ExhaustedSearch,
}

/// Result returned by [`NavPlanner::plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanResult {
    /// Full path reaching within `arrival_radius` of the goal.
    Complete {
        steps: Vec<PathStep>,
        total_cost: u32,
        contains_unknown: bool,
    },
    /// Node budget or local grid boundary reached; returns best path toward `frontier`.
    Partial {
        steps: Vec<PathStep>,
        frontier: BlockPos,
        best_h: u32,
        contains_unknown: bool,
    },
    /// No valid path exists under the supplied [`MoveProfile`].
    Unreachable { reason: UnreachableReason },
}
