//! Navigation cell classification from `PaletteSync` block names and `SemanticFlags`.

use crate::ipc::proto::v1;
use crate::vision::chunk::SemanticFlags;
use crate::vision::entity::strip_mc_namespace;

/// 4-bit navigation semantics stored per voxel inside `FogOfWar`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NavCell {
    /// Not yet observed by the bot's vision.
    #[default]
    Unknown = 0,
    /// Air, grass, flowers, torches, signs, etc. that can be walked through.
    Passable = 1,
    /// Full solid block that can be stood on and broken (if allowed by policy).
    Solid = 2,
    /// Non-hazardous liquid (water) that can be swum through.
    Water = 3,
    /// Damaging or trapping hazard (lava, fire, cactus, campfire, magma, cobweb, sweet berry).
    Hazard = 4,
    /// 1.5-block tall barrier (fences, cobblestone/stone walls) that cannot be jumped over.
    Fence = 5,
    /// Hand-openable door or fence gate.
    Door = 6,
    /// Ladder, vine, or scaffolding that supports vertical climbing.
    Climbable = 7,
    /// Solid block that must never be broken (bedrock, barrier, command block, etc.).
    Unbreakable = 8,
}

impl NavCell {
    /// Decodes a 4-bit nibble back into a [`NavCell`] (unknown values map to `Unknown`).
    #[inline(always)]
    pub const fn from_nibble(bits: u8) -> Self {
        match bits & 0x0F {
            1 => Self::Passable,
            2 => Self::Solid,
            3 => Self::Water,
            4 => Self::Hazard,
            5 => Self::Fence,
            6 => Self::Door,
            7 => Self::Climbable,
            8 => Self::Unbreakable,
            _ => Self::Unknown,
        }
    }

    #[inline(always)]
    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Returns `true` if a bot's body/head can occupy this voxel without obstruction or harm.
    #[inline(always)]
    pub const fn is_passable(self) -> bool {
        matches!(self, Self::Passable | Self::Climbable)
    }

    /// Returns `true` if a bot can stand on top of this voxel.
    #[inline(always)]
    pub const fn is_standable_floor(self) -> bool {
        matches!(self, Self::Solid | Self::Unbreakable)
    }

    /// Returns `true` if this voxel blocks normal walking.
    #[inline(always)]
    pub const fn blocks_movement(self) -> bool {
        matches!(
            self,
            Self::Solid | Self::Unbreakable | Self::Fence | Self::Door
        )
    }

    /// Returns `true` if this voxel can be broken under `ModifyTerrain` policy.
    #[inline(always)]
    pub const fn is_breakable(self) -> bool {
        matches!(self, Self::Solid | Self::Fence | Self::Door)
    }

    #[inline(always)]
    pub const fn is_hazard(self) -> bool {
        matches!(self, Self::Hazard)
    }

    #[inline(always)]
    pub const fn is_water(self) -> bool {
        matches!(self, Self::Water)
    }

    #[inline(always)]
    pub const fn is_climbable(self) -> bool {
        matches!(self, Self::Climbable)
    }

    #[inline(always)]
    pub const fn is_door(self) -> bool {
        matches!(self, Self::Door)
    }
}

/// Fast `state_id -> NavCell` lookup table populated from `litmus-server`'s `PaletteSync`.
///
/// Falls back cleanly to [`classify_from_flags`] when a `state_id` is absent or no
/// `PaletteSync` has been ingested yet.
#[derive(Clone, Debug, Default)]
pub struct NavPalette {
    palette_hash: u64,
    cells: Vec<NavCell>,
}

impl NavPalette {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a `NavPalette` from a server `PaletteSync` message.
    pub fn from_proto(sync: &v1::PaletteSync) -> Self {
        let max_id = sync
            .entries
            .iter()
            .map(|e| e.state_id as usize)
            .max()
            .unwrap_or(0);
        let mut cells = vec![NavCell::Unknown; max_id.saturating_add(1)];

        for entry in &sync.entries {
            let idx = entry.state_id as usize;
            let mask = SemanticFlags::from_bits((entry.semantic_mask & 0xFF) as u8);
            cells[idx] = classify_block(&entry.block_name, mask);
        }

        Self {
            palette_hash: sync.palette_hash,
            cells,
        }
    }

    #[inline]
    pub const fn palette_hash(&self) -> u64 {
        self.palette_hash
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Classifies a `(state_id, semantic_mask)` pair in O(1) time.
    #[inline]
    pub fn classify(&self, state_id: u16, mask: SemanticFlags) -> NavCell {
        if let Some(&cell) = self.cells.get(state_id as usize)
            && cell != NavCell::Unknown
        {
            return cell;
        }
        classify_from_flags(mask)
    }
}

/// Fallback classification using only the 1-byte `SemanticFlags` bitmask.
#[inline]
pub const fn classify_from_flags(mask: SemanticFlags) -> NavCell {
    if mask.is_hazardous() {
        NavCell::Hazard
    } else if mask.is_climbable() {
        NavCell::Climbable
    } else if mask.is_liquid() {
        NavCell::Water
    } else if mask.is_solid() {
        NavCell::Solid
    } else {
        NavCell::Passable
    }
}

/// Classifies a block using both its Minecraft registry name and `SemanticFlags`.
pub fn classify_block(block_name: &str, mask: SemanticFlags) -> NavCell {
    let name = strip_mc_namespace(block_name);

    if name == "air" || name == "cave_air" || name == "void_air" {
        return NavCell::Passable;
    }

    if mask.is_hazardous()
        || matches!(
            name,
            "lava"
                | "fire"
                | "soul_fire"
                | "cactus"
                | "campfire"
                | "soul_campfire"
                | "magma_block"
                | "sweet_berry_bush"
                | "wither_rose"
                | "powder_snow"
                | "cobweb"
        )
    {
        return NavCell::Hazard;
    }

    if mask.is_climbable()
        || matches!(
            name,
            "ladder"
                | "scaffolding"
                | "vine"
                | "twisting_vines"
                | "twisting_vines_plant"
                | "weeping_vines"
                | "weeping_vines_plant"
                | "cave_vines"
                | "cave_vines_plant"
        )
    {
        return NavCell::Climbable;
    }

    if mask.is_liquid() || name == "water" || name == "bubble_column" {
        return NavCell::Water;
    }

    if matches!(
        name,
        "bedrock"
            | "barrier"
            | "end_portal_frame"
            | "command_block"
            | "chain_command_block"
            | "repeating_command_block"
            | "structure_block"
            | "jigsaw"
            | "reinforced_deepslate"
    ) {
        return NavCell::Unbreakable;
    }

    // Iron doors cannot be toggled by hand right-click; treat them as solid walls.
    if name != "iron_door" && (name.ends_with("_door") || name.ends_with("_fence_gate")) {
        return NavCell::Door;
    }

    // 1.5-block tall barriers: fences and stone/brick walls (not wall_torch / wall_sign).
    if name.ends_with("_fence") || name == "nether_brick_fence" || name.ends_with("_wall") {
        return NavCell::Fence;
    }

    if mask.is_solid() {
        NavCell::Solid
    } else {
        NavCell::Passable
    }
}
