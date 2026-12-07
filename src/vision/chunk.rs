//! Core 16x16x16 chunk section voxel types with a hot/cold memory split.
//!
//! During 3D DDA raymarching, the inner loop only needs the 4 KB `masks` plane.
//! Keeping `masks` in its own heap allocation separate from the 12 KB
//! `SectionDetails` (`state_ids`, `sky_light`, `block_light`) quadruples L3/L2
//! cache density for active vision working sets.

pub const SECTION_SIDE: usize = 16;
pub const SECTION_VOLUME: usize = SECTION_SIDE * SECTION_SIDE * SECTION_SIDE; // 4096
pub const MASK_PLANE_BYTES: usize = SECTION_VOLUME; // 4096
pub const STATE_ID_PLANE_BYTES: usize = SECTION_VOLUME * 2; // 8192 (LE u16)
pub const LIGHT_PLANE_BYTES: usize = SECTION_VOLUME / 2; // 2048 (4-bit nibbles)

/// Computes the YZX local block index within a 16x16x16 section.
///
/// Matches `WorldDeltaCollector.java` loop order (`y`, `z`, `x`) and
/// Minecraft `DataLayer` nibble indexing: `((y & 15) << 8) | ((z & 15) << 4) | (x & 15)`.
#[inline(always)]
pub const fn local_index(x: usize, y: usize, z: usize) -> usize {
    ((y & 15) << 8) | ((z & 15) << 4) | (x & 15)
}

/// Unpacks a 4-bit Minecraft light nibble from a 2048-byte `DataLayer` plane.
///
/// Even indices occupy the low nibble (`byte & 0x0F`); odd indices occupy the
/// high nibble (`(byte >> 4) & 0x0F`).
#[inline(always)]
pub const fn unpack_nibble(plane: &[u8; LIGHT_PLANE_BYTES], idx: usize) -> u8 {
    let byte = plane[idx >> 1];
    if (idx & 1) == 0 {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    }
}

/// 1-byte semantic bitmask matching `dev.litmus.server.core.spi.SemanticFlags`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct SemanticFlags(u8);

impl SemanticFlags {
    pub const NONE: Self = Self(0);
    pub const SOLID: Self = Self(1 << 0);
    pub const LIQUID: Self = Self(1 << 1);
    pub const CLIMBABLE: Self = Self(1 << 2);
    pub const HAZARDOUS: Self = Self(1 << 3);
    pub const INTERACTABLE: Self = Self(1 << 4);

    #[inline(always)]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    #[inline(always)]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline(always)]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn is_solid(self) -> bool {
        self.contains(Self::SOLID)
    }

    #[inline(always)]
    pub const fn is_liquid(self) -> bool {
        self.contains(Self::LIQUID)
    }

    #[inline(always)]
    pub const fn is_climbable(self) -> bool {
        self.contains(Self::CLIMBABLE)
    }

    #[inline(always)]
    pub const fn is_hazardous(self) -> bool {
        self.contains(Self::HAZARDOUS)
    }

    #[inline(always)]
    pub const fn is_interactable(self) -> bool {
        self.contains(Self::INTERACTABLE)
    }
}

/// Identifies a 16x16x16 chunk section within a dimension.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SectionKey {
    pub dim_id: u32,
    pub chunk_x: i32,
    pub section_y: i32,
    pub chunk_z: i32,
}

impl SectionKey {
    #[inline(always)]
    pub const fn new(dim_id: u32, chunk_x: i32, section_y: i32, chunk_z: i32) -> Self {
        Self {
            dim_id,
            chunk_x,
            section_y,
            chunk_z,
        }
    }
}

/// Cold 12 KB per-section payload: block state IDs and 4-bit sky/block light.
///
/// Stored separately from the hot 4 KB `masks` array so DDA raymarching does
/// not pull block state IDs or light nibbles into L1/L2/L3 cache until a ray
/// actually hits a block or a light query is performed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionDetails {
    pub state_ids: [u16; SECTION_VOLUME],
    pub sky_light: [u8; LIGHT_PLANE_BYTES],
    pub block_light: [u8; LIGHT_PLANE_BYTES],
}

impl SectionDetails {
    pub fn new_zeroed() -> Box<Self> {
        Box::new(Self {
            state_ids: [0u16; SECTION_VOLUME],
            sky_light: [0u8; LIGHT_PLANE_BYTES],
            block_light: [0u8; LIGHT_PLANE_BYTES],
        })
    }
}

/// Owned 16x16x16 chunk section snapshot with hot/cold plane separation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkSection {
    masks: Box<[u8; MASK_PLANE_BYTES]>,
    details: Box<SectionDetails>,
    non_empty_count: u16,
    has_light: bool,
}

impl ChunkSection {
    /// Allocates a zeroed section with separate hot (`masks`) and cold (`details`) buffers.
    pub fn new_zeroed() -> Self {
        Self {
            masks: Box::new([0u8; MASK_PLANE_BYTES]),
            details: SectionDetails::new_zeroed(),
            non_empty_count: 0,
            has_light: false,
        }
    }

    #[inline(always)]
    pub fn masks(&self) -> &[u8; MASK_PLANE_BYTES] {
        &self.masks
    }

    #[inline(always)]
    pub fn masks_mut(&mut self) -> &mut [u8; MASK_PLANE_BYTES] {
        &mut self.masks
    }

    #[inline(always)]
    pub fn details(&self) -> &SectionDetails {
        &self.details
    }

    #[inline(always)]
    pub fn details_mut(&mut self) -> &mut SectionDetails {
        &mut self.details
    }

    #[inline(always)]
    pub const fn non_empty_count(&self) -> u16 {
        self.non_empty_count
    }

    #[inline(always)]
    pub fn set_non_empty_count(&mut self, count: u16) {
        self.non_empty_count = count;
    }

    #[inline(always)]
    pub const fn has_light(&self) -> bool {
        self.has_light
    }

    #[inline(always)]
    pub fn set_has_light(&mut self, has_light: bool) {
        self.has_light = has_light;
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.non_empty_count == 0
    }

    #[inline(always)]
    pub fn semantic_mask_at(&self, idx: usize) -> SemanticFlags {
        SemanticFlags::from_bits(self.masks[idx])
    }

    #[inline(always)]
    pub fn semantic_mask(&self, x: usize, y: usize, z: usize) -> SemanticFlags {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.semantic_mask_at(local_index(x, y, z))
    }

    #[inline(always)]
    pub fn state_id_at(&self, idx: usize) -> u16 {
        self.details.state_ids[idx]
    }

    #[inline(always)]
    pub fn state_id(&self, x: usize, y: usize, z: usize) -> u16 {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.state_id_at(local_index(x, y, z))
    }

    #[inline(always)]
    pub fn sky_light_at(&self, idx: usize) -> u8 {
        unpack_nibble(&self.details.sky_light, idx)
    }

    #[inline(always)]
    pub fn sky_light(&self, x: usize, y: usize, z: usize) -> u8 {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.sky_light_at(local_index(x, y, z))
    }

    #[inline(always)]
    pub fn block_light_at(&self, idx: usize) -> u8 {
        unpack_nibble(&self.details.block_light, idx)
    }

    #[inline(always)]
    pub fn block_light(&self, x: usize, y: usize, z: usize) -> u8 {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.block_light_at(local_index(x, y, z))
    }

    /// Applies an incremental block update (e.g. from `BlockDeltaBatch`).
    ///
    /// Updates `non_empty_count` based on transitions between state ID `0` (air)
    /// and non-zero state IDs.
    pub fn apply_block_delta(
        &mut self,
        x: usize,
        y: usize,
        z: usize,
        state_id: u16,
        semantic_mask: u8,
    ) {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        let idx = local_index(x, y, z);
        let prev_id = self.details.state_ids[idx];
        self.details.state_ids[idx] = state_id;
        self.masks[idx] = semantic_mask;

        if prev_id == 0 && state_id != 0 {
            self.non_empty_count = self
                .non_empty_count
                .saturating_add(1)
                .min(SECTION_VOLUME as u16);
        } else if prev_id != 0 && state_id == 0 {
            self.non_empty_count = self.non_empty_count.saturating_sub(1);
        }
    }
}
