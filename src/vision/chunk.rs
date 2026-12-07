//! Core 16x16x16 chunk section voxel constants, indexing, and semantic bitflags.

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

/// Unpacks a 4-bit Minecraft light nibble from a byte at `idx >> 1`.
///
/// Even indices occupy the low nibble (`byte & 0x0F`); odd indices occupy the
/// high nibble (`(byte >> 4) & 0x0F`).
#[inline(always)]
pub const fn unpack_nibble(byte: u8, idx: usize) -> u8 {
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
