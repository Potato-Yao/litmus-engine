//! Per-bot personal Fog-of-War voxel memory (`128 × 128 × 128` 3D ring buffer).
//!
//! Each `16 × 16 × 16` section packs one 16-block vertical column into a single
//! `u64` (4 bits per voxel = [`NavCell`]), allowing branch-minimal standability
//! checks and O(1) automatic eviction without hash maps or linked lists.

use crate::vision::dda::{RayHit, RayVisitor};
use crate::vision::palette::{NavCell, NavPalette};

/// Ring buffer side length in sections (`8 × 16 = 128` blocks per axis).
pub const FOG_RING_SECTIONS: usize = 8;
/// Total section slots in the 3D ring buffer (`8 × 8 × 8 = 512`, ~1 MB).
pub const FOG_SLOT_COUNT: usize = FOG_RING_SECTIONS * FOG_RING_SECTIONS * FOG_RING_SECTIONS;

const ALL_PASSABLE_COL: u64 = 0x1111_1111_1111_1111;

/// One `16 × 16 × 16` section of 4-bit [`NavCell`] values, stored column-major along Y.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FogSection {
    cols: [u64; 256],
}

impl Default for FogSection {
    fn default() -> Self {
        Self { cols: [0; 256] }
    }
}

impl FogSection {
    #[inline(always)]
    fn col_index(lx: usize, lz: usize) -> usize {
        (lz << 4) | lx
    }

    #[inline(always)]
    pub fn get(&self, lx: usize, ly: usize, lz: usize) -> NavCell {
        let col = self.cols[Self::col_index(lx, lz)];
        NavCell::from_nibble(((col >> (ly * 4)) & 0x0F) as u8)
    }

    #[inline(always)]
    pub fn set(&mut self, lx: usize, ly: usize, lz: usize, cell: NavCell) {
        let idx = Self::col_index(lx, lz);
        let shift = ly * 4;
        let mask = !(0x0Fu64 << shift);
        self.cols[idx] = (self.cols[idx] & mask) | ((cell as u64) << shift);
    }

    #[inline]
    pub fn fill_passable(&mut self) {
        self.cols.fill(ALL_PASSABLE_COL);
    }

    #[inline]
    pub fn clear(&mut self) {
        self.cols.fill(0);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FogSlot {
    tag: [i32; 3],
    occupied: bool,
    sec: FogSection,
}

/// Per-bot private voxel memory populated exclusively through vision rays and
/// direct tactile/self-edit updates.
#[derive(Clone, Debug)]
pub struct FogOfWar {
    slots: Box<[FogSlot; FOG_SLOT_COUNT]>,
}

impl Default for FogOfWar {
    fn default() -> Self {
        Self::new()
    }
}

impl FogOfWar {
    /// Allocates a blank `FogOfWar` (`128 × 128 × 128` blocks, all `NavCell::Unknown`).
    pub fn new() -> Self {
        let vec = vec![FogSlot::default(); FOG_SLOT_COUNT];
        let slots: Box<[FogSlot; FOG_SLOT_COUNT]> = vec
            .into_boxed_slice()
            .try_into()
            .expect("FOG_SLOT_COUNT matches");
        Self { slots }
    }

    /// Resets all slots back to `NavCell::Unknown`.
    pub fn clear(&mut self) {
        for slot in self.slots.iter_mut() {
            slot.occupied = false;
            slot.sec.clear();
        }
    }

    #[inline(always)]
    const fn slot_index(sx: i32, sy: i32, sz: i32) -> usize {
        ((((sy & 7) << 6) | ((sz & 7) << 3) | (sx & 7)) as u32) as usize
    }

    /// Returns the observed [`NavCell`] at world coordinates `(x, y, z)`,
    /// or [`NavCell::Unknown`] if never seen or evicted from the 128-block ring.
    #[inline(always)]
    pub fn get(&self, x: i32, y: i32, z: i32) -> NavCell {
        let sx = x >> 4;
        let sy = y >> 4;
        let sz = z >> 4;
        let slot = &self.slots[Self::slot_index(sx, sy, sz)];
        if !slot.occupied || slot.tag != [sx, sy, sz] {
            return NavCell::Unknown;
        }
        slot.sec
            .get((x & 15) as usize, (y & 15) as usize, (z & 15) as usize)
    }

    /// Records a [`NavCell`] at world coordinates `(x, y, z)`, evicting any
    /// colliding section in the 3D ring buffer if necessary.
    #[inline(always)]
    pub fn set(&mut self, x: i32, y: i32, z: i32, cell: NavCell) {
        let sx = x >> 4;
        let sy = y >> 4;
        let sz = z >> 4;
        let slot = &mut self.slots[Self::slot_index(sx, sy, sz)];
        if !slot.occupied || slot.tag != [sx, sy, sz] {
            slot.tag = [sx, sy, sz];
            slot.occupied = true;
            slot.sec.clear();
        }
        slot.sec
            .set((x & 15) as usize, (y & 15) as usize, (z & 15) as usize, cell);
    }

    /// Marks an entire confirmed-empty `16 × 16 × 16` section as [`NavCell::Passable`].
    #[inline]
    pub fn mark_empty_section(&mut self, sx: i32, sy: i32, sz: i32) {
        let slot = &mut self.slots[Self::slot_index(sx, sy, sz)];
        slot.tag = [sx, sy, sz];
        slot.occupied = true;
        slot.sec.fill_passable();
    }

    /// Returns `true` if a 2-block-tall bot can stand with feet at `(x, y, z)`:
    /// `(x, y-1, z)` is a standable floor and `(x, y, z)` + `(x, y+1, z)` are passable.
    #[inline(always)]
    pub fn is_standable(&self, x: i32, y: i32, z: i32) -> bool {
        let ly = (y & 15) as usize;
        if (1..=14).contains(&ly) {
            let sx = x >> 4;
            let sy = y >> 4;
            let sz = z >> 4;
            let slot = &self.slots[Self::slot_index(sx, sy, sz)];
            if !slot.occupied || slot.tag != [sx, sy, sz] {
                return false;
            }
            let col = slot.sec.cols[FogSection::col_index((x & 15) as usize, (z & 15) as usize)];
            let bits = (col >> ((ly - 1) * 4)) & 0x0FFF;
            let below = NavCell::from_nibble((bits & 0x0F) as u8);
            let feet = NavCell::from_nibble(((bits >> 4) & 0x0F) as u8);
            let head = NavCell::from_nibble(((bits >> 8) & 0x0F) as u8);
            return below.is_standable_floor() && feet.is_passable() && head.is_passable();
        }
        self.get(x, y - 1, z).is_standable_floor()
            && self.get(x, y, z).is_passable()
            && self.get(x, y + 1, z).is_passable()
    }

    /// Returns `true` if `(x, y, z)` and `(x, y+1, z)` are both observed as passable.
    #[inline(always)]
    pub fn has_body_clearance(&self, x: i32, y: i32, z: i32) -> bool {
        self.get(x, y, z).is_passable() && self.get(x, y + 1, z).is_passable()
    }

    /// Records immediate tactile observations around the bot's own body so it knows
    /// its standing cell even before looking straight down.
    pub fn record_bot_contact(
        &mut self,
        feet_x: i32,
        feet_y: i32,
        feet_z: i32,
        on_ground: bool,
        in_water: bool,
        in_lava: bool,
    ) {
        let body_cell = if in_lava {
            NavCell::Hazard
        } else if in_water {
            NavCell::Water
        } else {
            NavCell::Passable
        };
        if self.get(feet_x, feet_y, feet_z).is_unknown() || in_water || in_lava {
            self.set(feet_x, feet_y, feet_z, body_cell);
        }
        if self.get(feet_x, feet_y + 1, feet_z).is_unknown() {
            self.set(feet_x, feet_y + 1, feet_z, NavCell::Passable);
        }
        if on_ground && self.get(feet_x, feet_y - 1, feet_z).is_unknown() {
            self.set(feet_x, feet_y - 1, feet_z, NavCell::Solid);
        }
    }
}

/// Zero-allocation [`RayVisitor`] adapter that populates a [`FogOfWar`] during DDA scans.
pub struct FogRayVisitor<'a> {
    fog: &'a mut FogOfWar,
    palette: &'a NavPalette,
}

impl<'a> FogRayVisitor<'a> {
    pub fn new(fog: &'a mut FogOfWar, palette: &'a NavPalette) -> Self {
        Self { fog, palette }
    }
}

impl RayVisitor for FogRayVisitor<'_> {
    #[inline(always)]
    fn on_air_voxel(&mut self, x: i32, y: i32, z: i32) {
        self.fog.set(x, y, z, NavCell::Passable);
    }

    #[inline(always)]
    fn on_empty_section(&mut self, sx: i32, sy: i32, sz: i32) {
        self.fog.mark_empty_section(sx, sy, sz);
    }

    #[inline(always)]
    fn on_hit(&mut self, hit: &RayHit) {
        let cell = self.palette.classify(hit.state_id, hit.mask);
        self.fog.set(hit.block_x, hit.block_y, hit.block_z, cell);
    }
}
