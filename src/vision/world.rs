//! Shared world mirror holding loaded chunk columns for vision DDA and delta updates.

use std::collections::HashMap;

use crate::vision::chunk::{ChunkSection, MASK_PLANE_BYTES, SectionKey};
use crate::vision::shm::{SectionSnapshot, ShmArena, ShmError, ShmSectionRef};

/// Default vertical section range matching Minecraft 1.18+ Overworld (`y in [-64, 319]`).
pub const DEFAULT_MIN_SECTION_Y: i32 = -4;
pub const DEFAULT_SECTION_COUNT: usize = 24;

/// State of a single 16x16x16 section inside a `ChunkColumn`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionState {
    /// Not yet streamed from `litmus-server`.
    Unloaded,
    /// Confirmed all-air (`FLAG_EMPTY`); zero heap allocation, O(1) DDA skip.
    Empty,
    /// Populated with hot/cold split voxel planes.
    Populated(ChunkSection),
}

impl SectionState {
    #[inline(always)]
    pub const fn is_loaded(&self) -> bool {
        !matches!(self, Self::Unloaded)
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        match self {
            Self::Unloaded => false,
            Self::Empty => true,
            Self::Populated(sec) => sec.is_empty(),
        }
    }

    #[inline(always)]
    pub const fn as_populated(&self) -> Option<&ChunkSection> {
        match self {
            Self::Populated(sec) => Some(sec),
            Self::Unloaded | Self::Empty => None,
        }
    }

    #[inline(always)]
    pub fn as_populated_mut(&mut self) -> Option<&mut ChunkSection> {
        match self {
            Self::Populated(sec) => Some(sec),
            Self::Unloaded | Self::Empty => None,
        }
    }

    #[inline(always)]
    pub fn masks(&self) -> Option<&[u8; MASK_PLANE_BYTES]> {
        self.as_populated().map(ChunkSection::masks)
    }
}

/// Vertical column of 16x16x16 sections for a single `(dim_id, chunk_x, chunk_z)`.
///
/// Defaults to the standard Overworld span `section_y in [-4, 19]` (24 sections)
/// for direct O(1) array indexing during DDA, and dynamically expands if a
/// dimension streams sections outside that range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkColumn {
    min_section_y: i32,
    sections: Vec<SectionState>,
}

impl Default for ChunkColumn {
    fn default() -> Self {
        Self::new(DEFAULT_MIN_SECTION_Y, DEFAULT_SECTION_COUNT)
    }
}

impl ChunkColumn {
    pub fn new(min_section_y: i32, section_count: usize) -> Self {
        Self {
            min_section_y,
            sections: vec![SectionState::Unloaded; section_count],
        }
    }

    #[inline(always)]
    pub const fn min_section_y(&self) -> i32 {
        self.min_section_y
    }

    #[inline(always)]
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    #[inline(always)]
    pub fn sections(&self) -> &[SectionState] {
        &self.sections
    }

    #[inline(always)]
    pub fn section(&self, section_y: i32) -> &SectionState {
        let Some(idx) = self.index_of(section_y) else {
            return &SectionState::Unloaded;
        };
        &self.sections[idx]
    }

    #[inline(always)]
    pub fn section_mut(&mut self, section_y: i32) -> Option<&mut SectionState> {
        let idx = self.index_of(section_y)?;
        Some(&mut self.sections[idx])
    }

    pub fn set_section(&mut self, section_y: i32, state: SectionState) {
        self.ensure_section_y(section_y);
        let idx = (section_y - self.min_section_y) as usize;
        self.sections[idx] = state;
    }

    #[inline(always)]
    fn index_of(&self, section_y: i32) -> Option<usize> {
        let offset = section_y.checked_sub(self.min_section_y)?;
        let idx = usize::try_from(offset).ok()?;
        (idx < self.sections.len()).then_some(idx)
    }

    fn ensure_section_y(&mut self, section_y: i32) {
        if section_y < self.min_section_y {
            let prepend = (self.min_section_y - section_y) as usize;
            let mut new_sections = vec![SectionState::Unloaded; prepend + self.sections.len()];
            new_sections[prepend..].swap_with_slice(&mut self.sections);
            self.sections = new_sections;
            self.min_section_y = section_y;
        } else {
            let idx = (section_y - self.min_section_y) as usize;
            if idx >= self.sections.len() {
                self.sections.resize(idx + 1, SectionState::Unloaded);
            }
        }
    }
}

/// A single entry that failed to load during `WorldMirror::ingest_shm_batch`.
#[derive(Debug)]
pub struct IngestFailure {
    pub entry: ShmSectionRef,
    pub error: ShmError,
}

/// Summary returned by `WorldMirror::ingest_shm_batch`.
#[derive(Debug, Default)]
pub struct IngestReport {
    pub loaded_populated: usize,
    pub loaded_empty: usize,
    pub failures: Vec<IngestFailure>,
}

impl IngestReport {
    pub fn total_loaded(&self) -> usize {
        self.loaded_populated + self.loaded_empty
    }

    pub fn has_failures(&self) -> bool {
        !self.failures.is_empty()
    }
}

/// Shared multi-bot world mirror populated from `ShmArena` and updated by block deltas.
#[derive(Debug, Default)]
pub struct WorldMirror {
    columns: HashMap<(u32, i32, i32), ChunkColumn>,
}

impl WorldMirror {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline(always)]
    pub fn chunk_count(&self) -> usize {
        self.columns.len()
    }

    #[inline(always)]
    pub fn get_chunk(&self, dim_id: u32, chunk_x: i32, chunk_z: i32) -> Option<&ChunkColumn> {
        self.columns.get(&(dim_id, chunk_x, chunk_z))
    }

    #[inline(always)]
    pub fn get_section(&self, key: SectionKey) -> &SectionState {
        self.columns
            .get(&(key.dim_id, key.chunk_x, key.chunk_z))
            .map_or(&SectionState::Unloaded, |col| col.section(key.section_y))
    }

    pub fn remove_chunk(&mut self, dim_id: u32, chunk_x: i32, chunk_z: i32) -> Option<ChunkColumn> {
        self.columns.remove(&(dim_id, chunk_x, chunk_z))
    }

    /// Loads one `ShmSectionRef` from `arena` and stores it in the mirror.
    ///
    /// Leaves the mirror untouched if the SHM read fails (e.g. `StaleSlot` or `TornRead`).
    pub fn ingest_shm_entry(
        &mut self,
        arena: &ShmArena,
        entry: &ShmSectionRef,
    ) -> Result<bool, ShmError> {
        let snapshot = arena.load_section(entry)?;
        let column = self
            .columns
            .entry((entry.dim_id, entry.chunk_x, entry.chunk_z))
            .or_default();
        match snapshot {
            SectionSnapshot::Empty => {
                column.set_section(entry.section_y, SectionState::Empty);
                Ok(false)
            }
            SectionSnapshot::Populated { section, .. } => {
                column.set_section(entry.section_y, SectionState::Populated(section));
                Ok(true)
            }
        }
    }

    /// Ingests a batch of `ShmSectionRef` entries, continuing past individual
    /// slot failures and reporting them in `IngestReport::failures`.
    pub fn ingest_shm_batch(
        &mut self,
        arena: &ShmArena,
        entries: &[ShmSectionRef],
    ) -> IngestReport {
        let mut report = IngestReport::default();
        for &entry in entries {
            match self.ingest_shm_entry(arena, &entry) {
                Ok(true) => report.loaded_populated += 1,
                Ok(false) => report.loaded_empty += 1,
                Err(error) => report.failures.push(IngestFailure { entry, error }),
            }
        }
        report
    }

    /// Applies a single world-coordinate block delta (from `BlockDeltaBatch`).
    ///
    /// Returns `true` if the target section was loaded and updated, or `false`
    /// if the section has not been streamed yet.
    pub fn apply_block_delta(
        &mut self,
        dim_id: u32,
        block_x: i32,
        block_y: i32,
        block_z: i32,
        state_id: u16,
        semantic_mask: u8,
    ) -> bool {
        let chunk_x = block_x >> 4;
        let section_y = block_y >> 4;
        let chunk_z = block_z >> 4;
        let lx = (block_x & 15) as usize;
        let ly = (block_y & 15) as usize;
        let lz = (block_z & 15) as usize;

        let Some(column) = self.columns.get_mut(&(dim_id, chunk_x, chunk_z)) else {
            return false;
        };
        let Some(slot) = column.section_mut(section_y) else {
            return false;
        };
        match slot {
            SectionState::Unloaded => false,
            SectionState::Empty => {
                if state_id != 0 || semantic_mask != 0 {
                    let mut section = ChunkSection::new_zeroed();
                    section.apply_block_delta(lx, ly, lz, state_id, semantic_mask);
                    *slot = SectionState::Populated(section);
                }
                true
            }
            SectionState::Populated(section) => {
                section.apply_block_delta(lx, ly, lz, state_id, semantic_mask);
                true
            }
        }
    }
}
