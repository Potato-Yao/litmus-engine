//! Zero-copy shared world mirror mapping `(dim_id, cx, sy, cz)` to persistent SHM slot IDs.
//!
//! No voxel data is copied or heap-allocated per section: each `ChunkColumn`
//! stores only lightweight `SectionSlot` handles pointing directly into
//! `ShmArena`'s contiguous SoA planes.

use std::collections::HashMap;

use crate::vision::chunk::{SectionKey, SemanticFlags};
use crate::vision::shm::{SectionMapping, ShmArena, ShmError, ShmSectionRef, ShmSectionView};

/// Default vertical section range matching Minecraft 1.18+ Overworld (`y in [-64, 319]`).
pub const DEFAULT_MIN_SECTION_Y: i32 = -4;
pub const DEFAULT_SECTION_COUNT: usize = 24;

/// Lightweight handle for one 16x16x16 section inside a `ChunkColumn`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SectionSlot {
    /// Not yet streamed or already unmapped by `litmus-server`.
    Unloaded,
    /// Confirmed all-air (`FLAG_EMPTY`); no SHM slot consumed, O(1) DDA skip.
    Empty,
    /// Zero-copy handle to a persistent slot in `ShmArena`.
    Mapped { slot_index: u32, generation: u64 },
}

impl SectionSlot {
    #[inline(always)]
    pub const fn is_loaded(self) -> bool {
        !matches!(self, Self::Unloaded)
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline(always)]
    pub const fn slot_index(self) -> Option<u32> {
        match self {
            Self::Mapped { slot_index, .. } => Some(slot_index),
            Self::Unloaded | Self::Empty => None,
        }
    }

    /// Resolves a zero-copy `ShmSectionView` if mapped and still live in `arena`.
    #[inline(always)]
    pub fn view<'a>(self, arena: &'a ShmArena) -> Option<ShmSectionView<'a>> {
        let Self::Mapped {
            slot_index,
            generation,
        } = self
        else {
            return None;
        };
        let view = arena.section_view(slot_index)?;
        view.is_live(generation).then_some(view)
    }
}

/// Vertical column of `SectionSlot` handles for a single `(dim_id, chunk_x, chunk_z)`.
///
/// Defaults to the standard Overworld span `section_y in [-4, 19]` (24 sections)
/// for direct O(1) array indexing during DDA, and dynamically expands if a
/// dimension streams sections outside that range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkColumn {
    min_section_y: i32,
    sections: Vec<SectionSlot>,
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
            sections: vec![SectionSlot::Unloaded; section_count],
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
    pub fn sections(&self) -> &[SectionSlot] {
        &self.sections
    }

    #[inline(always)]
    pub fn section(&self, section_y: i32) -> SectionSlot {
        let Some(idx) = self.index_of(section_y) else {
            return SectionSlot::Unloaded;
        };
        self.sections[idx]
    }

    pub fn set_section(&mut self, section_y: i32, slot: SectionSlot) {
        self.ensure_section_y(section_y);
        let idx = (section_y - self.min_section_y) as usize;
        self.sections[idx] = slot;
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
            let mut new_sections = vec![SectionSlot::Unloaded; prepend + self.sections.len()];
            new_sections[prepend..].copy_from_slice(&self.sections);
            self.sections = new_sections;
            self.min_section_y = section_y;
        } else {
            let idx = (section_y - self.min_section_y) as usize;
            if idx >= self.sections.len() {
                self.sections.resize(idx + 1, SectionSlot::Unloaded);
            }
        }
    }
}

/// Outcome of ingesting a single `ShmSectionRef`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IngestOutcome {
    Mapped,
    Empty,
    Unmapped,
}

/// A single entry that failed validation during `WorldMirror::ingest_shm_batch`.
#[derive(Debug)]
pub struct IngestFailure {
    pub entry: ShmSectionRef,
    pub error: ShmError,
}

/// Summary returned by `WorldMirror::ingest_shm_batch`.
#[derive(Debug, Default)]
pub struct IngestReport {
    pub mapped: usize,
    pub empty: usize,
    pub unmapped: usize,
    pub failures: Vec<IngestFailure>,
}

impl IngestReport {
    pub fn total_applied(&self) -> usize {
        self.mapped + self.empty + self.unmapped
    }

    pub fn has_failures(&self) -> bool {
        !self.failures.is_empty()
    }
}

/// Zero-copy world index mapping chunk coordinates to persistent `ShmArena` slots.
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
    pub fn get_section(&self, key: SectionKey) -> SectionSlot {
        self.columns
            .get(&(key.dim_id, key.chunk_x, key.chunk_z))
            .map_or(SectionSlot::Unloaded, |col| col.section(key.section_y))
    }

    /// Resolves a zero-copy `ShmSectionView` directly into `arena` for `key`.
    #[inline(always)]
    pub fn section_view<'a>(
        &self,
        arena: &'a ShmArena,
        key: SectionKey,
    ) -> Option<ShmSectionView<'a>> {
        self.get_section(key).view(arena)
    }

    /// Convenience zero-copy world-coordinate semantic mask lookup.
    #[inline(always)]
    pub fn block_mask(
        &self,
        arena: &ShmArena,
        dim_id: u32,
        block_x: i32,
        block_y: i32,
        block_z: i32,
    ) -> Option<SemanticFlags> {
        let key = SectionKey::new(dim_id, block_x >> 4, block_y >> 4, block_z >> 4);
        match self.get_section(key) {
            SectionSlot::Unloaded => None,
            SectionSlot::Empty => Some(SemanticFlags::NONE),
            slot @ SectionSlot::Mapped { .. } => {
                let view = slot.view(arena)?;
                Some(view.semantic_mask(
                    (block_x & 15) as usize,
                    (block_y & 15) as usize,
                    (block_z & 15) as usize,
                ))
            }
        }
    }

    /// Convenience zero-copy world-coordinate block state ID lookup.
    #[inline(always)]
    pub fn block_state_id(
        &self,
        arena: &ShmArena,
        dim_id: u32,
        block_x: i32,
        block_y: i32,
        block_z: i32,
    ) -> Option<u16> {
        let key = SectionKey::new(dim_id, block_x >> 4, block_y >> 4, block_z >> 4);
        match self.get_section(key) {
            SectionSlot::Unloaded => None,
            SectionSlot::Empty => Some(0),
            slot @ SectionSlot::Mapped { .. } => {
                let view = slot.view(arena)?;
                Some(view.state_id(
                    (block_x & 15) as usize,
                    (block_y & 15) as usize,
                    (block_z & 15) as usize,
                ))
            }
        }
    }

    pub fn remove_chunk(&mut self, dim_id: u32, chunk_x: i32, chunk_z: i32) -> Option<ChunkColumn> {
        self.columns.remove(&(dim_id, chunk_x, chunk_z))
    }

    /// Validates and records one `ShmSectionRef` without copying any voxel data.
    ///
    /// Leaves the mirror untouched if `arena.verify_entry(entry)` fails.
    pub fn ingest_shm_entry(
        &mut self,
        arena: &ShmArena,
        entry: &ShmSectionRef,
    ) -> Result<IngestOutcome, ShmError> {
        match arena.verify_entry(entry)? {
            SectionMapping::Unmapped => {
                if let Some(column) = self
                    .columns
                    .get_mut(&(entry.dim_id, entry.chunk_x, entry.chunk_z))
                {
                    column.set_section(entry.section_y, SectionSlot::Unloaded);
                }
                Ok(IngestOutcome::Unmapped)
            }
            SectionMapping::Empty => {
                let column = self
                    .columns
                    .entry((entry.dim_id, entry.chunk_x, entry.chunk_z))
                    .or_default();
                column.set_section(entry.section_y, SectionSlot::Empty);
                Ok(IngestOutcome::Empty)
            }
            SectionMapping::Mapped {
                slot_index,
                generation,
                ..
            } => {
                let column = self
                    .columns
                    .entry((entry.dim_id, entry.chunk_x, entry.chunk_z))
                    .or_default();
                column.set_section(
                    entry.section_y,
                    SectionSlot::Mapped {
                        slot_index,
                        generation,
                    },
                );
                Ok(IngestOutcome::Mapped)
            }
        }
    }

    /// Rebuilds/updates the mirror by scanning all live `SlotMeta` entries directly in `arena`.
    ///
    /// Returns the number of live slots indexed. Useful for standalone preview/debug tools
    /// attaching to a running `litmus-server` SHM file without a UDS session.
    pub fn sync_from_arena(&mut self, arena: &ShmArena) -> usize {
        self.columns.clear();
        let mut count = 0usize;
        for slot_index in 0..arena.slot_count() {
            if let Some(meta) = arena.read_live_slot_meta(slot_index) {
                let column = self
                    .columns
                    .entry((meta.dim_id, meta.chunk_x, meta.chunk_z))
                    .or_default();
                column.set_section(
                    meta.section_y,
                    SectionSlot::Mapped {
                        slot_index,
                        generation: meta.generation,
                    },
                );
                count += 1;
            }
        }
        count
    }

    /// Ingests a batch of `ShmSectionRef` entries, continuing past individual
    /// validation failures and reporting them in `IngestReport::failures`.
    pub fn ingest_shm_batch(
        &mut self,
        arena: &ShmArena,
        entries: &[ShmSectionRef],
    ) -> IngestReport {
        let mut report = IngestReport::default();
        for &entry in entries {
            match self.ingest_shm_entry(arena, &entry) {
                Ok(IngestOutcome::Mapped) => report.mapped += 1,
                Ok(IngestOutcome::Empty) => report.empty += 1,
                Ok(IngestOutcome::Unmapped) => report.unmapped += 1,
                Err(error) => report.failures.push(IngestFailure { entry, error }),
            }
        }
        report
    }
}
