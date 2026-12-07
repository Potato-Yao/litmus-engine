//! Read-only shared-memory reader for `litmus-server`'s `ShmSectionRing`.
//!
//! Binary layout (`LITMUSR1`, v1, all little-endian):
//! - `[0 .. 4096)`: `ArenaHeader`
//!   - `+0`:  `magic` (`u64` = `0x315253554D54494C`, `"LITMUSR1"`)
//!   - `+8`:  `version` (`u32` = `1`)
//!   - `+12`: `slot_count` (`u32`, positive power of two)
//!   - `+16`: `slot_stride` (`u32` = `16384`)
//!   - `+20`: `meta_stride` (`u32` = `64`)
//!   - `+24`: `meta_offset` (`u64` = `4096`)
//!   - `+32`: `data_offset` (`u64` = `align_up(meta_offset + slot_count * 64, 4096)`)
//!   - `+40`: `write_seq` (`AtomicU64`, release-stored after each publish)
//!   - `+48`: `palette_hash` (`AtomicU64`, release-stored)
//! - `[meta_offset .. data_offset)`: `SlotMeta[slot_count]` (64 bytes per slot)
//!   - `+0`:  `gen` (`AtomicU64`, seqlock: odd = writing, even > 0 = published)
//!   - `+8`:  `dim_id` (`u32`)
//!   - `+12`: `chunk_x` (`i32`)
//!   - `+16`: `section_y` (`i32`)
//!   - `+20`: `chunk_z` (`i32`)
//!   - `+24`: `flags` (`u32`, `FLAG_EMPTY = 1 << 0`, `FLAG_HAS_LIGHT = 1 << 1`)
//!   - `+28`: `non_empty_count` (`u16`)
//! - `[data_offset .. end)`: `SlotData[slot_count]` (16,384 bytes per slot)
//!   - `[0 .. 4096)`:      semantic masks (`[u8; 4096]`)
//!   - `[4096 .. 12288)`:  block state IDs (`[u16; 4096]` LE)
//!   - `[12288 .. 14336)`: sky light (`[u8; 2048]` 4-bit nibbles)
//!   - `[14336 .. 16384)`: block light (`[u8; 2048]` 4-bit nibbles)
//!
//! All reads from the concurrently-mutated mapping go through aligned
//! `AtomicU64` loads bounded by `Acquire` loads/fences on `SlotMeta.gen` so
//! the reader remains data-race-free under the Rust memory model even when
//! the server wraps the ring concurrently.

use std::fmt;
use std::fs::File;
use std::io;
use std::mem::align_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{self, AtomicU64, Ordering};

use memmap2::Mmap;

use crate::vision::chunk::{
    ChunkSection, LIGHT_PLANE_BYTES, MASK_PLANE_BYTES, STATE_ID_PLANE_BYTES, SectionKey,
};

pub const SHM_MAGIC: u64 = 0x3152_5355_4D54_494C; // "LITMUSR1" little-endian
pub const SHM_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const META_STRIDE: usize = 64;
pub const SLOT_STRIDE: usize = 16_384;

pub const MASK_PLANE_OFFSET: usize = 0;
pub const STATE_ID_PLANE_OFFSET: usize = MASK_PLANE_BYTES; // 4096
pub const SKY_LIGHT_PLANE_OFFSET: usize = STATE_ID_PLANE_OFFSET + STATE_ID_PLANE_BYTES; // 12288
pub const BLOCK_LIGHT_PLANE_OFFSET: usize = SKY_LIGHT_PLANE_OFFSET + LIGHT_PLANE_BYTES; // 14336

pub const FLAG_EMPTY: u32 = 1 << 0;
pub const FLAG_HAS_LIGHT: u32 = 1 << 1;

const HEADER_WRITE_SEQ_OFFSET: usize = 40;
const HEADER_PALETTE_HASH_OFFSET: usize = 48;

/// Plain Rust mirror of protobuf `litmus.server.v1.ShmArenaInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShmArenaDescriptor {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub meta_offset: u64,
    pub data_offset: u64,
    pub slot_count: u32,
    pub slot_stride: u32,
}

/// Plain Rust mirror of protobuf `litmus.server.v1.ShmSectionEntry`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShmSectionRef {
    pub dim_id: u32,
    pub chunk_x: i32,
    pub section_y: i32,
    pub chunk_z: i32,
    pub slot_index: i32,
    pub data_offset: u64,
    pub data_size: u32,
    pub generation: u64,
    pub flags: u32,
}

impl ShmSectionRef {
    #[inline(always)]
    pub const fn key(&self) -> SectionKey {
        SectionKey::new(self.dim_id, self.chunk_x, self.section_y, self.chunk_z)
    }

    #[inline(always)]
    pub const fn is_empty_flag(&self) -> bool {
        (self.flags & FLAG_EMPTY) != 0
    }
}

/// Decoded 64-byte slot metadata header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlotMeta {
    pub generation: u64,
    pub dim_id: u32,
    pub chunk_x: i32,
    pub section_y: i32,
    pub chunk_z: i32,
    pub flags: u32,
    pub non_empty_count: u16,
}

impl SlotMeta {
    #[inline(always)]
    pub const fn key(&self) -> SectionKey {
        SectionKey::new(self.dim_id, self.chunk_x, self.section_y, self.chunk_z)
    }

    #[inline(always)]
    pub const fn has_light(&self) -> bool {
        (self.flags & FLAG_HAS_LIGHT) != 0
    }
}

/// Result of loading a `ShmSectionRef` from the arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionSnapshot {
    /// Server reported `FLAG_EMPTY` (`slot_index == -1`); no SHM read performed.
    Empty,
    /// Non-empty section decoded into hot/cold split planes.
    Populated {
        meta: SlotMeta,
        section: ChunkSection,
    },
}

/// Errors produced while opening or reading a `ShmArena`.
#[derive(Debug)]
pub enum ShmError {
    Io(io::Error),
    FileTooSmall {
        actual: usize,
        required: usize,
    },
    UnalignedMapping(usize),
    InvalidMagic {
        actual: u64,
    },
    UnsupportedVersion {
        actual: u32,
    },
    InvalidGeometry(&'static str),
    DescriptorMismatch(&'static str),
    InvalidSlotIndex(i32),
    InvalidEntryGeometry {
        slot_index: u32,
        data_offset: u64,
        data_size: u32,
    },
    SlotWriting {
        slot_index: u32,
        generation: u64,
    },
    StaleSlot {
        slot_index: u32,
        expected: u64,
        actual: u64,
    },
    TornRead {
        slot_index: u32,
        expected: u64,
        after: u64,
    },
    MetadataMismatch {
        expected: SectionKey,
        actual: SectionKey,
    },
}

impl fmt::Display for ShmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "SHM I/O error: {err}"),
            Self::FileTooSmall { actual, required } => {
                write!(
                    f,
                    "SHM file too small: got {actual} bytes, need at least {required}"
                )
            }
            Self::UnalignedMapping(addr) => {
                write!(f, "SHM mapping base address {addr:#x} is not 8-byte aligned")
            }
            Self::InvalidMagic { actual } => {
                write!(
                    f,
                    "invalid SHM magic: expected {SHM_MAGIC:#018x}, got {actual:#018x}"
                )
            }
            Self::UnsupportedVersion { actual } => {
                write!(
                    f,
                    "unsupported SHM version: expected {SHM_VERSION}, got {actual}"
                )
            }
            Self::InvalidGeometry(msg) => write!(f, "invalid SHM header geometry: {msg}"),
            Self::DescriptorMismatch(msg) => write!(f, "SHM descriptor mismatch: {msg}"),
            Self::InvalidSlotIndex(idx) => write!(f, "invalid SHM slot index: {idx}"),
            Self::InvalidEntryGeometry {
                slot_index,
                data_offset,
                data_size,
            } => write!(
                f,
                "SHM entry geometry mismatch for slot {slot_index}: offset={data_offset}, size={data_size}"
            ),
            Self::SlotWriting {
                slot_index,
                generation,
            } => write!(
                f,
                "SHM slot {slot_index} is currently being written (gen={generation})"
            ),
            Self::StaleSlot {
                slot_index,
                expected,
                actual,
            } => write!(
                f,
                "SHM slot {slot_index} is stale: expected gen {expected}, found {actual}"
            ),
            Self::TornRead {
                slot_index,
                expected,
                after,
            } => write!(
                f,
                "SHM slot {slot_index} was overwritten mid-read: expected gen {expected}, observed {after}"
            ),
            Self::MetadataMismatch { expected, actual } => write!(
                f,
                "SHM slot metadata mismatch: expected {expected:?}, found {actual:?}"
            ),
        }
    }
}

impl std::error::Error for ShmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ShmError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Read-only memory-mapped view of `litmus-server`'s `ShmSectionRing`.
pub struct ShmArena {
    mmap: Mmap,
    slot_count: u32,
    meta_offset: usize,
    data_offset: usize,
    total_bytes: usize,
}

impl fmt::Debug for ShmArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmArena")
            .field("slot_count", &self.slot_count)
            .field("meta_offset", &self.meta_offset)
            .field("data_offset", &self.data_offset)
            .field("total_bytes", &self.total_bytes)
            .finish()
    }
}

impl ShmArena {
    /// Opens and validates an existing `LITMUSR1` shared-memory arena read-only.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ShmError> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| ShmError::InvalidGeometry("file length overflows usize"))?;
        if len < HEADER_SIZE {
            return Err(ShmError::FileTooSmall {
                actual: len,
                required: HEADER_SIZE,
            });
        }

        // SAFETY: The file is mapped read-only (`PROT_READ`, `MAP_SHARED`).
        // The single server writer mutates slots in-place without shrinking
        // the file while open, and all reads go through aligned `AtomicU64`
        // loads bounded by the `SlotMeta.gen` seqlock.
        let mmap = unsafe { Mmap::map(&file)? };
        let base_addr = mmap.as_ptr() as usize;
        if !base_addr.is_multiple_of(align_of::<AtomicU64>()) {
            return Err(ShmError::UnalignedMapping(base_addr));
        }
        if mmap.len() < HEADER_SIZE {
            return Err(ShmError::FileTooSmall {
                actual: mmap.len(),
                required: HEADER_SIZE,
            });
        }

        // SAFETY: `mmap.len() >= HEADER_SIZE` and base address is 8-byte aligned.
        let magic = unsafe { load_u64_le_raw(&mmap, 0, Ordering::Acquire) };
        if magic != SHM_MAGIC {
            return Err(ShmError::InvalidMagic { actual: magic });
        }

        let w1 = unsafe { load_u64_ne_bytes(&mmap, 8, Ordering::Acquire) };
        let version = u32::from_le_bytes([w1[0], w1[1], w1[2], w1[3]]);
        let slot_count = u32::from_le_bytes([w1[4], w1[5], w1[6], w1[7]]);
        if version != SHM_VERSION {
            return Err(ShmError::UnsupportedVersion { actual: version });
        }
        if slot_count == 0 || !slot_count.is_power_of_two() {
            return Err(ShmError::InvalidGeometry(
                "slot_count must be a positive power of two",
            ));
        }

        let w2 = unsafe { load_u64_ne_bytes(&mmap, 16, Ordering::Acquire) };
        let slot_stride = u32::from_le_bytes([w2[0], w2[1], w2[2], w2[3]]);
        let meta_stride = u32::from_le_bytes([w2[4], w2[5], w2[6], w2[7]]);
        if slot_stride as usize != SLOT_STRIDE {
            return Err(ShmError::InvalidGeometry("unexpected slot_stride"));
        }
        if meta_stride as usize != META_STRIDE {
            return Err(ShmError::InvalidGeometry("unexpected meta_stride"));
        }

        let meta_offset_u64 = unsafe { load_u64_le_raw(&mmap, 24, Ordering::Acquire) };
        let data_offset_u64 = unsafe { load_u64_le_raw(&mmap, 32, Ordering::Acquire) };

        let meta_offset = usize::try_from(meta_offset_u64)
            .map_err(|_| ShmError::InvalidGeometry("meta_offset overflows usize"))?;
        let data_offset = usize::try_from(data_offset_u64)
            .map_err(|_| ShmError::InvalidGeometry("data_offset overflows usize"))?;

        if meta_offset < HEADER_SIZE || !meta_offset.is_multiple_of(align_of::<AtomicU64>()) {
            return Err(ShmError::InvalidGeometry(
                "meta_offset must be >= HEADER_SIZE and 8-byte aligned",
            ));
        }
        if !data_offset.is_multiple_of(align_of::<AtomicU64>()) {
            return Err(ShmError::InvalidGeometry(
                "data_offset must be 8-byte aligned",
            ));
        }

        let meta_bytes = (slot_count as usize)
            .checked_mul(META_STRIDE)
            .ok_or(ShmError::InvalidGeometry("meta region size overflow"))?;
        let meta_end = meta_offset
            .checked_add(meta_bytes)
            .ok_or(ShmError::InvalidGeometry("meta region end overflow"))?;
        if data_offset < meta_end {
            return Err(ShmError::InvalidGeometry(
                "data_offset overlaps SlotMeta region",
            ));
        }

        let data_bytes = (slot_count as usize)
            .checked_mul(SLOT_STRIDE)
            .ok_or(ShmError::InvalidGeometry("data region size overflow"))?;
        let required_bytes = data_offset
            .checked_add(data_bytes)
            .ok_or(ShmError::InvalidGeometry("total SHM size overflow"))?;
        if mmap.len() < required_bytes {
            return Err(ShmError::FileTooSmall {
                actual: mmap.len(),
                required: required_bytes,
            });
        }

        Ok(Self {
            mmap,
            slot_count,
            meta_offset,
            data_offset,
            total_bytes: required_bytes,
        })
    }

    /// Opens an arena and verifies that its header matches the handshake `ShmArenaDescriptor`.
    pub fn open_verified(descriptor: &ShmArenaDescriptor) -> Result<Self, ShmError> {
        let arena = Self::open(&descriptor.path)?;
        if descriptor.slot_count != arena.slot_count {
            return Err(ShmError::DescriptorMismatch("slot_count mismatch"));
        }
        if descriptor.slot_stride as usize != SLOT_STRIDE {
            return Err(ShmError::DescriptorMismatch("slot_stride mismatch"));
        }
        if descriptor.meta_offset != arena.meta_offset as u64 {
            return Err(ShmError::DescriptorMismatch("meta_offset mismatch"));
        }
        if descriptor.data_offset != arena.data_offset as u64 {
            return Err(ShmError::DescriptorMismatch("data_offset mismatch"));
        }
        if descriptor.size_bytes != arena.total_bytes as u64 {
            return Err(ShmError::DescriptorMismatch("size_bytes mismatch"));
        }
        Ok(arena)
    }

    #[inline(always)]
    pub const fn slot_count(&self) -> u32 {
        self.slot_count
    }

    #[inline(always)]
    pub const fn meta_offset(&self) -> usize {
        self.meta_offset
    }

    #[inline(always)]
    pub const fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[inline(always)]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline(always)]
    pub fn slot_meta_offset(&self, slot_index: u32) -> Option<usize> {
        if slot_index >= self.slot_count {
            return None;
        }
        Some(self.meta_offset + (slot_index as usize) * META_STRIDE)
    }

    #[inline(always)]
    pub fn slot_data_offset(&self, slot_index: u32) -> Option<usize> {
        if slot_index >= self.slot_count {
            return None;
        }
        Some(self.data_offset + (slot_index as usize) * SLOT_STRIDE)
    }

    /// Reads the monotonic `write_seq` published in the arena header.
    #[inline(always)]
    pub fn write_seq(&self) -> u64 {
        // SAFETY: `HEADER_WRITE_SEQ_OFFSET + 8 <= HEADER_SIZE <= self.mmap.len()` and 8-byte aligned.
        unsafe { load_u64_le_raw(&self.mmap, HEADER_WRITE_SEQ_OFFSET, Ordering::Acquire) }
    }

    /// Reads the `palette_hash` published in the arena header.
    #[inline(always)]
    pub fn palette_hash(&self) -> u64 {
        // SAFETY: `HEADER_PALETTE_HASH_OFFSET + 8 <= HEADER_SIZE <= self.mmap.len()` and 8-byte aligned.
        unsafe { load_u64_le_raw(&self.mmap, HEADER_PALETTE_HASH_OFFSET, Ordering::Acquire) }
    }

    /// Reads a specific `(slot_index, expected_gen)` snapshot into `out` using the seqlock protocol.
    ///
    /// On `Err(ShmError::TornRead { .. })`, the contents of `out` are unspecified
    /// and must be discarded by the caller.
    pub fn read_slot_into(
        &self,
        slot_index: u32,
        expected_gen: u64,
        out: &mut ChunkSection,
    ) -> Result<SlotMeta, ShmError> {
        if expected_gen == 0 || (expected_gen & 1) != 0 {
            return Err(ShmError::StaleSlot {
                slot_index,
                expected: expected_gen,
                actual: 0,
            });
        }
        let meta_off = self
            .slot_meta_offset(slot_index)
            .ok_or(ShmError::InvalidSlotIndex(slot_index as i32))?;
        let data_off = self
            .slot_data_offset(slot_index)
            .ok_or(ShmError::InvalidSlotIndex(slot_index as i32))?;

        // 1. Acquire-load generation before reading payload.
        // SAFETY: `meta_off` is 8-byte aligned and within `self.mmap`.
        let gen_before = unsafe { load_u64_le_raw(&self.mmap, meta_off, Ordering::Acquire) };
        if (gen_before & 1) != 0 {
            return Err(ShmError::SlotWriting {
                slot_index,
                generation: gen_before,
            });
        }
        if gen_before != expected_gen {
            return Err(ShmError::StaleSlot {
                slot_index,
                expected: expected_gen,
                actual: gen_before,
            });
        }

        // 2. Read SlotMeta fields and split 16 KB SlotData planes into hot/cold buffers.
        // SAFETY: Both `meta_off` and `data_off` were bounds-checked and 8-byte aligned.
        let meta = unsafe { self.read_slot_meta_relaxed(meta_off, gen_before) };
        unsafe { self.copy_slot_planes_relaxed(data_off, out) };

        // 3. Acquire fence + post-read generation check to detect mid-copy ring wrap.
        atomic::fence(Ordering::Acquire);
        let gen_after = unsafe { load_u64_le_raw(&self.mmap, meta_off, Ordering::Acquire) };
        if gen_after != gen_before {
            return Err(ShmError::TornRead {
                slot_index,
                expected: expected_gen,
                after: gen_after,
            });
        }

        out.set_non_empty_count(meta.non_empty_count);
        out.set_has_light(meta.has_light());
        Ok(meta)
    }

    /// Reads whatever latest committed snapshot is currently in `slot_index`,
    /// retrying up to `max_retries` times if the writer is actively updating it.
    pub fn read_slot_latest_into(
        &self,
        slot_index: u32,
        max_retries: usize,
        out: &mut ChunkSection,
    ) -> Result<SlotMeta, ShmError> {
        let meta_off = self
            .slot_meta_offset(slot_index)
            .ok_or(ShmError::InvalidSlotIndex(slot_index as i32))?;
        let mut last_err = ShmError::StaleSlot {
            slot_index,
            expected: 0,
            actual: 0,
        };
        for _ in 0..=max_retries {
            let gen_now = unsafe { load_u64_le_raw(&self.mmap, meta_off, Ordering::Acquire) };
            if gen_now == 0 {
                return Err(ShmError::StaleSlot {
                    slot_index,
                    expected: 2,
                    actual: 0,
                });
            }
            if (gen_now & 1) != 0 {
                last_err = ShmError::SlotWriting {
                    slot_index,
                    generation: gen_now,
                };
                std::hint::spin_loop();
                continue;
            }
            match self.read_slot_into(slot_index, gen_now, out) {
                Ok(meta) => return Ok(meta),
                Err(
                    err @ (ShmError::SlotWriting { .. }
                    | ShmError::TornRead { .. }
                    | ShmError::StaleSlot { .. }),
                ) => {
                    last_err = err;
                    std::hint::spin_loop();
                }
                Err(err) => return Err(err),
            }
        }
        Err(last_err)
    }

    /// Loads a section referenced by an IPC `ShmSectionEntry` (`ShmSectionRef`).
    ///
    /// Handles `FLAG_EMPTY` (`slot_index == -1`) without touching SHM, verifies
    /// entry geometry and slot metadata coordinates, and returns an owned
    /// hot/cold `SectionSnapshot`.
    pub fn load_section(&self, entry: &ShmSectionRef) -> Result<SectionSnapshot, ShmError> {
        if entry.is_empty_flag() {
            return Ok(SectionSnapshot::Empty);
        }
        let slot_index =
            u32::try_from(entry.slot_index).map_err(|_| ShmError::InvalidSlotIndex(entry.slot_index))?;
        let expected_offset = self
            .slot_data_offset(slot_index)
            .ok_or(ShmError::InvalidSlotIndex(entry.slot_index))?;
        if entry.data_offset != expected_offset as u64 || entry.data_size as usize != SLOT_STRIDE {
            return Err(ShmError::InvalidEntryGeometry {
                slot_index,
                data_offset: entry.data_offset,
                data_size: entry.data_size,
            });
        }

        let mut section = ChunkSection::new_zeroed();
        let meta = self.read_slot_into(slot_index, entry.generation, &mut section)?;
        if meta.key() != entry.key() {
            return Err(ShmError::MetadataMismatch {
                expected: entry.key(),
                actual: meta.key(),
            });
        }
        Ok(SectionSnapshot::Populated { meta, section })
    }

    /// # Safety
    /// Caller must ensure `meta_off` is 8-byte aligned and `meta_off + META_STRIDE <= self.mmap.len()`.
    #[inline]
    unsafe fn read_slot_meta_relaxed(&self, meta_off: usize, generation: u64) -> SlotMeta {
        let w1 = unsafe { load_u64_ne_bytes(&self.mmap, meta_off + 8, Ordering::Relaxed) };
        let w2 = unsafe { load_u64_ne_bytes(&self.mmap, meta_off + 16, Ordering::Relaxed) };
        let w3 = unsafe { load_u64_ne_bytes(&self.mmap, meta_off + 24, Ordering::Relaxed) };

        SlotMeta {
            generation,
            dim_id: u32::from_le_bytes([w1[0], w1[1], w1[2], w1[3]]),
            chunk_x: i32::from_le_bytes([w1[4], w1[5], w1[6], w1[7]]),
            section_y: i32::from_le_bytes([w2[0], w2[1], w2[2], w2[3]]),
            chunk_z: i32::from_le_bytes([w2[4], w2[5], w2[6], w2[7]]),
            flags: u32::from_le_bytes([w3[0], w3[1], w3[2], w3[3]]),
            non_empty_count: u16::from_le_bytes([w3[4], w3[5]]),
        }
    }

    /// Copies the 4 planes of a 16 KB slot into `out`'s hot `masks` and cold `details`.
    ///
    /// # Safety
    /// Caller must ensure `data_off` is 8-byte aligned and `data_off + SLOT_STRIDE <= self.mmap.len()`.
    unsafe fn copy_slot_planes_relaxed(&self, data_off: usize, out: &mut ChunkSection) {
        // Hot plane: 4096 bytes of semantic masks.
        unsafe {
            copy_bytes_atomic_relaxed(
                &self.mmap,
                data_off + MASK_PLANE_OFFSET,
                out.masks_mut(),
            );
        }

        // Cold planes: 8192 bytes LE u16 state IDs + 2048 bytes sky light + 2048 bytes block light.
        let details = out.details_mut();
        unsafe {
            copy_u16_le_atomic_relaxed(
                &self.mmap,
                data_off + STATE_ID_PLANE_OFFSET,
                &mut details.state_ids,
            );
            copy_bytes_atomic_relaxed(
                &self.mmap,
                data_off + SKY_LIGHT_PLANE_OFFSET,
                &mut details.sky_light,
            );
            copy_bytes_atomic_relaxed(
                &self.mmap,
                data_off + BLOCK_LIGHT_PLANE_OFFSET,
                &mut details.block_light,
            );
        }
    }
}

/// # Safety
/// Caller must ensure `offset` is 8-byte aligned and `offset + 8 <= mmap.len()`.
#[inline(always)]
unsafe fn load_u64_ne_bytes(mmap: &Mmap, offset: usize, order: Ordering) -> [u8; 8] {
    debug_assert!(offset.is_multiple_of(align_of::<AtomicU64>()));
    debug_assert!(offset + 8 <= mmap.len());
    let ptr = unsafe { mmap.as_ptr().add(offset) as *const AtomicU64 };
    unsafe { (*ptr).load(order) }.to_ne_bytes()
}

/// # Safety
/// Caller must ensure `offset` is 8-byte aligned and `offset + 8 <= mmap.len()`.
#[inline(always)]
unsafe fn load_u64_le_raw(mmap: &Mmap, offset: usize, order: Ordering) -> u64 {
    u64::from_le_bytes(unsafe { load_u64_ne_bytes(mmap, offset, order) })
}

/// # Safety
/// Caller must ensure `offset` is 8-byte aligned, `dst.len()` is a multiple of 8,
/// and `offset + dst.len() <= mmap.len()`.
#[inline]
unsafe fn copy_bytes_atomic_relaxed(mmap: &Mmap, offset: usize, dst: &mut [u8]) {
    debug_assert!(offset.is_multiple_of(align_of::<AtomicU64>()));
    debug_assert!(dst.len().is_multiple_of(8));
    debug_assert!(offset + dst.len() <= mmap.len());
    let (chunks, _) = dst.as_chunks_mut::<8>();
    for (i, chunk) in chunks.iter_mut().enumerate() {
        *chunk = unsafe { load_u64_ne_bytes(mmap, offset + i * 8, Ordering::Relaxed) };
    }
}

/// # Safety
/// Caller must ensure `offset` is 8-byte aligned, `dst.len()` is a multiple of 4,
/// and `offset + dst.len() * 2 <= mmap.len()`.
#[inline]
unsafe fn copy_u16_le_atomic_relaxed(mmap: &Mmap, offset: usize, dst: &mut [u16]) {
    debug_assert!(offset.is_multiple_of(align_of::<AtomicU64>()));
    debug_assert!(dst.len().is_multiple_of(4));
    debug_assert!(offset + dst.len() * 2 <= mmap.len());
    let (chunks, _) = dst.as_chunks_mut::<4>();
    for (i, chunk) in chunks.iter_mut().enumerate() {
        let b = unsafe { load_u64_ne_bytes(mmap, offset + i * 8, Ordering::Relaxed) };
        chunk[0] = u16::from_le_bytes([b[0], b[1]]);
        chunk[1] = u16::from_le_bytes([b[2], b[3]]);
        chunk[2] = u16::from_le_bytes([b[4], b[5]]);
        chunk[3] = u16::from_le_bytes([b[6], b[7]]);
    }
}
