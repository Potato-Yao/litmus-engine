//! Zero-copy read-only shared-memory reader for `litmus-server`'s `LITMUSS1` SoA slab.
//!
//! Binary layout (`LITMUSS1`, version 1, all little-endian, page-aligned planes):
//! - `[0 .. 4096)`: `ArenaHeader`
//!   - `+0`:  `magic` (`u64` = `0x315353554D54494C`, `"LITMUSS1"`)
//!   - `+8`:  `version` (`u32` = `1`)
//!   - `+12`: `slot_count` (`u32`, positive power of two)
//!   - `+16`: `slot_stride` (`u32` = `16384`)
//!   - `+20`: `meta_stride` (`u32` = `64`)
//!   - `+24`: `meta_offset` (`u64` = `4096`)
//!   - `+32`: `data_offset` (`u64` = `masks_offset`, 4096-aligned)
//!   - `+40`: `write_seq` (`AtomicU64`)
//!   - `+48`: `palette_hash` (`AtomicU64`)
//!   - `+56`: `masks_offset` (`u64`, `slot_count * 4096` bytes — hot DDA plane)
//!   - `+64`: `state_ids_offset` (`u64`, `slot_count * 8192` bytes — cold LE u16 plane)
//!   - `+72`: `sky_light_offset` (`u64`, `slot_count * 2048` bytes — cold 4-bit nibbles)
//!   - `+80`: `block_light_offset` (`u64`, `slot_count * 2048` bytes — cold 4-bit nibbles)
//! - `[meta_offset .. masks_offset)`: `SlotMeta[slot_count]` (64 bytes per slot)
//!   - `+0`:  `gen` (`AtomicU64`: 0 = free, odd = writing/unmapped, even > 0 = live persistent slot)
//!   - `+8`:  `dim_id` (`u32`)
//!   - `+12`: `chunk_x` (`i32`)
//!   - `+16`: `section_y` (`i32`)
//!   - `+20`: `chunk_z` (`i32`)
//!   - `+24`: `flags` (`AtomicU32`: `FLAG_EMPTY`, `FLAG_HAS_LIGHT`, `FLAG_UNMAPPED`)
//!   - `+28`: `non_empty_count` (`AtomicU16`, updated in-place on block patches)
//!
//! All voxel reads go directly through `AtomicU8`/`AtomicU16` relaxed loads on the
//! read-only mapping (compiling to single `mov` instructions on x86-64/ARM64) so DDA
//! achieves true zero-copy with zero heap allocations and data-race-free visibility of
//! in-place server block patches.

use std::fmt;
use std::fs::File;
use std::io;
use std::marker::PhantomData;
use std::mem::align_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};

use memmap2::Mmap;

use crate::vision::chunk::{
    LIGHT_PLANE_BYTES, MASK_PLANE_BYTES, SECTION_SIDE, SECTION_VOLUME, STATE_ID_PLANE_BYTES,
    SectionKey, SemanticFlags, local_index, unpack_nibble,
};

pub const SHM_MAGIC: u64 = 0x3153_5355_4D54_494C; // "LITMUSS1" little-endian
pub const SHM_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const META_STRIDE: usize = 64;
pub const SLOT_STRIDE: usize = 16_384;

pub const FLAG_EMPTY: u32 = 1 << 0;
pub const FLAG_HAS_LIGHT: u32 = 1 << 1;
pub const FLAG_UNMAPPED: u32 = 1 << 2;

const HEADER_WRITE_SEQ_OFFSET: usize = 40;
const HEADER_PALETTE_HASH_OFFSET: usize = 48;
const HEADER_MASKS_OFFSET: usize = 56;
const HEADER_STATE_IDS_OFFSET: usize = 64;
const HEADER_SKY_LIGHT_OFFSET: usize = 72;
const HEADER_BLOCK_LIGHT_OFFSET: usize = 80;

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

    #[inline(always)]
    pub const fn is_unmapped_flag(&self) -> bool {
        (self.flags & FLAG_UNMAPPED) != 0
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

    #[inline(always)]
    pub const fn is_unmapped(&self) -> bool {
        (self.flags & FLAG_UNMAPPED) != 0
    }
}

/// Zero-copy verification result for an incoming `ShmSectionRef`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SectionMapping {
    /// Server reported `FLAG_UNMAPPED`; section should be cleared from `WorldMirror`.
    Unmapped,
    /// Server reported `FLAG_EMPTY` (`slot_index == -1`); no SHM slot used.
    Empty,
    /// Persistent SHM slot verified live and ready for direct zero-copy reads.
    Mapped {
        slot_index: u32,
        generation: u64,
        meta: SlotMeta,
    },
}

/// Errors produced while opening, validating, or mapping a `ShmArena`.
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
    SlotUnmapped {
        slot_index: u32,
    },
    StaleSlot {
        slot_index: u32,
        expected: u64,
        actual: u64,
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
            Self::FileTooSmall { actual, required } => write!(
                f,
                "SHM file too small: got {actual} bytes, need at least {required}"
            ),
            Self::UnalignedMapping(addr) => {
                write!(f, "SHM mapping base address {addr:#x} is not 8-byte aligned")
            }
            Self::InvalidMagic { actual } => write!(
                f,
                "invalid SHM magic: expected {SHM_MAGIC:#018x}, got {actual:#018x}"
            ),
            Self::UnsupportedVersion { actual } => write!(
                f,
                "unsupported SHM version: expected {SHM_VERSION}, got {actual}"
            ),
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
                "SHM slot {slot_index} is currently writing/retired (gen={generation})"
            ),
            Self::SlotUnmapped { slot_index } => {
                write!(f, "SHM slot {slot_index} is marked unmapped")
            }
            Self::StaleSlot {
                slot_index,
                expected,
                actual,
            } => write!(
                f,
                "SHM slot {slot_index} is stale: expected gen {expected}, found {actual}"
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

/// Zero-copy view of a single persistent SHM section slot.
///
/// Holds direct pointers into the SoA planes of `ShmArena` for one `slot_index`.
/// All voxel reads use relaxed atomic loads (`mov` on x86-64/ARM64) so DDA can
/// read directly from SHM with zero copies and zero heap allocations while
/// remaining data-race-free under concurrent in-place `patchBlock` updates.
#[derive(Copy, Clone)]
pub struct ShmSectionView<'a> {
    slot_index: u32,
    meta_ptr: *const u8,
    masks_ptr: *const AtomicU8,
    state_ids_ptr: *const AtomicU16,
    sky_light_ptr: *const AtomicU8,
    block_light_ptr: *const AtomicU8,
    _marker: PhantomData<&'a ShmArena>,
}

// SAFETY: `ShmSectionView` only performs shared read-only atomic loads into the
// read-only `Mmap` tied to lifetime `'a`.
unsafe impl Send for ShmSectionView<'_> {}
unsafe impl Sync for ShmSectionView<'_> {}

impl fmt::Debug for ShmSectionView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmSectionView")
            .field("slot_index", &self.slot_index)
            .field("generation", &self.generation())
            .field("non_empty_count", &self.non_empty_count())
            .finish()
    }
}

impl<'a> ShmSectionView<'a> {
    #[inline(always)]
    pub const fn slot_index(&self) -> u32 {
        self.slot_index
    }

    /// Reads the hot 1-byte semantic bitmask at YZX index `idx` (`0..4096`).
    #[inline(always)]
    pub fn semantic_mask_at(&self, idx: usize) -> SemanticFlags {
        debug_assert!(idx < SECTION_VOLUME);
        // SAFETY: `masks_ptr` points to `MASK_PLANE_BYTES` (4096) valid bytes in `Mmap`.
        let bits = unsafe { (*self.masks_ptr.add(idx)).load(Ordering::Relaxed) };
        SemanticFlags::from_bits(bits)
    }

    /// Reads the hot 1-byte semantic bitmask at local `(x, y, z)` (`0..16`).
    #[inline(always)]
    pub fn semantic_mask(&self, x: usize, y: usize, z: usize) -> SemanticFlags {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.semantic_mask_at(local_index(x, y, z))
    }

    /// Reads the cold `u16` Minecraft block state ID at YZX index `idx` (`0..4096`).
    #[inline(always)]
    pub fn state_id_at(&self, idx: usize) -> u16 {
        debug_assert!(idx < SECTION_VOLUME);
        // SAFETY: `state_ids_ptr` is 2-byte aligned and points to 4096 valid `u16`s in `Mmap`.
        let raw = unsafe { (*self.state_ids_ptr.add(idx)).load(Ordering::Relaxed) };
        u16::from_le(raw)
    }

    /// Reads the cold `u16` Minecraft block state ID at local `(x, y, z)` (`0..16`).
    #[inline(always)]
    pub fn state_id(&self, x: usize, y: usize, z: usize) -> u16 {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.state_id_at(local_index(x, y, z))
    }

    /// Reads the cold 4-bit sky light level (`0..15`) at YZX index `idx` (`0..4096`).
    #[inline(always)]
    pub fn sky_light_at(&self, idx: usize) -> u8 {
        debug_assert!(idx < SECTION_VOLUME);
        // SAFETY: `sky_light_ptr` points to `LIGHT_PLANE_BYTES` (2048) valid bytes in `Mmap`.
        let byte = unsafe { (*self.sky_light_ptr.add(idx >> 1)).load(Ordering::Relaxed) };
        unpack_nibble(byte, idx)
    }

    /// Reads the cold 4-bit sky light level (`0..15`) at local `(x, y, z)` (`0..16`).
    #[inline(always)]
    pub fn sky_light(&self, x: usize, y: usize, z: usize) -> u8 {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.sky_light_at(local_index(x, y, z))
    }

    /// Reads the cold 4-bit block light level (`0..15`) at YZX index `idx` (`0..4096`).
    #[inline(always)]
    pub fn block_light_at(&self, idx: usize) -> u8 {
        debug_assert!(idx < SECTION_VOLUME);
        // SAFETY: `block_light_ptr` points to `LIGHT_PLANE_BYTES` (2048) valid bytes in `Mmap`.
        let byte = unsafe { (*self.block_light_ptr.add(idx >> 1)).load(Ordering::Relaxed) };
        unpack_nibble(byte, idx)
    }

    /// Reads the cold 4-bit block light level (`0..15`) at local `(x, y, z)` (`0..16`).
    #[inline(always)]
    pub fn block_light(&self, x: usize, y: usize, z: usize) -> u8 {
        debug_assert!(x < SECTION_SIDE && y < SECTION_SIDE && z < SECTION_SIDE);
        self.block_light_at(local_index(x, y, z))
    }

    /// Reads `SlotMeta.non_empty_count` (updated in-place on block patches).
    #[inline(always)]
    pub fn non_empty_count(&self) -> u16 {
        // SAFETY: `meta_ptr` is 8-byte aligned, so `meta_ptr + 28` is 4-byte (and 2-byte) aligned.
        let ptr = unsafe { self.meta_ptr.add(28) as *const AtomicU16 };
        u16::from_le(unsafe { (*ptr).load(Ordering::Relaxed) })
    }

    /// Returns `true` when the section currently has zero non-air blocks (O(1) DDA skip).
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.non_empty_count() == 0
    }

    /// Reads `SlotMeta.flags` with Acquire ordering.
    #[inline(always)]
    pub fn flags(&self) -> u32 {
        // SAFETY: `meta_ptr` is 8-byte aligned, so `meta_ptr + 24` is 8-byte (and 4-byte) aligned.
        let ptr = unsafe { self.meta_ptr.add(24) as *const AtomicU32 };
        u32::from_le(unsafe { (*ptr).load(Ordering::Acquire) })
    }

    #[inline(always)]
    pub fn has_light(&self) -> bool {
        (self.flags() & FLAG_HAS_LIGHT) != 0
    }

    #[inline(always)]
    pub fn is_unmapped(&self) -> bool {
        (self.flags() & FLAG_UNMAPPED) != 0
    }

    /// Reads `SlotMeta.gen` with Acquire ordering.
    #[inline(always)]
    pub fn generation(&self) -> u64 {
        // SAFETY: `meta_ptr` is 8-byte aligned.
        let ptr = self.meta_ptr as *const AtomicU64;
        u64::from_le(unsafe { (*ptr).load(Ordering::Acquire) })
    }

    /// Checks whether this slot is still live at `expected_gen` and not unmapped.
    #[inline(always)]
    pub fn is_live(&self, expected_gen: u64) -> bool {
        expected_gen != 0
            && (expected_gen & 1) == 0
            && self.generation() == expected_gen
            && !self.is_unmapped()
    }
}

/// Read-only memory-mapped view of `litmus-server`'s `LITMUSS1` SoA section slab.
pub struct ShmArena {
    mmap: Mmap,
    slot_count: u32,
    meta_offset: usize,
    masks_offset: usize,
    state_ids_offset: usize,
    sky_light_offset: usize,
    block_light_offset: usize,
    total_bytes: usize,
}

impl fmt::Debug for ShmArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmArena")
            .field("slot_count", &self.slot_count)
            .field("meta_offset", &self.meta_offset)
            .field("masks_offset", &self.masks_offset)
            .field("state_ids_offset", &self.state_ids_offset)
            .field("sky_light_offset", &self.sky_light_offset)
            .field("block_light_offset", &self.block_light_offset)
            .field("total_bytes", &self.total_bytes)
            .finish()
    }
}

impl ShmArena {
    /// Opens and validates an existing `LITMUSS1` shared-memory SoA slab read-only.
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

        // SAFETY: File is mapped read-only (`PROT_READ`, `MAP_SHARED`). The server
        // never shrinks the file while open, and all reads go through aligned atomic
        // loads bounded by `SlotMeta.gen` and the server's grace-period reclamation.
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

        let meta_offset = read_header_offset(&mmap, 24, "meta_offset")?;
        let data_offset = read_header_offset(&mmap, 32, "data_offset")?;
        let masks_offset = read_header_offset(&mmap, HEADER_MASKS_OFFSET, "masks_offset")?;
        let state_ids_offset =
            read_header_offset(&mmap, HEADER_STATE_IDS_OFFSET, "state_ids_offset")?;
        let sky_light_offset =
            read_header_offset(&mmap, HEADER_SKY_LIGHT_OFFSET, "sky_light_offset")?;
        let block_light_offset =
            read_header_offset(&mmap, HEADER_BLOCK_LIGHT_OFFSET, "block_light_offset")?;

        if meta_offset < HEADER_SIZE {
            return Err(ShmError::InvalidGeometry(
                "meta_offset must be >= HEADER_SIZE",
            ));
        }
        if data_offset != masks_offset {
            return Err(ShmError::InvalidGeometry(
                "data_offset must equal masks_offset",
            ));
        }

        let slots = slot_count as usize;
        let meta_end = checked_region_end(meta_offset, slots, META_STRIDE)?;
        if masks_offset < meta_end {
            return Err(ShmError::InvalidGeometry(
                "masks_offset overlaps SlotMeta region",
            ));
        }
        let masks_end = checked_region_end(masks_offset, slots, MASK_PLANE_BYTES)?;
        if state_ids_offset < masks_end {
            return Err(ShmError::InvalidGeometry(
                "state_ids_offset overlaps MasksPlane",
            ));
        }
        let state_ids_end = checked_region_end(state_ids_offset, slots, STATE_ID_PLANE_BYTES)?;
        if sky_light_offset < state_ids_end {
            return Err(ShmError::InvalidGeometry(
                "sky_light_offset overlaps StateIdsPlane",
            ));
        }
        let sky_end = checked_region_end(sky_light_offset, slots, LIGHT_PLANE_BYTES)?;
        if block_light_offset < sky_end {
            return Err(ShmError::InvalidGeometry(
                "block_light_offset overlaps SkyLightPlane",
            ));
        }
        let required_bytes = checked_region_end(block_light_offset, slots, LIGHT_PLANE_BYTES)?;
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
            masks_offset,
            state_ids_offset,
            sky_light_offset,
            block_light_offset,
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
        if descriptor.data_offset != arena.masks_offset as u64 {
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
    pub const fn masks_offset(&self) -> usize {
        self.masks_offset
    }

    #[inline(always)]
    pub const fn state_ids_offset(&self) -> usize {
        self.state_ids_offset
    }

    #[inline(always)]
    pub const fn sky_light_offset(&self) -> usize {
        self.sky_light_offset
    }

    #[inline(always)]
    pub const fn block_light_offset(&self) -> usize {
        self.block_light_offset
    }

    #[inline(always)]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline(always)]
    pub fn slot_meta_offset(&self, slot_index: u32) -> Option<usize> {
        (slot_index < self.slot_count)
            .then_some(self.meta_offset + (slot_index as usize) * META_STRIDE)
    }

    #[inline(always)]
    pub fn slot_masks_offset(&self, slot_index: u32) -> Option<usize> {
        (slot_index < self.slot_count)
            .then_some(self.masks_offset + (slot_index as usize) * MASK_PLANE_BYTES)
    }

    /// Reads the monotonic `write_seq` published in the arena header.
    #[inline(always)]
    pub fn write_seq(&self) -> u64 {
        // SAFETY: `HEADER_WRITE_SEQ_OFFSET + 8 <= HEADER_SIZE <= self.mmap.len()`.
        unsafe { load_u64_le_raw(&self.mmap, HEADER_WRITE_SEQ_OFFSET, Ordering::Acquire) }
    }

    /// Reads the `palette_hash` published in the arena header.
    #[inline(always)]
    pub fn palette_hash(&self) -> u64 {
        // SAFETY: `HEADER_PALETTE_HASH_OFFSET + 8 <= HEADER_SIZE <= self.mmap.len()`.
        unsafe { load_u64_le_raw(&self.mmap, HEADER_PALETTE_HASH_OFFSET, Ordering::Acquire) }
    }

    /// Returns a zero-copy `ShmSectionView` pointing directly at `slot_index`'s SoA planes.
    #[inline(always)]
    pub fn section_view(&self, slot_index: u32) -> Option<ShmSectionView<'_>> {
        if slot_index >= self.slot_count {
            return None;
        }
        let s = slot_index as usize;
        let base = self.mmap.as_ptr();
        // SAFETY: All 5 plane regions were bounds-checked and 8-byte aligned during `open()`.
        unsafe {
            Some(ShmSectionView {
                slot_index,
                meta_ptr: base.add(self.meta_offset + s * META_STRIDE),
                masks_ptr: base.add(self.masks_offset + s * MASK_PLANE_BYTES) as *const AtomicU8,
                state_ids_ptr: base.add(self.state_ids_offset + s * STATE_ID_PLANE_BYTES)
                    as *const AtomicU16,
                sky_light_ptr: base.add(self.sky_light_offset + s * LIGHT_PLANE_BYTES)
                    as *const AtomicU8,
                block_light_ptr: base.add(self.block_light_offset + s * LIGHT_PLANE_BYTES)
                    as *const AtomicU8,
                _marker: PhantomData,
            })
        }
    }

    /// Reads `SlotMeta` for `slot_index` if it is currently live (even `gen > 0` and not unmapped).
    ///
    /// Useful for standalone inspection tools that attach directly to an active SHM file
    /// without receiving prior `ShmSectionBatch` frames over UDS.
    pub fn read_live_slot_meta(&self, slot_index: u32) -> Option<SlotMeta> {
        let meta_off = self.slot_meta_offset(slot_index)?;
        // SAFETY: `meta_off` is 8-byte aligned and bounds-checked.
        let gen_before = unsafe { load_u64_le_raw(&self.mmap, meta_off, Ordering::Acquire) };
        if gen_before == 0 || (gen_before & 1) != 0 {
            return None;
        }
        let meta = unsafe { self.read_slot_meta_relaxed(meta_off, gen_before) };
        if meta.is_unmapped() {
            return None;
        }
        let gen_after = unsafe { load_u64_le_raw(&self.mmap, meta_off, Ordering::Acquire) };
        (gen_after == gen_before).then_some(meta)
    }

    /// Validates an incoming IPC `ShmSectionRef` without copying any voxel data.
    pub fn verify_entry(&self, entry: &ShmSectionRef) -> Result<SectionMapping, ShmError> {
        if entry.is_unmapped_flag() {
            return Ok(SectionMapping::Unmapped);
        }
        if entry.is_empty_flag() {
            return Ok(SectionMapping::Empty);
        }
        if entry.generation == 0 || (entry.generation & 1) != 0 {
            return Err(ShmError::StaleSlot {
                slot_index: entry.slot_index.max(0) as u32,
                expected: entry.generation,
                actual: 0,
            });
        }
        let slot_index = u32::try_from(entry.slot_index)
            .map_err(|_| ShmError::InvalidSlotIndex(entry.slot_index))?;
        let expected_offset = self
            .slot_masks_offset(slot_index)
            .ok_or(ShmError::InvalidSlotIndex(entry.slot_index))?;
        if entry.data_offset != expected_offset as u64
            || entry.data_size as usize != MASK_PLANE_BYTES
        {
            return Err(ShmError::InvalidEntryGeometry {
                slot_index,
                data_offset: entry.data_offset,
                data_size: entry.data_size,
            });
        }

        let meta_off = self
            .slot_meta_offset(slot_index)
            .ok_or(ShmError::InvalidSlotIndex(entry.slot_index))?;
        // SAFETY: `meta_off` is 8-byte aligned and bounds-checked.
        let gen_now = unsafe { load_u64_le_raw(&self.mmap, meta_off, Ordering::Acquire) };
        if (gen_now & 1) != 0 {
            return Err(ShmError::SlotWriting {
                slot_index,
                generation: gen_now,
            });
        }
        if gen_now != entry.generation {
            return Err(ShmError::StaleSlot {
                slot_index,
                expected: entry.generation,
                actual: gen_now,
            });
        }

        let meta = unsafe { self.read_slot_meta_relaxed(meta_off, gen_now) };
        if meta.is_unmapped() {
            return Err(ShmError::SlotUnmapped { slot_index });
        }
        if meta.key() != entry.key() {
            return Err(ShmError::MetadataMismatch {
                expected: entry.key(),
                actual: meta.key(),
            });
        }

        Ok(SectionMapping::Mapped {
            slot_index,
            generation: gen_now,
            meta,
        })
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
}

fn read_header_offset(mmap: &Mmap, offset: usize, _name: &'static str) -> Result<usize, ShmError> {
    // SAFETY: Caller only passes 8-byte aligned header offsets `< HEADER_SIZE <= mmap.len()`.
    let raw = unsafe { load_u64_le_raw(mmap, offset, Ordering::Acquire) };
    let val =
        usize::try_from(raw).map_err(|_| ShmError::InvalidGeometry("header offset overflows usize"))?;
    if !val.is_multiple_of(align_of::<AtomicU64>()) {
        return Err(ShmError::InvalidGeometry(
            "header offset must be 8-byte aligned",
        ));
    }
    Ok(val)
}

fn checked_region_end(offset: usize, count: usize, stride: usize) -> Result<usize, ShmError> {
    let bytes = count
        .checked_mul(stride)
        .ok_or(ShmError::InvalidGeometry("SHM plane size overflow"))?;
    offset
        .checked_add(bytes)
        .ok_or(ShmError::InvalidGeometry("SHM plane end overflow"))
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
