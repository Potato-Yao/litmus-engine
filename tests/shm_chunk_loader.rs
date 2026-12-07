use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use memmap2::MmapMut;

use litmus_engine::vision::{
    FLAG_EMPTY, FLAG_HAS_LIGHT, FLAG_UNMAPPED, HEADER_SIZE, LIGHT_PLANE_BYTES, MASK_PLANE_BYTES,
    META_STRIDE, SHM_MAGIC, SHM_VERSION, SLOT_STRIDE, STATE_ID_PLANE_BYTES, SectionKey,
    SectionMapping, SectionSlot, SemanticFlags, ShmArena, ShmArenaDescriptor, ShmError,
    ShmSectionRef, WorldMirror, local_index,
};

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "litmus_shm_v2_test_{label}_{}_{}_{}.shm",
            std::process::id(),
            nanos,
            id
        ));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Synthetic `LITMUSS2` SoA slab writer mirroring `ShmSectionRing.java` byte-for-byte.
struct TestSoaSlab {
    _file: TempFile,
    mmap: MmapMut,
    slot_count: u32,
    meta_offset: usize,
    masks_offset: usize,
    state_ids_offset: usize,
    sky_light_offset: usize,
    block_light_offset: usize,
    total_bytes: usize,
    write_seq: u64,
    active: HashMap<SectionKey, u32>,
    free: VecDeque<u32>,
}

impl TestSoaSlab {
    fn create(label: &str, slot_count: u32) -> Self {
        assert!(slot_count > 0 && slot_count.is_power_of_two());
        let temp = TempFile::new(label);
        let slots = slot_count as usize;
        let meta_offset = HEADER_SIZE;
        let masks_offset = align_up(meta_offset + slots * META_STRIDE, HEADER_SIZE);
        let state_ids_offset = masks_offset + slots * MASK_PLANE_BYTES;
        let sky_light_offset = state_ids_offset + slots * STATE_ID_PLANE_BYTES;
        let block_light_offset = sky_light_offset + slots * LIGHT_PLANE_BYTES;
        let total_bytes = block_light_offset + slots * LIGHT_PLANE_BYTES;

        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(temp.path())
            .expect("create shm file");
        file.set_len(total_bytes as u64).expect("set shm file len");

        let mut mmap = unsafe { MmapMut::map_mut(&file).expect("mmap mut") };
        mmap[0..8].copy_from_slice(&SHM_MAGIC.to_le_bytes());
        mmap[8..12].copy_from_slice(&SHM_VERSION.to_le_bytes());
        mmap[12..16].copy_from_slice(&slot_count.to_le_bytes());
        mmap[16..20].copy_from_slice(&(SLOT_STRIDE as u32).to_le_bytes());
        mmap[20..24].copy_from_slice(&(META_STRIDE as u32).to_le_bytes());
        mmap[24..32].copy_from_slice(&(meta_offset as u64).to_le_bytes());
        mmap[32..40].copy_from_slice(&(masks_offset as u64).to_le_bytes());
        mmap[56..64].copy_from_slice(&(masks_offset as u64).to_le_bytes());
        mmap[64..72].copy_from_slice(&(state_ids_offset as u64).to_le_bytes());
        mmap[72..80].copy_from_slice(&(sky_light_offset as u64).to_le_bytes());
        mmap[80..88].copy_from_slice(&(block_light_offset as u64).to_le_bytes());

        let slab = Self {
            _file: temp,
            mmap,
            slot_count,
            meta_offset,
            masks_offset,
            state_ids_offset,
            sky_light_offset,
            block_light_offset,
            total_bytes,
            write_seq: 0,
            active: HashMap::new(),
            free: (0..slot_count).collect(),
        };
        slab.store_u64_release(40, 0);
        slab.store_u64_release(48, 0);
        slab
    }

    fn path(&self) -> &Path {
        self._file.path()
    }

    fn descriptor(&self) -> ShmArenaDescriptor {
        ShmArenaDescriptor {
            path: self.path().to_path_buf(),
            size_bytes: self.total_bytes as u64,
            meta_offset: self.meta_offset as u64,
            data_offset: self.masks_offset as u64,
            slot_count: self.slot_count,
            slot_stride: SLOT_STRIDE as u32,
        }
    }

    fn set_palette_hash(&self, hash: u64) {
        self.store_u64_release(48, hash);
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_section(
        &mut self,
        dim_id: u32,
        chunk_x: i32,
        section_y: i32,
        chunk_z: i32,
        flags: u32,
        non_empty_count: u16,
        masks: &[u8; MASK_PLANE_BYTES],
        state_ids_le: &[u8; STATE_ID_PLANE_BYTES],
        sky_light: Option<&[u8; LIGHT_PLANE_BYTES]>,
        block_light: Option<&[u8; LIGHT_PLANE_BYTES]>,
    ) -> ShmSectionRef {
        let key = SectionKey::new(dim_id, chunk_x, section_y, chunk_z);
        let slot = if let Some(&existing) = self.active.get(&key) {
            existing
        } else {
            self.free.pop_front().expect("free slot available")
        };

        let s = slot as usize;
        let meta_off = self.meta_offset + s * META_STRIDE;
        let prev_gen = self.load_u64_relaxed(meta_off);
        let writing_gen = if (prev_gen & 1) == 0 {
            prev_gen + 1
        } else {
            prev_gen
        };
        let published_gen = writing_gen + 1;

        self.store_u64_release(meta_off, writing_gen);
        self.mmap[meta_off + 8..meta_off + 12].copy_from_slice(&dim_id.to_le_bytes());
        self.mmap[meta_off + 12..meta_off + 16].copy_from_slice(&chunk_x.to_le_bytes());
        self.mmap[meta_off + 16..meta_off + 20].copy_from_slice(&section_y.to_le_bytes());
        self.mmap[meta_off + 20..meta_off + 24].copy_from_slice(&chunk_z.to_le_bytes());
        self.store_u32_release(meta_off + 24, flags & !FLAG_UNMAPPED);
        self.store_u16_release(meta_off + 28, non_empty_count);

        let masks_off = self.masks_offset + s * MASK_PLANE_BYTES;
        self.mmap[masks_off..masks_off + MASK_PLANE_BYTES].copy_from_slice(masks);

        let ids_off = self.state_ids_offset + s * STATE_ID_PLANE_BYTES;
        self.mmap[ids_off..ids_off + STATE_ID_PLANE_BYTES].copy_from_slice(state_ids_le);

        let sky_off = self.sky_light_offset + s * LIGHT_PLANE_BYTES;
        if let Some(sky) = sky_light {
            self.mmap[sky_off..sky_off + LIGHT_PLANE_BYTES].copy_from_slice(sky);
        } else {
            self.mmap[sky_off..sky_off + LIGHT_PLANE_BYTES].fill(0);
        }

        let block_off = self.block_light_offset + s * LIGHT_PLANE_BYTES;
        if let Some(block) = block_light {
            self.mmap[block_off..block_off + LIGHT_PLANE_BYTES].copy_from_slice(block);
        } else {
            self.mmap[block_off..block_off + LIGHT_PLANE_BYTES].fill(0);
        }

        self.store_u64_release(meta_off, published_gen);
        self.write_seq += 1;
        self.store_u64_release(40, self.write_seq);
        self.active.insert(key, slot);

        ShmSectionRef {
            dim_id,
            chunk_x,
            section_y,
            chunk_z,
            slot_index: slot as i32,
            data_offset: masks_off as u64,
            data_size: MASK_PLANE_BYTES as u32,
            generation: published_gen,
            flags: flags & !FLAG_UNMAPPED,
        }
    }

    fn patch_block(
        &mut self,
        dim_id: u32,
        block_x: i32,
        block_y: i32,
        block_z: i32,
        state_id: u16,
        semantic_mask: u8,
    ) -> bool {
        let key = SectionKey::new(dim_id, block_x >> 4, block_y >> 4, block_z >> 4);
        let Some(&slot) = self.active.get(&key) else {
            return false;
        };
        let s = slot as usize;
        let idx = local_index(
            (block_x & 15) as usize,
            (block_y & 15) as usize,
            (block_z & 15) as usize,
        );
        let state_off = self.state_ids_offset + s * STATE_ID_PLANE_BYTES + idx * 2;
        let mask_off = self.masks_offset + s * MASK_PLANE_BYTES + idx;
        let meta_off = self.meta_offset + s * META_STRIDE;

        let prev_id = self.load_u16_relaxed(state_off);
        self.store_u16_release(state_off, state_id);
        self.store_u8_release(mask_off, semantic_mask);

        let mut non_empty = self.load_u16_relaxed(meta_off + 28);
        if prev_id == 0 && state_id != 0 {
            non_empty = non_empty.saturating_add(1).min(MASK_PLANE_BYTES as u16);
            self.store_u16_release(meta_off + 28, non_empty);
        } else if prev_id != 0 && state_id == 0 {
            non_empty = non_empty.saturating_sub(1);
            self.store_u16_release(meta_off + 28, non_empty);
        }
        true
    }

    fn unmap_section(&mut self, key: SectionKey) -> ShmSectionRef {
        let slot = self.active.remove(&key).expect("active section");
        let meta_off = self.meta_offset + (slot as usize) * META_STRIDE;
        let prev_flags = self.load_u32_relaxed(meta_off + 24);
        self.store_u32_release(meta_off + 24, prev_flags | FLAG_UNMAPPED);
        let prev_gen = self.load_u64_relaxed(meta_off);
        let retired_gen = if (prev_gen & 1) == 0 {
            prev_gen + 1
        } else {
            prev_gen
        };
        self.store_u64_release(meta_off, retired_gen);

        ShmSectionRef {
            dim_id: key.dim_id,
            chunk_x: key.chunk_x,
            section_y: key.section_y,
            chunk_z: key.chunk_z,
            slot_index: slot as i32,
            data_offset: 0,
            data_size: 0,
            generation: retired_gen,
            flags: FLAG_UNMAPPED,
        }
    }

    fn force_slot_gen(&self, slot: u32, generation: u64) {
        let meta_off = self.meta_offset + (slot as usize) * META_STRIDE;
        self.store_u64_release(meta_off, generation);
    }

    fn load_u16_relaxed(&self, offset: usize) -> u16 {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU16 };
        u16::from_le(unsafe { (*ptr).load(Ordering::Relaxed) })
    }

    fn load_u32_relaxed(&self, offset: usize) -> u32 {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU32 };
        u32::from_le(unsafe { (*ptr).load(Ordering::Relaxed) })
    }

    fn load_u64_relaxed(&self, offset: usize) -> u64 {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU64 };
        u64::from_le(unsafe { (*ptr).load(Ordering::Relaxed) })
    }

    fn store_u8_release(&self, offset: usize, value: u8) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU8 };
        unsafe { (*ptr).store(value, Ordering::Release) };
    }

    fn store_u16_release(&self, offset: usize, value: u16) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU16 };
        unsafe { (*ptr).store(value.to_le(), Ordering::Release) };
    }

    fn store_u32_release(&self, offset: usize, value: u32) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU32 };
        unsafe { (*ptr).store(value.to_le(), Ordering::Release) };
    }

    fn store_u64_release(&self, offset: usize, value: u64) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU64 };
        unsafe { (*ptr).store(value.to_le(), Ordering::Release) };
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

#[test]
fn opens_and_validates_soa_header_and_descriptor() {
    let slab = TestSoaSlab::create("header", 8);
    slab.set_palette_hash(0x1234_5678_9ABC_DEF0);

    let arena = ShmArena::open(slab.path()).expect("open valid arena");
    assert_eq!(arena.slot_count(), 8);
    assert_eq!(arena.meta_offset(), HEADER_SIZE);
    assert_eq!(arena.masks_offset(), 8192);
    assert_eq!(arena.state_ids_offset(), 8192 + 8 * MASK_PLANE_BYTES);
    assert_eq!(
        arena.sky_light_offset(),
        arena.state_ids_offset() + 8 * STATE_ID_PLANE_BYTES
    );
    assert_eq!(
        arena.block_light_offset(),
        arena.sky_light_offset() + 8 * LIGHT_PLANE_BYTES
    );
    assert_eq!(arena.total_bytes(), 8192 + 8 * SLOT_STRIDE);
    assert_eq!(arena.write_seq(), 0);
    assert_eq!(arena.palette_hash(), 0x1234_5678_9ABC_DEF0);

    let desc = slab.descriptor();
    let verified = ShmArena::open_verified(&desc).expect("verified open");
    assert_eq!(verified.slot_count(), 8);

    let mut bad_desc = desc.clone();
    bad_desc.slot_count = 16;
    assert!(matches!(
        ShmArena::open_verified(&bad_desc),
        Err(ShmError::DescriptorMismatch(_))
    ));
}

#[test]
fn rejects_malformed_headers_and_truncated_files() {
    let small = TempFile::new("small");
    File::create(small.path())
        .unwrap()
        .write_all(&[0u8; 64])
        .unwrap();
    assert!(matches!(
        ShmArena::open(small.path()),
        Err(ShmError::FileTooSmall {
            actual: 64,
            required: HEADER_SIZE
        })
    ));

    let bad_magic = TempFile::new("bad_magic");
    let mut header = vec![0u8; HEADER_SIZE];
    header[0..8].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
    File::create(bad_magic.path())
        .unwrap()
        .write_all(&header)
        .unwrap();
    assert!(matches!(
        ShmArena::open(bad_magic.path()),
        Err(ShmError::InvalidMagic {
            actual: 0xDEAD_BEEF
        })
    ));

    let bad_ver = TempFile::new("bad_ver");
    header[0..8].copy_from_slice(&SHM_MAGIC.to_le_bytes());
    header[8..12].copy_from_slice(&1u32.to_le_bytes());
    File::create(bad_ver.path())
        .unwrap()
        .write_all(&header)
        .unwrap();
    assert!(matches!(
        ShmArena::open(bad_ver.path()),
        Err(ShmError::UnsupportedVersion { actual: 1 })
    ));

    let bad_slots = TempFile::new("bad_slots");
    header[8..12].copy_from_slice(&SHM_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&6u32.to_le_bytes());
    File::create(bad_slots.path())
        .unwrap()
        .write_all(&header)
        .unwrap();
    assert!(matches!(
        ShmArena::open(bad_slots.path()),
        Err(ShmError::InvalidGeometry(_))
    ));
}

#[test]
fn zero_copy_reads_yzx_voxels_light_nibbles_and_live_in_place_patches() {
    let mut slab = TestSoaSlab::create("zerocopy", 4);
    let arena = ShmArena::open(slab.path()).expect("open arena");

    let mut masks = [0u8; MASK_PLANE_BYTES];
    let mut state_ids = [0u8; STATE_ID_PLANE_BYTES];
    let mut sky = [0u8; LIGHT_PLANE_BYTES];
    let mut block = [0u8; LIGHT_PLANE_BYTES];

    // Even voxel index: (x=2, y=3, z=5) -> idx = 850
    let idx_even = local_index(2, 3, 5);
    masks[idx_even] = SemanticFlags::SOLID.bits() | SemanticFlags::INTERACTABLE.bits();
    state_ids[idx_even * 2..idx_even * 2 + 2].copy_from_slice(&0x012Bu16.to_le_bytes());

    // Odd voxel index: (x=3, y=3, z=5) -> idx = 851
    let idx_odd = local_index(3, 3, 5);
    masks[idx_odd] = SemanticFlags::LIQUID.bits() | SemanticFlags::HAZARDOUS.bits();
    state_ids[idx_odd * 2..idx_odd * 2 + 2].copy_from_slice(&0xABCDu16.to_le_bytes());

    sky[idx_even >> 1] = 0x9E;
    block[idx_even >> 1] = 0xF5;

    let entry = slab.publish_section(
        1,
        -5,
        -4,
        12,
        FLAG_HAS_LIGHT,
        42,
        &masks,
        &state_ids,
        Some(&sky),
        Some(&block),
    );
    assert_eq!(arena.write_seq(), 1);

    let mut mirror = WorldMirror::new();
    mirror
        .ingest_shm_entry(&arena, &entry)
        .expect("ingest entry");

    let key = SectionKey::new(1, -5, -4, 12);
    let view = mirror.section_view(&arena, key).expect("live view");
    assert_eq!(view.slot_index(), 0);
    assert!(view.is_live(2));
    assert!(view.has_light());
    assert_eq!(view.non_empty_count(), 42);

    assert!(view.semantic_mask(2, 3, 5).is_solid());
    assert!(view.semantic_mask(2, 3, 5).is_interactable());
    assert_eq!(view.state_id(2, 3, 5), 0x012B);
    assert_eq!(view.sky_light(2, 3, 5), 0x0E);
    assert_eq!(view.block_light(2, 3, 5), 0x05);

    assert!(view.semantic_mask(3, 3, 5).is_liquid());
    assert!(view.semantic_mask(3, 3, 5).is_hazardous());
    assert_eq!(view.state_id(3, 3, 5), 0xABCD);
    assert_eq!(view.sky_light(3, 3, 5), 0x09);
    assert_eq!(view.block_light(3, 3, 5), 0x0F);

    // Server patches block in-place: world (-5*16 + 2, -4*16 + 3, 12*16 + 5) = (-78, -61, 197)
    // Rust sees the update immediately via zero-copy with NO re-ingestion!
    assert!(slab.patch_block(1, -78, -61, 197, 0, 0));
    assert_eq!(
        mirror.block_mask(&arena, 1, -78, -61, 197),
        Some(SemanticFlags::NONE)
    );
    assert_eq!(mirror.block_state_id(&arena, 1, -78, -61, 197), Some(0));
    assert_eq!(view.non_empty_count(), 41);

    // Place a new solid block at local (0, 0, 0) -> world (-80, -64, 192)
    assert!(slab.patch_block(1, -80, -64, 192, 777, SemanticFlags::SOLID.bits()));
    assert_eq!(
        mirror.block_mask(&arena, 1, -80, -64, 192),
        Some(SemanticFlags::SOLID)
    );
    assert_eq!(mirror.block_state_id(&arena, 1, -80, -64, 192), Some(777));
    assert_eq!(view.non_empty_count(), 42);
}

#[test]
fn handles_unmap_empty_dynamic_y_bounds_and_validation_errors() {
    let mut slab = TestSoaSlab::create("lifecycle", 4);
    let arena = ShmArena::open(slab.path()).expect("open arena");

    let masks = [SemanticFlags::SOLID.bits(); MASK_PLANE_BYTES];
    let ids = [1u8; STATE_ID_PLANE_BYTES];

    let e_overworld = slab.publish_section(0, -1, -4, -1, 0, 10, &masks, &ids, None, None);
    let e_low = slab.publish_section(0, -1, -6, -1, 0, 10, &masks, &ids, None, None);
    let e_high = slab.publish_section(0, -1, 25, -1, 0, 10, &masks, &ids, None, None);
    let e_empty = ShmSectionRef {
        dim_id: 0,
        chunk_x: -1,
        section_y: 5,
        chunk_z: -1,
        slot_index: -1,
        data_offset: 0,
        data_size: 0,
        generation: 0,
        flags: FLAG_EMPTY,
    };

    // Validation errors
    let mut bad_geom = e_overworld;
    bad_geom.data_size = 999;
    assert!(matches!(
        arena.verify_entry(&bad_geom),
        Err(ShmError::InvalidEntryGeometry { .. })
    ));

    let mut bad_coords = e_overworld;
    bad_coords.chunk_x = 123;
    assert!(matches!(
        arena.verify_entry(&bad_coords),
        Err(ShmError::MetadataMismatch { .. })
    ));

    let mut stale = e_overworld;
    stale.generation = 998;
    assert!(matches!(
        arena.verify_entry(&stale),
        Err(ShmError::StaleSlot {
            expected: 998,
            actual: 2,
            ..
        })
    ));

    let mut mirror = WorldMirror::new();
    let report = mirror.ingest_shm_batch(&arena, &[e_overworld, e_low, e_high, e_empty, stale]);
    assert_eq!(report.mapped, 3);
    assert_eq!(report.empty, 1);
    assert_eq!(report.unmapped, 0);
    assert_eq!(report.failures.len(), 1);

    let col = mirror.get_chunk(0, -1, -1).expect("chunk exists");
    assert_eq!(col.min_section_y(), -6);
    assert_eq!(col.section(5), SectionSlot::Empty);
    assert_eq!(col.section(0), SectionSlot::Unloaded);

    // Empty section reads as NONE / state_id 0 without touching SHM
    assert_eq!(
        mirror.block_mask(&arena, 0, -1, 5 * 16, -1),
        Some(SemanticFlags::NONE)
    );
    assert_eq!(mirror.block_state_id(&arena, 0, -1, 5 * 16, -1), Some(0));

    // Unmap section (-1, -4, -1) on server -> live view immediately invalidated
    let key = SectionKey::new(0, -1, -4, -1);
    let unmap_entry = slab.unmap_section(key);
    assert!(mirror.section_view(&arena, key).is_none());
    assert_eq!(
        arena.verify_entry(&unmap_entry).expect("unmap entry"),
        SectionMapping::Unmapped
    );

    // Ingesting unmap entry clears SectionSlot back to Unloaded
    let unmap_report = mirror.ingest_shm_batch(&arena, &[unmap_entry]);
    assert_eq!(unmap_report.unmapped, 1);
    assert_eq!(mirror.get_section(key), SectionSlot::Unloaded);

    // Odd generation on slot 1 -> SlotWriting
    slab.force_slot_gen(1, 3);
    assert!(matches!(
        arena.verify_entry(&e_low),
        Err(ShmError::SlotWriting {
            slot_index: 1,
            generation: 3
        })
    ));
}
