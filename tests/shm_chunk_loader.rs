use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use memmap2::MmapMut;

use litmus_engine::vision::{
    ChunkSection, FLAG_EMPTY, FLAG_HAS_LIGHT, HEADER_SIZE, LIGHT_PLANE_BYTES, MASK_PLANE_BYTES,
    META_STRIDE, SECTION_VOLUME, SHM_MAGIC, SHM_VERSION, SLOT_STRIDE, STATE_ID_PLANE_BYTES,
    SectionKey, SectionSnapshot, SectionState, SemanticFlags, ShmArena, ShmArenaDescriptor,
    ShmError, ShmSectionRef, WorldMirror, local_index,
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
            "litmus_shm_test_{label}_{}_{}_{}.shm",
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

/// Synthetic SHM ring writer mirroring `ShmSectionRing.java` byte-for-byte.
struct TestShmRing {
    _file: TempFile,
    mmap: MmapMut,
    slot_count: u32,
    meta_offset: usize,
    data_offset: usize,
    total_bytes: usize,
    write_seq: u64,
}

impl TestShmRing {
    fn create(label: &str, slot_count: u32) -> Self {
        assert!(slot_count > 0 && slot_count.is_power_of_two());
        let temp = TempFile::new(label);
        let meta_offset = HEADER_SIZE;
        let data_offset = align_up(HEADER_SIZE + (slot_count as usize) * META_STRIDE, HEADER_SIZE);
        let total_bytes = data_offset + (slot_count as usize) * SLOT_STRIDE;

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
        mmap[32..40].copy_from_slice(&(data_offset as u64).to_le_bytes());

        let ring = Self {
            _file: temp,
            mmap,
            slot_count,
            meta_offset,
            data_offset,
            total_bytes,
            write_seq: 0,
        };
        ring.store_u64_release(40, 0);
        ring.store_u64_release(48, 0);
        ring
    }

    fn path(&self) -> &Path {
        self._file.path()
    }

    fn descriptor(&self) -> ShmArenaDescriptor {
        ShmArenaDescriptor {
            path: self.path().to_path_buf(),
            size_bytes: self.total_bytes as u64,
            meta_offset: self.meta_offset as u64,
            data_offset: self.data_offset as u64,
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
        let slot = (self.write_seq as u32) & (self.slot_count - 1);
        let meta_off = self.meta_offset + (slot as usize) * META_STRIDE;
        let data_off = self.data_offset + (slot as usize) * SLOT_STRIDE;

        let prev_gen = self.load_u64_relaxed(meta_off);
        let writing_gen = prev_gen + 1;
        let published_gen = writing_gen + 1;

        self.store_u64_release(meta_off, writing_gen);

        self.mmap[meta_off + 8..meta_off + 12].copy_from_slice(&dim_id.to_le_bytes());
        self.mmap[meta_off + 12..meta_off + 16].copy_from_slice(&chunk_x.to_le_bytes());
        self.mmap[meta_off + 16..meta_off + 20].copy_from_slice(&section_y.to_le_bytes());
        self.mmap[meta_off + 20..meta_off + 24].copy_from_slice(&chunk_z.to_le_bytes());
        self.mmap[meta_off + 24..meta_off + 28].copy_from_slice(&flags.to_le_bytes());
        self.mmap[meta_off + 28..meta_off + 30].copy_from_slice(&non_empty_count.to_le_bytes());

        self.mmap[data_off..data_off + MASK_PLANE_BYTES].copy_from_slice(masks);
        self.mmap[data_off + MASK_PLANE_BYTES..data_off + MASK_PLANE_BYTES + STATE_ID_PLANE_BYTES]
            .copy_from_slice(state_ids_le);

        let sky_off = data_off + MASK_PLANE_BYTES + STATE_ID_PLANE_BYTES;
        if let Some(sky) = sky_light {
            self.mmap[sky_off..sky_off + LIGHT_PLANE_BYTES].copy_from_slice(sky);
        } else {
            self.mmap[sky_off..sky_off + LIGHT_PLANE_BYTES].fill(0);
        }

        let block_off = sky_off + LIGHT_PLANE_BYTES;
        if let Some(block) = block_light {
            self.mmap[block_off..block_off + LIGHT_PLANE_BYTES].copy_from_slice(block);
        } else {
            self.mmap[block_off..block_off + LIGHT_PLANE_BYTES].fill(0);
        }

        self.store_u64_release(meta_off, published_gen);
        self.write_seq += 1;
        self.store_u64_release(40, self.write_seq);

        ShmSectionRef {
            dim_id,
            chunk_x,
            section_y,
            chunk_z,
            slot_index: slot as i32,
            data_offset: data_off as u64,
            data_size: SLOT_STRIDE as u32,
            generation: published_gen,
            flags,
        }
    }

    fn force_slot_gen(&self, slot: u32, generation: u64) {
        let meta_off = self.meta_offset + (slot as usize) * META_STRIDE;
        self.store_u64_release(meta_off, generation);
    }

    fn load_u64_relaxed(&self, offset: usize) -> u64 {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU64 };
        u64::from_le(unsafe { (*ptr).load(Ordering::Relaxed) })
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
fn opens_and_validates_header_and_descriptor() {
    let ring = TestShmRing::create("header", 8);
    ring.set_palette_hash(0x1234_5678_9ABC_DEF0);

    let arena = ShmArena::open(ring.path()).expect("open valid arena");
    assert_eq!(arena.slot_count(), 8);
    assert_eq!(arena.meta_offset(), HEADER_SIZE);
    assert_eq!(arena.data_offset(), 8192);
    assert_eq!(arena.total_bytes(), 8192 + 8 * SLOT_STRIDE);
    assert_eq!(arena.write_seq(), 0);
    assert_eq!(arena.palette_hash(), 0x1234_5678_9ABC_DEF0);

    let desc = ring.descriptor();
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
    // 1. File smaller than HEADER_SIZE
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

    // 2. Bad magic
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

    // 3. Unsupported version
    let bad_ver = TempFile::new("bad_ver");
    header[0..8].copy_from_slice(&SHM_MAGIC.to_le_bytes());
    header[8..12].copy_from_slice(&99u32.to_le_bytes());
    File::create(bad_ver.path())
        .unwrap()
        .write_all(&header)
        .unwrap();
    assert!(matches!(
        ShmArena::open(bad_ver.path()),
        Err(ShmError::UnsupportedVersion { actual: 99 })
    ));

    // 4. Non-power-of-two slot count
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

    // 5. Valid header but truncated data section
    let trunc = TempFile::new("trunc");
    header[12..16].copy_from_slice(&4u32.to_le_bytes());
    header[16..20].copy_from_slice(&(SLOT_STRIDE as u32).to_le_bytes());
    header[20..24].copy_from_slice(&(META_STRIDE as u32).to_le_bytes());
    header[24..32].copy_from_slice(&(HEADER_SIZE as u64).to_le_bytes());
    header[32..40].copy_from_slice(&8192u64.to_le_bytes());
    File::create(trunc.path())
        .unwrap()
        .write_all(&header)
        .unwrap();
    assert!(matches!(
        ShmArena::open(trunc.path()),
        Err(ShmError::FileTooSmall { .. })
    ));
}

#[test]
fn loads_populated_section_with_yzx_indexing_and_light_nibbles() {
    let mut ring = TestShmRing::create("populated", 4);
    let arena = ShmArena::open(ring.path()).expect("open arena");

    let mut masks = [0u8; MASK_PLANE_BYTES];
    let mut state_ids = [0u8; STATE_ID_PLANE_BYTES];
    let mut sky = [0u8; LIGHT_PLANE_BYTES];
    let mut block = [0u8; LIGHT_PLANE_BYTES];

    // Even voxel index: (x=2, y=3, z=5) -> idx = (3<<8) | (5<<4) | 2 = 850 (even)
    let idx_even = local_index(2, 3, 5);
    assert_eq!(idx_even, 850);
    masks[idx_even] = SemanticFlags::SOLID.bits() | SemanticFlags::INTERACTABLE.bits();
    state_ids[idx_even * 2..idx_even * 2 + 2].copy_from_slice(&0x012Bu16.to_le_bytes());

    // Odd voxel index: (x=3, y=3, z=5) -> idx = 851 (odd, shares light byte with 850)
    let idx_odd = local_index(3, 3, 5);
    assert_eq!(idx_odd, 851);
    masks[idx_odd] = SemanticFlags::LIQUID.bits() | SemanticFlags::HAZARDOUS.bits();
    state_ids[idx_odd * 2..idx_odd * 2 + 2].copy_from_slice(&0xABCDu16.to_le_bytes());

    // Pack sky light: even=0x0E (low nibble), odd=0x09 (high nibble) -> 0x9E
    sky[idx_even >> 1] = 0x9E;
    // Pack block light: even=0x05 (low nibble), odd=0x0F (high nibble) -> 0xF5
    block[idx_even >> 1] = 0xF5;

    let entry = ring.publish_section(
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

    let snapshot = arena.load_section(&entry).expect("load section");
    let SectionSnapshot::Populated { meta, section } = snapshot else {
        panic!("expected populated snapshot");
    };

    assert_eq!(meta.generation, 2);
    assert_eq!(meta.key(), SectionKey::new(1, -5, -4, 12));
    assert_eq!(meta.non_empty_count, 42);
    assert!(meta.has_light());
    assert!(section.has_light());
    assert_eq!(section.non_empty_count(), 42);
    assert!(!section.is_empty());

    let m_even = section.semantic_mask(2, 3, 5);
    assert!(m_even.is_solid());
    assert!(m_even.is_interactable());
    assert!(!m_even.is_liquid());
    assert_eq!(section.state_id(2, 3, 5), 0x012B);
    assert_eq!(section.sky_light(2, 3, 5), 0x0E);
    assert_eq!(section.block_light(2, 3, 5), 0x05);

    let m_odd = section.semantic_mask(3, 3, 5);
    assert!(m_odd.is_liquid());
    assert!(m_odd.is_hazardous());
    assert!(!m_odd.is_solid());
    assert_eq!(section.state_id(3, 3, 5), 0xABCD);
    assert_eq!(section.sky_light(3, 3, 5), 0x09);
    assert_eq!(section.block_light(3, 3, 5), 0x0F);

    // Publish without light and verify has_light is false and nibbles are zero.
    let no_light_entry = ring.publish_section(0, 0, 0, 0, 0, 1, &masks, &state_ids, None, None);
    let SectionSnapshot::Populated { section: nl, .. } =
        arena.load_section(&no_light_entry).expect("load no-light")
    else {
        panic!("expected populated");
    };
    assert!(!nl.has_light());
    assert_eq!(nl.sky_light(2, 3, 5), 0);
    assert_eq!(nl.block_light(3, 3, 5), 0);
}

#[test]
fn handles_empty_section_and_error_paths() {
    let mut ring = TestShmRing::create("errors", 4);
    let arena = ShmArena::open(ring.path()).expect("open arena");

    let empty_entry = ShmSectionRef {
        dim_id: 0,
        chunk_x: 3,
        section_y: 10,
        chunk_z: -7,
        slot_index: -1,
        data_offset: 0,
        data_size: 0,
        generation: 0,
        flags: FLAG_EMPTY,
    };
    assert_eq!(
        arena.load_section(&empty_entry).expect("empty section"),
        SectionSnapshot::Empty
    );

    let masks = [1u8; MASK_PLANE_BYTES];
    let state_ids = [0u8; STATE_ID_PLANE_BYTES];
    let first = ring.publish_section(0, 1, 2, 3, 0, 5, &masks, &state_ids, None, None);

    // Wrong data_offset -> InvalidEntryGeometry
    let mut bad_geom = first;
    bad_geom.data_offset += 64;
    assert!(matches!(
        arena.load_section(&bad_geom),
        Err(ShmError::InvalidEntryGeometry { .. })
    ));

    // Metadata coordinate mismatch
    let mut bad_coords = first;
    bad_coords.chunk_x = 999;
    assert!(matches!(
        arena.load_section(&bad_coords),
        Err(ShmError::MetadataMismatch { .. })
    ));

    // Wrap around 4-slot ring so slot 0 moves from gen 2 -> gen 4
    for i in 1..=4 {
        ring.publish_section(0, i, 0, 0, 0, 1, &masks, &state_ids, None, None);
    }
    assert!(matches!(
        arena.load_section(&first),
        Err(ShmError::StaleSlot {
            slot_index: 0,
            expected: 2,
            actual: 4
        })
    ));

    // Force odd generation -> SlotWriting
    ring.force_slot_gen(0, 5);
    let mut section = ChunkSection::new_zeroed();
    assert!(matches!(
        arena.read_slot_into(0, 4, &mut section),
        Err(ShmError::SlotWriting {
            slot_index: 0,
            generation: 5
        })
    ));
}

#[test]
fn concurrent_writer_never_yields_corrupted_section() {
    let mut ring = TestShmRing::create("concurrent", 1);
    let arena = ShmArena::open(ring.path()).expect("open arena");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_writer = Arc::clone(&stop);

    // Publish an initial consistent snapshot before spawning threads.
    let init_masks = [1u8; MASK_PLANE_BYTES];
    let mut init_ids = [0u8; STATE_ID_PLANE_BYTES];
    for chunk in init_ids.as_chunks_mut::<2>().0 {
        *chunk = 1u16.to_le_bytes();
    }
    ring.publish_section(0, 0, 0, 0, 0, 1, &init_masks, &init_ids, None, None);

    let writer = thread::spawn(move || {
        let mut iter = 2u16;
        let mut masks = [0u8; MASK_PLANE_BYTES];
        let mut ids = [0u8; STATE_ID_PLANE_BYTES];
        while !stop_writer.load(Ordering::Relaxed) {
            let val = (iter % 250) + 1;
            masks.fill(val as u8);
            for chunk in ids.as_chunks_mut::<2>().0 {
                *chunk = val.to_le_bytes();
            }
            ring.publish_section(0, 0, 0, 0, 0, val, &masks, &ids, None, None);
            iter = iter.wrapping_add(1);
        }
    });

    let mut out = ChunkSection::new_zeroed();
    let mut consistent_reads = 0usize;
    for _ in 0..250 {
        if let Ok(meta) = arena.read_slot_latest_into(0, 64, &mut out) {
            let expected = meta.non_empty_count;
            let expected_mask = expected as u8;
            assert!(
                out.masks().iter().all(|&m| m == expected_mask),
                "torn mask plane detected"
            );
            assert!(
                out.details().state_ids.iter().all(|&id| id == expected),
                "torn state_ids plane detected"
            );
            consistent_reads += 1;
        }
    }

    stop.store(true, Ordering::Relaxed);
    writer.join().expect("writer thread joined");
    assert!(
        consistent_reads > 0,
        "expected at least one consistent concurrent read"
    );
}

#[test]
fn world_mirror_batch_ingestion_dynamic_y_bounds_and_block_deltas() {
    let mut ring = TestShmRing::create("world", 4);
    let arena = ShmArena::open(ring.path()).expect("open arena");

    let mut masks = [0u8; MASK_PLANE_BYTES];
    let mut ids = [0u8; STATE_ID_PLANE_BYTES];
    let idx = local_index(15, 0, 15);
    masks[idx] = SemanticFlags::SOLID.bits();
    ids[idx * 2..idx * 2 + 2].copy_from_slice(&7u16.to_le_bytes());

    let e_overworld = ring.publish_section(0, -1, -4, -1, 0, 1, &masks, &ids, None, None);
    let e_low_modded = ring.publish_section(0, -1, -6, -1, 0, 1, &masks, &ids, None, None);
    let e_high_modded = ring.publish_section(0, -1, 25, -1, 0, 1, &masks, &ids, None, None);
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
    let mut e_stale = e_overworld;
    e_stale.generation = 999;

    let mut mirror = WorldMirror::new();
    let report = mirror.ingest_shm_batch(
        &arena,
        &[e_overworld, e_low_modded, e_high_modded, e_empty, e_stale],
    );

    assert_eq!(report.loaded_populated, 3);
    assert_eq!(report.loaded_empty, 1);
    assert_eq!(report.total_loaded(), 4);
    assert_eq!(report.failures.len(), 1);
    assert!(matches!(
        report.failures[0].error,
        ShmError::StaleSlot { .. }
    ));

    let col = mirror.get_chunk(0, -1, -1).expect("chunk present");
    assert_eq!(col.min_section_y(), -6);
    assert!(col.section(-6).as_populated().is_some());
    assert!(col.section(-4).as_populated().is_some());
    assert!(col.section(25).as_populated().is_some());
    assert_eq!(col.section(5), &SectionState::Empty);
    assert_eq!(col.section(0), &SectionState::Unloaded);

    // Block delta at negative world coord (-1, -64, -1) -> chunk (-1, -4, -1), local (15, 0, 15)
    assert!(mirror.apply_block_delta(0, -1, -64, -1, 0, 0));
    let sec = mirror
        .get_section(SectionKey::new(0, -1, -4, -1))
        .as_populated()
        .expect("section populated");
    assert_eq!(sec.state_id(15, 0, 15), 0);
    assert!(sec.semantic_mask(15, 0, 15).is_empty());
    assert_eq!(sec.non_empty_count(), 0);
    assert!(sec.is_empty());

    // Block delta into an Empty section upgrades it to Populated.
    assert!(mirror.apply_block_delta(
        0,
        -16,
        5 * 16 + 3,
        -16,
        42,
        SemanticFlags::SOLID.bits()
    ));
    let upgraded = mirror
        .get_section(SectionKey::new(0, -1, 5, -1))
        .as_populated()
        .expect("empty section upgraded");
    assert_eq!(upgraded.state_id(0, 3, 0), 42);
    assert!(upgraded.semantic_mask(0, 3, 0).is_solid());
    assert_eq!(upgraded.non_empty_count(), 1);
    assert!(upgraded.non_empty_count() as usize <= SECTION_VOLUME);

    // Block delta into an Unloaded section returns false.
    assert!(!mirror.apply_block_delta(0, -1, 0, -1, 1, SemanticFlags::SOLID.bits()));
}
