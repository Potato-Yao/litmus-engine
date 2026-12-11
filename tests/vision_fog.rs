use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use memmap2::MmapMut;

use litmus_engine::ipc::proto::v1;
use litmus_engine::vision::{
    FogOfWar, FogRayVisitor, HEADER_SIZE, HitGrid, LIGHT_PLANE_BYTES, LocalChunkGrid,
    MASK_PLANE_BYTES, META_STRIDE, NavCell, NavPalette, RetinaTable, SHM_MAGIC, SHM_VERSION,
    SLOT_STRIDE, STATE_ID_PLANE_BYTES, SectionKey, SemanticFlags, ShmArena, ShmSectionRef,
    WorldMirror, WorldRayBuffer, classify_block, local_index, scan_retina_with_visitor,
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
            "litmus_fog_test_{label}_{}_{}_{}.shm",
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

struct TestWorldSlab {
    _file: TempFile,
    mmap: MmapMut,
    meta_offset: usize,
    masks_offset: usize,
    state_ids_offset: usize,
    active: HashMap<SectionKey, u32>,
    free: VecDeque<u32>,
    entries: Vec<ShmSectionRef>,
}

impl TestWorldSlab {
    fn create(label: &str, slot_count: u32) -> Self {
        let temp = TempFile::new(label);
        let slots = slot_count as usize;
        let meta_offset = HEADER_SIZE;
        let masks_offset = (meta_offset + slots * META_STRIDE).div_ceil(HEADER_SIZE) * HEADER_SIZE;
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
        file.set_len(total_bytes as u64).expect("set len");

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

        Self {
            _file: temp,
            mmap,
            meta_offset,
            masks_offset,
            state_ids_offset,
            active: HashMap::new(),
            free: (0..slot_count).collect(),
            entries: Vec::new(),
        }
    }

    fn set_block(&mut self, dim_id: u32, x: i32, y: i32, z: i32, state_id: u16, mask: u8) {
        let key = SectionKey::new(dim_id, x >> 4, y >> 4, z >> 4);
        let slot = if let Some(&existing) = self.active.get(&key) {
            existing
        } else {
            let slot = self.free.pop_front().expect("free slot");
            let meta_off = self.meta_offset + (slot as usize) * META_STRIDE;
            self.mmap[meta_off..meta_off + 8].copy_from_slice(&2u64.to_le_bytes());
            self.mmap[meta_off + 8..meta_off + 12].copy_from_slice(&dim_id.to_le_bytes());
            self.mmap[meta_off + 12..meta_off + 16].copy_from_slice(&key.chunk_x.to_le_bytes());
            self.mmap[meta_off + 16..meta_off + 20].copy_from_slice(&key.section_y.to_le_bytes());
            self.mmap[meta_off + 20..meta_off + 24].copy_from_slice(&key.chunk_z.to_le_bytes());
            self.mmap[meta_off + 28..meta_off + 30].copy_from_slice(&1u16.to_le_bytes());
            self.active.insert(key, slot);
            self.entries.push(ShmSectionRef {
                dim_id,
                chunk_x: key.chunk_x,
                section_y: key.section_y,
                chunk_z: key.chunk_z,
                slot_index: slot as i32,
                data_offset: (self.masks_offset + (slot as usize) * MASK_PLANE_BYTES) as u64,
                data_size: MASK_PLANE_BYTES as u32,
                generation: 2,
                flags: 0,
            });
            slot
        };

        let idx = local_index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        let mask_off = self.masks_offset + (slot as usize) * MASK_PLANE_BYTES + idx;
        self.mmap[mask_off] = mask;
        let id_off = self.state_ids_offset + (slot as usize) * STATE_ID_PLANE_BYTES + idx * 2;
        self.mmap[id_off..id_off + 2].copy_from_slice(&state_id.to_le_bytes());
    }

    fn mount(&self) -> (ShmArena, WorldMirror) {
        let arena = ShmArena::open(self._file.path()).expect("open shm");
        let mut mirror = WorldMirror::new();
        let report = mirror.ingest_shm_batch(&arena, &self.entries);
        assert!(!report.has_failures());
        (arena, mirror)
    }
}

#[test]
fn palette_classifies_blocks_and_falls_back_to_semantic_flags() {
    assert_eq!(
        classify_block("minecraft:air", SemanticFlags::NONE),
        NavCell::Passable
    );
    assert_eq!(
        classify_block("minecraft:stone", SemanticFlags::SOLID),
        NavCell::Solid
    );
    assert_eq!(
        classify_block("minecraft:bedrock", SemanticFlags::SOLID),
        NavCell::Unbreakable
    );
    assert_eq!(
        classify_block("minecraft:oak_fence", SemanticFlags::SOLID),
        NavCell::Fence
    );
    assert_eq!(
        classify_block("minecraft:cobblestone_wall", SemanticFlags::SOLID),
        NavCell::Fence
    );
    assert_eq!(
        classify_block("minecraft:wall_torch", SemanticFlags::NONE),
        NavCell::Passable
    );
    assert_eq!(
        classify_block(
            "minecraft:oak_door",
            SemanticFlags::from_bits(SemanticFlags::SOLID.bits() | SemanticFlags::INTERACTABLE.bits())
        ),
        NavCell::Door
    );
    assert_eq!(
        classify_block(
            "minecraft:iron_door",
            SemanticFlags::from_bits(SemanticFlags::SOLID.bits() | SemanticFlags::INTERACTABLE.bits())
        ),
        NavCell::Solid
    );
    assert_eq!(
        classify_block("minecraft:water", SemanticFlags::LIQUID),
        NavCell::Water
    );
    assert_eq!(
        classify_block("minecraft:campfire", SemanticFlags::SOLID),
        NavCell::Hazard
    );
    assert_eq!(
        classify_block("minecraft:ladder", SemanticFlags::CLIMBABLE),
        NavCell::Climbable
    );

    let sync = v1::PaletteSync {
        palette_hash: 42,
        entries: vec![
            v1::PaletteEntry {
                state_id: 1,
                block_name: "minecraft:stone".to_string(),
                semantic_mask: SemanticFlags::SOLID.bits() as u32,
            },
            v1::PaletteEntry {
                state_id: 5,
                block_name: "minecraft:oak_fence".to_string(),
                semantic_mask: SemanticFlags::SOLID.bits() as u32,
            },
            v1::PaletteEntry {
                state_id: 9,
                block_name: "minecraft:lava".to_string(),
                semantic_mask: (SemanticFlags::LIQUID.bits() | SemanticFlags::HAZARDOUS.bits())
                    as u32,
            },
        ],
    };
    let palette = NavPalette::from_proto(&sync);
    assert_eq!(palette.palette_hash(), 42);
    assert_eq!(palette.classify(1, SemanticFlags::SOLID), NavCell::Solid);
    assert_eq!(palette.classify(5, SemanticFlags::SOLID), NavCell::Fence);
    assert_eq!(palette.classify(9, SemanticFlags::LIQUID), NavCell::Hazard);
    // Unmapped state ID falls back to semantic flags
    assert_eq!(
        palette.classify(999, SemanticFlags::CLIMBABLE),
        NavCell::Climbable
    );
}

#[test]
fn fog_of_war_handles_packing_boundaries_standability_and_ring_eviction() {
    let mut fog = FogOfWar::new();
    assert_eq!(fog.get(0, 64, 0), NavCell::Unknown);
    assert!(!fog.is_standable(0, 65, 0));

    // Interior section standability (ly = 1..=14)
    fog.set(-3, 64, -5, NavCell::Solid);
    fog.set(-3, 65, -5, NavCell::Passable);
    fog.set(-3, 66, -5, NavCell::Passable);
    assert!(fog.is_standable(-3, 65, -5));

    // Section-boundary standability (y = 16 -> ly = 0, floor at y = 15 in previous section)
    fog.set(2, 15, 2, NavCell::Unbreakable);
    fog.set(2, 16, 2, NavCell::Passable);
    fog.set(2, 17, 2, NavCell::Passable);
    assert!(fog.is_standable(2, 16, 2));

    // Fence is NOT standable
    fog.set(4, 64, 4, NavCell::Fence);
    fog.set(4, 65, 4, NavCell::Passable);
    fog.set(4, 66, 4, NavCell::Passable);
    assert!(!fog.is_standable(4, 65, 4));

    // Empty section marks all 4096 voxels Passable
    fog.mark_empty_section(1, 2, 1);
    assert_eq!(fog.get(16, 32, 16), NavCell::Passable);
    assert_eq!(fog.get(31, 47, 31), NavCell::Passable);

    // 3D ring eviction: 128 blocks away maps to the same slot and evicts the old tag
    fog.set(0, 0, 0, NavCell::Solid);
    assert_eq!(fog.get(0, 0, 0), NavCell::Solid);
    fog.set(128, 0, 0, NavCell::Hazard);
    assert_eq!(fog.get(128, 0, 0), NavCell::Hazard);
    assert_eq!(fog.get(0, 0, 0), NavCell::Unknown);

    // Tactile contact fills unknown feet/head/floor without overwriting known blocks
    fog.record_bot_contact(10, 20, 10, true, false, false);
    assert_eq!(fog.get(10, 19, 10), NavCell::Solid);
    assert_eq!(fog.get(10, 20, 10), NavCell::Passable);
    assert_eq!(fog.get(10, 21, 10), NavCell::Passable);
}

#[test]
fn dda_retina_scan_populates_fog_without_revealing_occluded_blocks() {
    let mut slab = TestWorldSlab::create("dda_fog", 16);
    // Wall at z = 6 (state_id 5 = oak_fence, state_id 1 = stone)
    for x in -4..=4 {
        for y in 0..=4 {
            let sid = if x == 0 && y == 1 { 5 } else { 1 };
            slab.set_block(0, x, y, 6, sid, SemanticFlags::SOLID.bits());
        }
    }
    // Hidden hazard directly behind the wall at z = 8 (must stay Unknown!)
    slab.set_block(
        0,
        0,
        1,
        8,
        9,
        SemanticFlags::LIQUID.bits() | SemanticFlags::HAZARDOUS.bits(),
    );

    let (arena, mirror) = slab.mount();
    let palette = NavPalette::from_proto(&v1::PaletteSync {
        palette_hash: 1,
        entries: vec![
            v1::PaletteEntry {
                state_id: 1,
                block_name: "minecraft:stone".to_string(),
                semantic_mask: SemanticFlags::SOLID.bits() as u32,
            },
            v1::PaletteEntry {
                state_id: 5,
                block_name: "minecraft:oak_fence".to_string(),
                semantic_mask: SemanticFlags::SOLID.bits() as u32,
            },
            v1::PaletteEntry {
                state_id: 9,
                block_name: "minecraft:lava".to_string(),
                semantic_mask: (SemanticFlags::LIQUID.bits() | SemanticFlags::HAZARDOUS.bits())
                    as u32,
            },
        ],
    });

    let grid = LocalChunkGrid::snapshot(&mirror, &arena, 0, 0.5, 0.5);
    let table = RetinaTable::default();
    let mut ray_buf = WorldRayBuffer::default();
    let mut hit_grid = HitGrid::default();
    let mut fog = FogOfWar::new();
    let mut visitor = FogRayVisitor::new(&mut fog, &palette);

    // Facing +Z (yaw = 0, pitch = 0) from (0.5, 1.62, 0.5)
    scan_retina_with_visitor(
        &grid,
        [0.5, 1.62, 0.5],
        0.0,
        0.0,
        32.0,
        SemanticFlags::from_bits(SemanticFlags::SOLID.bits() | SemanticFlags::LIQUID.bits()),
        &table,
        &mut ray_buf,
        &mut hit_grid,
        &mut visitor,
    );

    // Air in front of wall is Passable
    assert_eq!(fog.get(0, 1, 3), NavCell::Passable);
    // Visible wall blocks classified via palette
    assert_eq!(fog.get(0, 1, 6), NavCell::Fence);
    assert_eq!(fog.get(1, 1, 6), NavCell::Solid);
    // Occluded lava behind the wall remains Unknown (no X-ray cheating!)
    assert_eq!(fog.get(0, 1, 8), NavCell::Unknown);
}
