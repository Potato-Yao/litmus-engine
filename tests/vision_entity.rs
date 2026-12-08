use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use memmap2::MmapMut;

use litmus_engine::ipc::proto::v1;
use litmus_engine::vision::{
    CameraBasis, DEFAULT_ENTITY_HEIGHT, DEFAULT_ENTITY_WIDTH, EntityCategory, EntityMirror,
    EntityVisionParams, HEADER_SIZE, LIGHT_PLANE_BYTES, LocalChunkGrid, LosStrategy,
    MASK_PLANE_BYTES, META_STRIDE, SHM_MAGIC, SHM_VERSION, SLOT_STRIDE, STATE_ID_PLANE_BYTES,
    SectionKey, SemanticFlags, ShmArena, ShmSectionRef, TrackedEntity, WorldMirror, local_index,
    scan_entities,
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
            "litmus_entity_test_{label}_{}_{}_{}.shm",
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
        let slot = match self.active.get(&key) {
            Some(&slot) => slot,
            None => {
                let slot = self.free.pop_front().expect("free slot");
                self.active.insert(key, slot);
                self.init_slot_meta(slot, key, 2);
                self.entries.push(ShmSectionRef {
                    dim_id: key.dim_id,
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
            }
        };

        let idx = local_index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        let mask_off = self.masks_offset + (slot as usize) * MASK_PLANE_BYTES + idx;
        let state_off = self.state_ids_offset + (slot as usize) * STATE_ID_PLANE_BYTES + idx * 2;
        let meta_off = self.meta_offset + (slot as usize) * META_STRIDE;
        unsafe {
            let state_atom = &*(self.mmap.as_ptr().add(state_off) as *const AtomicU16);
            let prev_id = state_atom.load(Ordering::Relaxed);
            state_atom.store(state_id, Ordering::Relaxed);
            (&*(self.mmap.as_ptr().add(mask_off) as *const AtomicU8))
                .store(mask, Ordering::Relaxed);
            let count_atom = &*(self.mmap.as_ptr().add(meta_off + 28) as *const AtomicU16);
            let non_empty = count_atom.load(Ordering::Relaxed);
            if prev_id == 0 && state_id != 0 {
                count_atom.store(non_empty + 1, Ordering::Relaxed);
            } else if prev_id != 0 && state_id == 0 {
                count_atom.store(non_empty.saturating_sub(1), Ordering::Relaxed);
            }
        }
    }

    fn init_slot_meta(&self, slot: u32, key: SectionKey, generation: u64) {
        let off = self.meta_offset + (slot as usize) * META_STRIDE;
        let ptr = unsafe { self.mmap.as_ptr().add(off) };
        unsafe {
            (&*(ptr as *const AtomicU64)).store(generation, Ordering::Release);
            (&*(ptr.add(8) as *const AtomicU32)).store(key.dim_id, Ordering::Relaxed);
            (&*(ptr.add(12) as *const AtomicU32)).store(key.chunk_x as u32, Ordering::Relaxed);
            (&*(ptr.add(16) as *const AtomicU32)).store(key.section_y as u32, Ordering::Relaxed);
            (&*(ptr.add(20) as *const AtomicU32)).store(key.chunk_z as u32, Ordering::Relaxed);
            (&*(ptr.add(24) as *const AtomicU32)).store(0, Ordering::Relaxed);
        }
    }

    fn open_mirror(&self) -> (ShmArena, WorldMirror) {
        let arena = ShmArena::open(self._file.path()).expect("open shm arena");
        let mut mirror = WorldMirror::new();
        let report = mirror.ingest_shm_batch(&arena, &self.entries);
        assert!(!report.has_failures(), "unexpected ingest failures");
        (arena, mirror)
    }
}

fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

fn proto_entity(
    id: i32,
    entity_type: &str,
    pos: [f64; 3],
    width: f32,
    height: f32,
) -> v1::EntityState {
    v1::EntityState {
        entity_id: id,
        entity_type: entity_type.to_string(),
        x: pos[0],
        y: pos[1],
        z: pos[2],
        width,
        height,
        health: 20.0,
        ..Default::default()
    }
}

fn tracked(id: i32, entity_type: &str, pos: [f32; 3], width: f32, height: f32) -> TrackedEntity {
    TrackedEntity {
        entity_id: id,
        category: EntityCategory::from_entity_type(entity_type),
        entity_type: entity_type.to_string(),
        pos,
        vel: [0.0; 3],
        yaw: 0.0,
        pitch: 0.0,
        health: 20.0,
        width,
        height,
        held_item: String::new(),
        last_seen_tick: 1,
    }
}

#[test]
fn entity_mirror_ingest_update_remove_and_categories() {
    let mut mirror = EntityMirror::new();
    let batch1 = v1::EntitySnapshotBatch {
        server_tick: 10,
        dimension: "minecraft:overworld".to_string(),
        entities: vec![
            proto_entity(1, "minecraft:zombie", [1.0, 64.0, 10.0], 0.6, 1.95),
            proto_entity(2, "minecraft:cow", [3.0, 64.0, 12.0], 0.9, 1.4),
            proto_entity(3, "minecraft:item", [4.0, 64.0, 8.0], 0.0, 0.0),
            proto_entity(4, "minecraft:player", [5.0, 64.0, 15.0], 0.6, 1.8),
        ],
        removed_entity_ids: vec![],
    };
    mirror.ingest_batch(&batch1);
    assert_eq!(mirror.entity_count(), 4);
    assert_eq!(mirror.entity_count_in("minecraft:overworld"), 4);
    assert_eq!(
        mirror.get("minecraft:overworld", 1).unwrap().category,
        EntityCategory::Hostile
    );
    assert_eq!(
        mirror.get("minecraft:overworld", 2).unwrap().category,
        EntityCategory::Passive
    );
    assert_eq!(
        mirror.get("minecraft:overworld", 3).unwrap().category,
        EntityCategory::Item
    );
    // Zero width/height falls back to defaults.
    let item = mirror.get("minecraft:overworld", 3).unwrap();
    assert_eq!(item.width, DEFAULT_ENTITY_WIDTH);
    assert_eq!(item.height, DEFAULT_ENTITY_HEIGHT);
    assert_eq!(
        mirror.get("minecraft:overworld", 4).unwrap().category,
        EntityCategory::Player
    );

    // Update entity 2 and swap-remove entity 1 (non-last element).
    let batch2 = v1::EntitySnapshotBatch {
        server_tick: 11,
        dimension: "minecraft:overworld".to_string(),
        entities: vec![proto_entity(
            2,
            "minecraft:cow",
            [3.5, 64.0, 11.5],
            0.9,
            1.4,
        )],
        removed_entity_ids: vec![1, 999],
    };
    mirror.ingest_batch(&batch2);
    assert_eq!(mirror.entity_count_in("minecraft:overworld"), 3);
    assert!(mirror.get("minecraft:overworld", 1).is_none());
    let cow = mirror.get("minecraft:overworld", 2).unwrap();
    assert_eq!(cow.pos, [3.5, 64.0, 11.5]);
    assert_eq!(cow.last_seen_tick, 11);
    // Entity 4 was swapped into slot 0 and must remain resolvable by ID.
    assert!(mirror.get("minecraft:overworld", 4).is_some());
}

#[test]
fn scan_entities_visible_center_and_screen_projection() {
    let slab = TestWorldSlab::create("proj", 16);
    let (arena, world) = slab.open_mirror();
    let origin = [0.5f32, 65.62, 0.5];
    let grid = LocalChunkGrid::snapshot(&world, &arena, 0, origin[0], origin[2]);
    let basis = CameraBasis::from_mc_degrees(0.0, 0.0); // Facing +Z, right = -X

    let entities = vec![
        // Center directly at eye height (y = 65.62 - 0.9 = 64.72)
        tracked(1, "minecraft:zombie", [0.5, 64.72, 15.5], 0.6, 1.8),
        // To the right (-X in MC when facing +Z) and higher (+Y)
        tracked(2, "minecraft:phantom", [-3.5, 67.62, 15.5], 0.9, 0.5),
    ];

    let mut visible = Vec::new();
    scan_entities(
        &entities,
        &grid,
        origin,
        &basis,
        &EntityVisionParams::default(),
        &mut visible,
    );

    assert_eq!(visible.len(), 2);
    assert_eq!(visible[0].entity_id, 1);
    assert!((visible[0].distance - 15.0).abs() < 1e-3);
    assert!((visible[0].cam_depth - 15.0).abs() < 1e-3);
    assert!((visible[0].screen_pos[0] - 0.5).abs() < 1e-3);
    assert!((visible[0].screen_pos[1] - 0.5).abs() < 1e-3);
    assert!(visible[0].screen_bbox[0] < 0.5 && visible[0].screen_bbox[2] > 0.5);
    assert!(visible[0].screen_bbox[1] < 0.5 && visible[0].screen_bbox[3] > 0.5);

    assert_eq!(visible[1].entity_id, 2);
    assert!(visible[1].screen_pos[0] > 0.5, "right entity should have x > 0.5");
    assert!(visible[1].screen_pos[1] < 0.5, "upper entity should have y < 0.5");
}

#[test]
fn scan_entities_frustum_distance_self_exclusion_and_sorting() {
    let slab = TestWorldSlab::create("cull", 16);
    let (arena, world) = slab.open_mirror();
    let origin = [0.5f32, 65.62, 0.5];
    let grid = LocalChunkGrid::snapshot(&world, &arena, 0, origin[0], origin[2]);
    let basis = CameraBasis::from_mc_degrees(0.0, 0.0);

    let entities = vec![
        tracked(10, "minecraft:player", [0.5, 64.0, 0.5], 0.6, 1.8), // self
        tracked(11, "minecraft:zombie", [0.5, 64.0, -10.0], 0.6, 1.95), // behind
        tracked(12, "minecraft:zombie", [40.0, 64.0, 5.0], 0.6, 1.95), // outside 90° FOV
        tracked(13, "minecraft:zombie", [0.5, 64.0, 45.0], 0.6, 1.95), // beyond max_dist=30
        tracked(14, "minecraft:skeleton", [0.5, 64.0, 20.5], 0.6, 1.99), // visible far
        tracked(15, "minecraft:creeper", [0.5, 64.0, 6.5], 0.6, 1.7), // visible near
    ];

    let params = EntityVisionParams {
        max_dist: 30.0,
        self_entity_id: Some(10),
        ..Default::default()
    };

    let mut visible = Vec::new();
    scan_entities(&entities, &grid, origin, &basis, &params, &mut visible);

    let ids: Vec<i32> = visible.iter().map(|e| e.entity_id).collect();
    assert_eq!(ids, vec![15, 14]);
}

#[test]
fn scan_entities_los_wall_occlusion_and_flush_against_wall() {
    let mut slab = TestWorldSlab::create("wall", 16);
    // Solid wall at z = 8 spanning x in [-3, 3], y in [64, 68]
    for x in -3..=3 {
        for y in 64..=68 {
            slab.set_block(0, x, y, 8, 1, SemanticFlags::SOLID.bits());
        }
    }
    let (arena, world) = slab.open_mirror();
    let origin = [0.5f32, 65.62, 0.5];
    let grid = LocalChunkGrid::snapshot(&world, &arena, 0, origin[0], origin[2]);
    let basis = CameraBasis::from_mc_degrees(0.0, 0.0);

    let entities = vec![
        // Behind solid wall
        tracked(1, "minecraft:zombie", [0.5, 64.0, 12.5], 0.6, 1.95),
        // Standing directly in front of the wall (back face touches z = 8.0)
        tracked(2, "minecraft:villager", [0.5, 64.0, 7.7], 0.6, 1.95),
    ];

    let mut visible = Vec::new();
    scan_entities(
        &entities,
        &grid,
        origin,
        &basis,
        &EntityVisionParams::default(),
        &mut visible,
    );

    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].entity_id, 2);
}

#[test]
fn scan_entities_center_then_head_peeking_over_low_cover() {
    let mut slab = TestWorldSlab::create("peek", 16);
    // Low cover at z = 8, y = 65 (blocks [65.0, 66.0))
    for x in -2..=2 {
        slab.set_block(0, x, 65, 8, 1, SemanticFlags::SOLID.bits());
    }
    let (arena, world) = slab.open_mirror();
    let origin = [0.5f32, 66.2, 0.5];
    let grid = LocalChunkGrid::snapshot(&world, &arena, 0, origin[0], origin[2]);
    let basis = CameraBasis::from_mc_degrees(0.0, 0.0);

    // Entity feet at y = 64.5, height = 2.0 -> center y = 65.5 (occluded by y=65 wall at z=8),
    // head target y = 66.2 (clear through y=66 air).
    let entities = vec![tracked(1, "minecraft:skeleton", [0.5, 64.5, 14.5], 0.6, 2.0)];

    let mut visible = Vec::new();
    let center_only = EntityVisionParams {
        los_strategy: LosStrategy::CenterOnly,
        ..Default::default()
    };
    scan_entities(&entities, &grid, origin, &basis, &center_only, &mut visible);
    assert!(visible.is_empty(), "CenterOnly should be occluded by low wall");

    let center_then_head = EntityVisionParams {
        los_strategy: LosStrategy::CenterThenHead,
        ..Default::default()
    };
    scan_entities(
        &entities,
        &grid,
        origin,
        &basis,
        &center_then_head,
        &mut visible,
    );
    assert_eq!(visible.len(), 1, "CenterThenHead should see head over low wall");
    assert_eq!(visible[0].entity_id, 1);

    // Reusing `visible` with empty entities clears stale results.
    scan_entities(&[], &grid, origin, &basis, &center_then_head, &mut visible);
    assert!(visible.is_empty());
}
