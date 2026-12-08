use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use memmap2::MmapMut;

use litmus_engine::vision::{
    BlockFace, CameraBasis, FLAG_EMPTY, HEADER_SIZE, HitGrid, LIGHT_PLANE_BYTES, LocalChunkGrid,
    MASK_PLANE_BYTES, META_STRIDE, RayHit, RayVisitor, RetinaTable, SHM_MAGIC, SHM_VERSION,
    SLOT_STRIDE, STATE_ID_PLANE_BYTES, SectionKey, SemanticFlags, ShmArena, ShmSectionRef,
    WorldMirror, WorldRayBuffer, cast_ray, cast_ray_with_visitor, local_index, scan_retina,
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
            "litmus_dda_test_{label}_{}_{}_{}.shm",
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

/// Minimal `LITMUSS1` SoA slab builder for DDA integration tests.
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

    fn path(&self) -> &Path {
        self._file.path()
    }

    fn set_block(&mut self, dim_id: u32, x: i32, y: i32, z: i32, state_id: u16, mask: u8) {
        let key = SectionKey::new(dim_id, x >> 4, y >> 4, z >> 4);
        let slot = if let Some(&existing) = self.active.get(&key) {
            existing
        } else {
            let slot = self.free.pop_front().expect("free slot");
            let meta_off = self.meta_offset + (slot as usize) * META_STRIDE;
            self.mmap[meta_off + 8..meta_off + 12].copy_from_slice(&dim_id.to_le_bytes());
            self.mmap[meta_off + 12..meta_off + 16].copy_from_slice(&key.chunk_x.to_le_bytes());
            self.mmap[meta_off + 16..meta_off + 20].copy_from_slice(&key.section_y.to_le_bytes());
            self.mmap[meta_off + 20..meta_off + 24].copy_from_slice(&key.chunk_z.to_le_bytes());
            self.store_u32(meta_off + 24, 0);
            self.store_u16(meta_off + 28, 0);
            self.store_u64(meta_off, 2);
            self.active.insert(key, slot);

            let masks_off = self.masks_offset + (slot as usize) * MASK_PLANE_BYTES;
            self.entries.push(ShmSectionRef {
                dim_id,
                chunk_x: key.chunk_x,
                section_y: key.section_y,
                chunk_z: key.chunk_z,
                slot_index: slot as i32,
                data_offset: masks_off as u64,
                data_size: MASK_PLANE_BYTES as u32,
                generation: 2,
                flags: 0,
            });
            slot
        };

        let s = slot as usize;
        let idx = local_index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        let state_off = self.state_ids_offset + s * STATE_ID_PLANE_BYTES + idx * 2;
        let mask_off = self.masks_offset + s * MASK_PLANE_BYTES + idx;
        let meta_off = self.meta_offset + s * META_STRIDE;

        let prev_id = self.load_u16(state_off);
        self.store_u16(state_off, state_id);
        self.store_u8(mask_off, mask);

        let mut non_empty = self.load_u16(meta_off + 28);
        if prev_id == 0 && state_id != 0 {
            non_empty += 1;
            self.store_u16(meta_off + 28, non_empty);
        } else if prev_id != 0 && state_id == 0 {
            non_empty = non_empty.saturating_sub(1);
            self.store_u16(meta_off + 28, non_empty);
        }
    }

    fn mark_empty_section(&mut self, key: SectionKey) {
        self.entries.push(ShmSectionRef {
            dim_id: key.dim_id,
            chunk_x: key.chunk_x,
            section_y: key.section_y,
            chunk_z: key.chunk_z,
            slot_index: -1,
            data_offset: 0,
            data_size: 0,
            generation: 0,
            flags: FLAG_EMPTY,
        });
    }

    fn ingest_all(&self, arena: &ShmArena, mirror: &mut WorldMirror) {
        let report = mirror.ingest_shm_batch(arena, &self.entries);
        assert!(
            !report.has_failures(),
            "unexpected ingest failures: {:?}",
            report.failures
        );
    }

    fn load_u16(&self, offset: usize) -> u16 {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU16 };
        u16::from_le(unsafe { (*ptr).load(Ordering::Relaxed) })
    }

    fn store_u8(&self, offset: usize, value: u8) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU8 };
        unsafe { (*ptr).store(value, Ordering::Release) };
    }

    fn store_u16(&self, offset: usize, value: u16) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU16 };
        unsafe { (*ptr).store(value.to_le(), Ordering::Release) };
    }

    fn store_u32(&self, offset: usize, value: u32) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU32 };
        unsafe { (*ptr).store(value.to_le(), Ordering::Release) };
    }

    fn store_u64(&self, offset: usize, value: u64) {
        let ptr = unsafe { self.mmap.as_ptr().add(offset) as *const AtomicU64 };
        unsafe { (*ptr).store(value.to_le(), Ordering::Release) };
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn assert_vec_close(actual: [f32; 3], expected: [f32; 3]) {
    for i in 0..3 {
        assert!(
            (actual[i] - expected[i]).abs() < 1e-5,
            "axis {i}: expected {}, got {} (full: {actual:?} vs {expected:?})",
            expected[i],
            actual[i]
        );
    }
}

#[test]
fn camera_basis_matches_minecraft_coordinates_and_orthonormality() {
    // yaw = 0° faces +Z (South), right is -X, up is +Y
    let south = CameraBasis::from_mc_degrees(0.0, 0.0);
    assert_vec_close(south.forward, [0.0, 0.0, 1.0]);
    assert_vec_close(south.right, [-1.0, 0.0, 0.0]);
    assert_vec_close(south.up, [0.0, 1.0, 0.0]);

    // yaw = 90° faces -X (West), right is -Z
    let west = CameraBasis::from_mc_degrees(90.0, 0.0);
    assert_vec_close(west.forward, [-1.0, 0.0, 0.0]);
    assert_vec_close(west.right, [0.0, 0.0, -1.0]);
    assert_vec_close(west.up, [0.0, 1.0, 0.0]);

    // pitch = -90° looks straight up (+Y) without degeneracy
    let up = CameraBasis::from_mc_degrees(0.0, -90.0);
    assert_vec_close(up.forward, [0.0, 1.0, 0.0]);
    assert!((dot(up.forward, up.right)).abs() < 1e-5);
    assert!((dot(up.forward, up.up)).abs() < 1e-5);
    assert!((dot(up.right, up.up)).abs() < 1e-5);

    // pitch = +90° looks straight down (-Y)
    let down = CameraBasis::from_mc_degrees(45.0, 90.0);
    assert_vec_close(down.forward, [0.0, -1.0, 0.0]);
    assert!((dot(down.up, down.up) - 1.0).abs() < 1e-5);

    // General angles preserve unit length & orthogonality across rotated retina rays
    let table = RetinaTable::default();
    let basis = CameraBasis::from_mc_degrees(137.5, -28.0);
    let mut buf = WorldRayBuffer::default();
    table.rotate_into(&basis, &mut buf);
    assert_eq!(buf.len(), 120 * 60);
    for k in 0..buf.len() {
        let len2 = buf.dx[k] * buf.dx[k] + buf.dy[k] * buf.dy[k] + buf.dz[k] * buf.dz[k];
        assert!((len2 - 1.0).abs() < 1e-4, "ray {k} not unit length: {len2}");
    }
}

#[test]
fn casts_axis_aligned_diagonal_negative_and_boundary_rays() {
    let mut slab = TestWorldSlab::create("basic", 32);
    // Solid wall at z = 10
    slab.set_block(0, 0, 64, 10, 101, SemanticFlags::SOLID.bits());
    // Water block at z = 5, solid stone behind it at z = 8
    slab.set_block(0, 2, 64, 5, 200, SemanticFlags::LIQUID.bits());
    slab.set_block(0, 2, 64, 8, 201, SemanticFlags::SOLID.bits());
    // Negative-coordinate solid block at (-18, -50, -4)
    slab.set_block(0, -18, -50, -4, 303, SemanticFlags::SOLID.bits());
    // Boundary test block at (9, 64, 0)
    slab.set_block(0, 9, 64, 0, 404, SemanticFlags::SOLID.bits());

    let arena = ShmArena::open(slab.path()).expect("open arena");
    let mut mirror = WorldMirror::new();
    slab.ingest_all(&arena, &mut mirror);

    let grid = LocalChunkGrid::snapshot(&mirror, &arena, 0, 0.5, 0.5);

    // 1. Axis-aligned +Z hit
    let h = cast_ray(&grid, [0.5, 64.5, 0.5], [0.0, 0.0, 1.0], 64.0, SemanticFlags::SOLID);
    assert!(h.hit);
    assert_eq!((h.block_x, h.block_y, h.block_z), (0, 64, 10));
    assert_eq!(h.face, BlockFace::NegZ);
    assert_eq!(h.state_id, 101);
    assert!((h.dist - 9.5).abs() < 1e-4);

    // 2. Origin inside solid block
    let inside = cast_ray(
        &grid,
        [0.5, 64.5, 10.5],
        [0.0, 0.0, 1.0],
        64.0,
        SemanticFlags::SOLID,
    );
    assert!(inside.hit);
    assert_eq!(inside.face, BlockFace::Inside);
    assert_eq!(inside.dist, 0.0);
    assert_eq!(inside.state_id, 101);

    // 3. Exact integer boundary ox = 10.0 stepping along -X into x = 9
    let bnd = cast_ray(
        &grid,
        [10.0, 64.5, 0.5],
        [-1.0, 0.0, 0.0],
        64.0,
        SemanticFlags::SOLID,
    );
    assert!(bnd.hit);
    assert_eq!((bnd.block_x, bnd.block_y, bnd.block_z), (9, 64, 0));
    assert_eq!(bnd.face, BlockFace::PosX);
    assert_eq!(bnd.dist, 0.0);
    assert_eq!(bnd.state_id, 404);

    // 4. hit_mask filtering: SOLID passes through LIQUID, SOLID|LIQUID stops at LIQUID
    let through_water = cast_ray(
        &grid,
        [2.5, 64.5, 0.5],
        [0.0, 0.0, 1.0],
        64.0,
        SemanticFlags::SOLID,
    );
    assert!(through_water.hit);
    assert_eq!((through_water.block_x, through_water.block_y, through_water.block_z), (2, 64, 8));
    assert_eq!(through_water.state_id, 201);

    let hit_water = cast_ray(
        &grid,
        [2.5, 64.5, 0.5],
        [0.0, 0.0, 1.0],
        64.0,
        SemanticFlags::from_bits(SemanticFlags::SOLID.bits() | SemanticFlags::LIQUID.bits()),
    );
    assert!(hit_water.hit);
    assert_eq!((hit_water.block_x, hit_water.block_y, hit_water.block_z), (2, 64, 5));
    assert_eq!(hit_water.state_id, 200);
    assert!(hit_water.mask.is_liquid());

    // 5. Negative coordinates
    let neg_grid = LocalChunkGrid::snapshot(&mirror, &arena, 0, -12.5, -3.5);
    let neg_hit = cast_ray(
        &neg_grid,
        [-12.5, -49.5, -3.5],
        [-1.0, 0.0, 0.0],
        64.0,
        SemanticFlags::SOLID,
    );
    assert!(neg_hit.hit);
    assert_eq!((neg_hit.block_x, neg_hit.block_y, neg_hit.block_z), (-18, -50, -4));
    assert_eq!(neg_hit.face, BlockFace::PosX);
    assert_eq!(neg_hit.state_id, 303);
}

/// Simple 1-voxel-at-a-time reference DDA (no empty-section skipping) for differential testing.
fn reference_dda(
    mirror: &WorldMirror,
    arena: &ShmArena,
    dim_id: u32,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    hit_mask: SemanticFlags,
) -> RayHit {
    let [ox, oy, oz] = origin;
    let [dx, dy, dz] = dir;
    let cx0 = (ox.floor() as i32) >> 4;
    let cz0 = (oz.floor() as i32) >> 4;

    let mut x = ox.floor() as i32;
    let mut y = oy.floor() as i32;
    let mut z = oz.floor() as i32;

    let (sx, mut tx, tdx) = if dx > 0.0 {
        (1, ((x + 1) as f32 - ox) / dx, 1.0 / dx)
    } else if dx < 0.0 {
        (-1, (ox - x as f32) / -dx, 1.0 / -dx)
    } else {
        (0, f32::INFINITY, f32::INFINITY)
    };
    let (sy, mut ty, tdy) = if dy > 0.0 {
        (1, ((y + 1) as f32 - oy) / dy, 1.0 / dy)
    } else if dy < 0.0 {
        (-1, (oy - y as f32) / -dy, 1.0 / -dy)
    } else {
        (0, f32::INFINITY, f32::INFINITY)
    };
    let (sz, mut tz, tdz) = if dz > 0.0 {
        (1, ((z + 1) as f32 - oz) / dz, 1.0 / dz)
    } else if dz < 0.0 {
        (-1, (oz - z as f32) / -dz, 1.0 / -dz)
    } else {
        (0, f32::INFINITY, f32::INFINITY)
    };

    let mut t = 0.0f32;
    let mut face = BlockFace::Inside;

    loop {
        if ((x >> 4) - cx0).abs() > 4 || ((z >> 4) - cz0).abs() > 4 {
            return RayHit::miss(max_dist);
        }
        if let Some(mask) = mirror.block_mask(arena, dim_id, x, y, z)
            && (mask.bits() & hit_mask.bits()) != 0
        {
            let state_id = mirror.block_state_id(arena, dim_id, x, y, z).unwrap_or(0);
            return RayHit {
                hit: true,
                block_x: x,
                block_y: y,
                block_z: z,
                dist: t,
                face,
                mask,
                state_id,
            };
        }
        if tx <= ty && tx <= tz {
            t = tx;
            if t > max_dist {
                return RayHit::miss(max_dist);
            }
            x += sx;
            tx += tdx;
            face = if sx > 0 {
                BlockFace::NegX
            } else {
                BlockFace::PosX
            };
        } else if ty <= tz {
            t = ty;
            if t > max_dist {
                return RayHit::miss(max_dist);
            }
            y += sy;
            ty += tdy;
            face = if sy > 0 {
                BlockFace::NegY
            } else {
                BlockFace::PosY
            };
        } else {
            t = tz;
            if t > max_dist {
                return RayHit::miss(max_dist);
            }
            z += sz;
            tz += tdz;
            face = if sz > 0 {
                BlockFace::NegZ
            } else {
                BlockFace::PosZ
            };
        }
    }
}

#[derive(Default)]
struct CountingVisitor {
    empty_skips: usize,
    hits: usize,
}

impl RayVisitor for CountingVisitor {
    fn on_empty_section(&mut self, _sx: i32, _sy: i32, _sz: i32) {
        self.empty_skips += 1;
    }

    fn on_hit(&mut self, _hit: &RayHit) {
        self.hits += 1;
    }
}

#[test]
fn empty_section_skip_matches_brute_force_voxel_dda_exactly() {
    let mut slab = TestWorldSlab::create("differential", 64);

    // Explicitly mark inner sections around origin (0, 0, 0) as EMPTY to exercise 2-level skips.
    for cx in -2..=2 {
        for cz in -2..=2 {
            for sy in -1..=2 {
                slab.mark_empty_section(SectionKey::new(0, cx, sy, cz));
            }
        }
    }

    // Place scattered obstacles in outer sections (chunks ±2..±3, various heights)
    for y in -12..36 {
        for x in -35..=-30 {
            slab.set_block(0, x, y, 22, 50, SemanticFlags::SOLID.bits());
        }
        for z in -36..=-28 {
            slab.set_block(0, 34, y, z, 51, SemanticFlags::SOLID.bits());
        }
    }
    // Floating platform above empty space and floor below empty space
    for x in -20..=20 {
        for z in -20..=20 {
            slab.set_block(0, x, -20, z, 60, SemanticFlags::SOLID.bits());
            if (x + z) % 3 == 0 {
                slab.set_block(0, x, 35, z, 61, SemanticFlags::SOLID.bits());
            }
        }
    }

    let arena = ShmArena::open(slab.path()).expect("open arena");
    let mut mirror = WorldMirror::new();
    slab.ingest_all(&arena, &mut mirror);

    let origin = [3.3, 7.7, -2.4];
    let grid = LocalChunkGrid::snapshot(&mirror, &arena, 0, origin[0], origin[2]);
    let mut visitor = CountingVisitor::default();

    // Sweep 24 azimuths × 17 elevations = 408 diverse 3D rays
    for yaw_idx in 0..24 {
        let yaw = (yaw_idx as f32) * 15.0 + 3.7;
        for pitch_idx in 0..17 {
            let pitch = -80.0 + (pitch_idx as f32) * 10.0;
            let dir = CameraBasis::from_mc_degrees(yaw, pitch).forward;

            let fast = cast_ray_with_visitor(
                &grid,
                origin,
                dir,
                64.0,
                SemanticFlags::SOLID,
                &mut visitor,
            );
            let slow = reference_dda(&mirror, &arena, 0, origin, dir, 64.0, SemanticFlags::SOLID);

            assert_eq!(fast.hit, slow.hit, "hit mismatch for yaw={yaw}, pitch={pitch}");
            if fast.hit {
                assert_eq!(
                    (fast.block_x, fast.block_y, fast.block_z),
                    (slow.block_x, slow.block_y, slow.block_z),
                    "block mismatch for yaw={yaw}, pitch={pitch}"
                );
                assert_eq!(fast.face, slow.face, "face mismatch for yaw={yaw}, pitch={pitch}");
                assert_eq!(fast.state_id, slow.state_id);
                assert!(
                    (fast.dist - slow.dist).abs() < 1e-3,
                    "dist mismatch: fast={} vs slow={} for yaw={yaw}, pitch={pitch}",
                    fast.dist,
                    slow.dist
                );
            }
        }
    }

    assert!(visitor.empty_skips > 100, "expected empty-section skips");
    assert!(visitor.hits > 50, "expected multiple hits");
}

#[test]
fn scan_retina_120x60_renders_wall_and_reflects_live_shm_block_patch() {
    let mut slab = TestWorldSlab::create("retina", 16);
    // Solid wall at z = 10, x in [-4, 4], y in [62, 67]
    for x in -4..=4 {
        for y in 62..=67 {
            slab.set_block(0, x, y, 10, 700, SemanticFlags::SOLID.bits());
        }
    }

    let arena = ShmArena::open(slab.path()).expect("open arena");
    let mut mirror = WorldMirror::new();
    slab.ingest_all(&arena, &mut mirror);

    let grid = LocalChunkGrid::snapshot(&mirror, &arena, 0, 0.5, 0.5);
    let table = RetinaTable::default();
    let mut ray_buf = WorldRayBuffer::with_capacity(table.len());
    let mut hit_grid = HitGrid::new(table.width(), table.height());

    scan_retina(
        &grid,
        [0.5, 64.5, 0.5],
        0.0,
        0.0,
        64.0,
        SemanticFlags::SOLID,
        &table,
        &mut ray_buf,
        &mut hit_grid,
    );

    assert_eq!(hit_grid.width(), 120);
    assert_eq!(hit_grid.height(), 60);

    // Center pixel hits the wall at (0, 64, 10)
    let center = hit_grid.get(60, 30);
    assert!(center.hit);
    assert_eq!((center.block_x, center.block_y, center.block_z), (0, 64, 10));
    assert_eq!(center.state_id, 700);
    assert_eq!(center.face, BlockFace::NegZ);

    // Top-left corner misses into the sky
    assert!(!hit_grid.get(0, 0).hit);

    // Patch a window at (0, 64, 10) directly in SHM -> next scan sees sky through it immediately
    slab.set_block(0, 0, 64, 10, 0, 0);
    scan_retina(
        &grid,
        [0.5, 64.5, 0.5],
        0.0,
        0.0,
        64.0,
        SemanticFlags::SOLID,
        &table,
        &mut ray_buf,
        &mut hit_grid,
    );
    assert!(!hit_grid.get(60, 30).hit);
}
