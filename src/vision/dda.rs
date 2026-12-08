//! Zero-copy 3D Amanatides-Woo DDA raycaster with `9×9` `LocalChunkGrid` snapshot,
//! intra-ray section pointer caching, and $O(1)$ 2-level empty-section skipping.

use crate::vision::camera::{CameraBasis, RetinaTable, WorldRayBuffer};
use crate::vision::chunk::{SemanticFlags, local_index};
use crate::vision::shm::{ShmArena, ShmSectionView};
use crate::vision::world::{ChunkColumn, SectionSlot, WorldMirror};

/// Radius of the per-frame local chunk snapshot (`4` chunks = 64 blocks max view distance).
pub const LOCAL_GRID_RADIUS: i32 = 4;
/// Side length of the local chunk snapshot (`2 * 4 + 1 = 9`).
pub const LOCAL_GRID_SIDE: usize = (LOCAL_GRID_RADIUS as usize) * 2 + 1;
/// Total chunks in the per-frame local snapshot (`9 × 9 = 81`).
pub const LOCAL_GRID_CELLS: usize = LOCAL_GRID_SIDE * LOCAL_GRID_SIDE;

/// Face of the hit voxel entered by the ray.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlockFace {
    #[default]
    Inside = 0,
    NegX = 1,
    PosX = 2,
    NegY = 3,
    PosY = 4,
    NegZ = 5,
    PosZ = 6,
}

/// Result of casting a single 3D DDA ray.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayHit {
    /// `true` if a block matching `hit_mask` was hit; `false` for sky/miss.
    pub hit: bool,
    pub block_x: i32,
    pub block_y: i32,
    pub block_z: i32,
    /// Ray distance `t` from origin to the entry face (or `max_dist` on miss).
    pub dist: f32,
    pub face: BlockFace,
    pub mask: SemanticFlags,
    /// Block state ID read from the cold `StateIdsPlane` only when `hit == true`.
    pub state_id: u16,
}

impl RayHit {
    #[inline(always)]
    pub const fn miss(max_dist: f32) -> Self {
        Self {
            hit: false,
            block_x: 0,
            block_y: 0,
            block_z: 0,
            dist: max_dist,
            face: BlockFace::Inside,
            mask: SemanticFlags::NONE,
            state_id: 0,
        }
    }
}

/// Reusable row-major `width × height` retina hit buffer consumed by 2D clustering (`cluster.rs`).
#[derive(Clone, Debug, Default)]
pub struct HitGrid {
    width: usize,
    height: usize,
    hits: Vec<RayHit>,
}

impl HitGrid {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            hits: vec![RayHit::miss(0.0); width * height],
        }
    }

    pub fn resize(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
        let len = width * height;
        if self.hits.len() != len {
            self.hits.resize(len, RayHit::miss(0.0));
        }
    }

    #[inline(always)]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    pub const fn height(&self) -> usize {
        self.height
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[RayHit] {
        &self.hits
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [RayHit] {
        &mut self.hits
    }

    #[inline(always)]
    pub fn row(&self, row: usize) -> &[RayHit] {
        let start = row * self.width;
        &self.hits[start..start + self.width]
    }

    #[inline(always)]
    pub fn get(&self, col: usize, row: usize) -> &RayHit {
        &self.hits[row * self.width + col]
    }
}

/// Optional zero-cost callback hook for downstream consumers like `fog_of_war.rs`.
///
/// Using `NoopVisitor` (default) compiles away completely to zero instructions.
pub trait RayVisitor {
    #[inline(always)]
    fn on_air_voxel(&mut self, _x: i32, _y: i32, _z: i32) {}

    #[inline(always)]
    fn on_empty_section(&mut self, _sx: i32, _sy: i32, _sz: i32) {}

    #[inline(always)]
    fn on_hit(&mut self, _hit: &RayHit) {}
}

/// Zero-sized no-op visitor used by `cast_ray` and `scan_retina`.
#[derive(Copy, Clone, Debug, Default)]
pub struct NoopVisitor;

impl RayVisitor for NoopVisitor {}

enum LocalSection<'a> {
    OutOfBounds,
    Empty,
    Populated(ShmSectionView<'a>),
}

/// Stack-allocated `9 × 9` chunk-column snapshot for one bot's vision frame.
///
/// Eliminates all `HashMap` lookups during the 7,200-ray DDA scan while reading
/// directly from `ShmArena`'s zero-copy SoA planes.
pub struct LocalChunkGrid<'a> {
    arena: &'a ShmArena,
    cx_min: i32,
    cz_min: i32,
    chunks: [Option<&'a ChunkColumn>; LOCAL_GRID_CELLS],
}

impl<'a> LocalChunkGrid<'a> {
    /// Captures the `9 × 9` chunk neighborhood centered on `(origin_x, origin_z)`.
    pub fn snapshot(
        mirror: &'a WorldMirror,
        arena: &'a ShmArena,
        dim_id: u32,
        origin_x: f32,
        origin_z: f32,
    ) -> Self {
        let cx0 = (origin_x.floor() as i32) >> 4;
        let cz0 = (origin_z.floor() as i32) >> 4;
        let cx_min = cx0 - LOCAL_GRID_RADIUS;
        let cz_min = cz0 - LOCAL_GRID_RADIUS;

        let mut chunks = [None; LOCAL_GRID_CELLS];
        for lz in 0..LOCAL_GRID_SIDE {
            let cz = cz_min + lz as i32;
            let row_off = lz * LOCAL_GRID_SIDE;
            for lx in 0..LOCAL_GRID_SIDE {
                let cx = cx_min + lx as i32;
                chunks[row_off + lx] = mirror.get_chunk(dim_id, cx, cz);
            }
        }

        Self {
            arena,
            cx_min,
            cz_min,
            chunks,
        }
    }

    #[inline(always)]
    fn section(&self, sx: i32, sy: i32, sz: i32) -> LocalSection<'a> {
        let lx = sx.wrapping_sub(self.cx_min) as u32;
        let lz = sz.wrapping_sub(self.cz_min) as u32;
        if lx >= LOCAL_GRID_SIDE as u32 || lz >= LOCAL_GRID_SIDE as u32 {
            return LocalSection::OutOfBounds;
        }
        let Some(col) = self.chunks[(lz as usize) * LOCAL_GRID_SIDE + (lx as usize)] else {
            return LocalSection::Empty;
        };
        match col.section(sy) {
            SectionSlot::Unloaded | SectionSlot::Empty => LocalSection::Empty,
            slot @ SectionSlot::Mapped { .. } => match slot.view(self.arena) {
                Some(view) if !view.is_empty() => LocalSection::Populated(view),
                Some(_) | None => LocalSection::Empty,
            },
        }
    }
}

/// Casts a single 3D DDA ray against `grid` using a `NoopVisitor`.
///
/// Suitable for both terrain scanning and entity Line-of-Sight checks.
#[inline]
pub fn cast_ray(
    grid: &LocalChunkGrid<'_>,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    hit_mask: SemanticFlags,
) -> RayHit {
    cast_ray_with_visitor(grid, origin, dir, max_dist, hit_mask, &mut NoopVisitor)
}

/// Casts a single 3D Amanatides-Woo DDA ray with 2-level empty-section skipping
/// and an optional `RayVisitor` hook.
///
/// `dir` should be a unit vector (`||dir|| == 1`).
pub fn cast_ray_with_visitor<V: RayVisitor>(
    grid: &LocalChunkGrid<'_>,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    hit_mask: SemanticFlags,
    visitor: &mut V,
) -> RayHit {
    if !max_dist.is_finite()
        || max_dist < 0.0
        || !origin[0].is_finite()
        || !origin[1].is_finite()
        || !origin[2].is_finite()
        || !dir[0].is_finite()
        || !dir[1].is_finite()
        || !dir[2].is_finite()
    {
        return RayHit::miss(0.0);
    }

    let [ox, oy, oz] = origin;
    let [dx, dy, dz] = dir;
    let hit_bits = hit_mask.bits();

    let mut x = ox.floor() as i32;
    let mut y = oy.floor() as i32;
    let mut z = oz.floor() as i32;

    let (step_x, mut t_max_x, t_delta_x) = init_axis(ox, dx, x);
    let (step_y, mut t_max_y, t_delta_y) = init_axis(oy, dy, y);
    let (step_z, mut t_max_z, t_delta_z) = init_axis(oz, dz, z);

    let mut t = 0.0f32;
    let mut face = BlockFace::Inside;

    // Intra-ray section pointer cache (invalidated on ~6.25% section-cross steps).
    let mut cur_sx = i32::MIN;
    let mut cur_sy = i32::MIN;
    let mut cur_sz = i32::MIN;
    let mut cur_view: Option<ShmSectionView<'_>> = None;

    loop {
        let sx = x >> 4;
        let sy = y >> 4;
        let sz = z >> 4;

        if sx != cur_sx || sy != cur_sy || sz != cur_sz {
            match grid.section(sx, sy, sz) {
                LocalSection::OutOfBounds => return RayHit::miss(max_dist),
                LocalSection::Empty => {
                    visitor.on_empty_section(sx, sy, sz);

                    // 2-level empty-section skip: jump directly to exit face of this 16×16×16 box.
                    let t_exit_x = section_exit_t(ox, step_x, t_delta_x, sx);
                    let t_exit_y = section_exit_t(oy, step_y, t_delta_y, sy);
                    let t_exit_z = section_exit_t(oz, step_z, t_delta_z, sz);

                    if t_exit_x <= t_exit_y && t_exit_x <= t_exit_z {
                        t = t_exit_x;
                        if t > max_dist {
                            return RayHit::miss(max_dist);
                        }
                        x = if step_x > 0 {
                            (sx + 1) * 16
                        } else {
                            sx * 16 - 1
                        };
                        y = ((oy + t * dy).floor() as i32).clamp(sy * 16, sy * 16 + 15);
                        z = ((oz + t * dz).floor() as i32).clamp(sz * 16, sz * 16 + 15);
                        face = if step_x > 0 {
                            BlockFace::NegX
                        } else {
                            BlockFace::PosX
                        };
                    } else if t_exit_y <= t_exit_z {
                        t = t_exit_y;
                        if t > max_dist {
                            return RayHit::miss(max_dist);
                        }
                        y = if step_y > 0 {
                            (sy + 1) * 16
                        } else {
                            sy * 16 - 1
                        };
                        x = ((ox + t * dx).floor() as i32).clamp(sx * 16, sx * 16 + 15);
                        z = ((oz + t * dz).floor() as i32).clamp(sz * 16, sz * 16 + 15);
                        face = if step_y > 0 {
                            BlockFace::NegY
                        } else {
                            BlockFace::PosY
                        };
                    } else {
                        t = t_exit_z;
                        if t > max_dist {
                            return RayHit::miss(max_dist);
                        }
                        z = if step_z > 0 {
                            (sz + 1) * 16
                        } else {
                            sz * 16 - 1
                        };
                        x = ((ox + t * dx).floor() as i32).clamp(sx * 16, sx * 16 + 15);
                        y = ((oy + t * dy).floor() as i32).clamp(sy * 16, sy * 16 + 15);
                        face = if step_z > 0 {
                            BlockFace::NegZ
                        } else {
                            BlockFace::PosZ
                        };
                    }

                    t_max_x = voxel_exit_t(ox, step_x, t_delta_x, x);
                    t_max_y = voxel_exit_t(oy, step_y, t_delta_y, y);
                    t_max_z = voxel_exit_t(oz, step_z, t_delta_z, z);
                    cur_sx = i32::MIN;
                    cur_view = None;
                    continue;
                }
                LocalSection::Populated(view) => {
                    cur_sx = sx;
                    cur_sy = sy;
                    cur_sz = sz;
                    cur_view = Some(view);
                }
            }
        }

        // Fast path (~93.75%): read 1 byte from hot MasksPlane in SHM.
        let view = cur_view.expect("populated section cached");
        let idx = local_index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        let mask = view.semantic_mask_at(idx);

        if (mask.bits() & hit_bits) != 0 {
            // Cold read: touch StateIdsPlane only once on hit.
            let state_id = view.state_id_at(idx);
            let hit = RayHit {
                hit: true,
                block_x: x,
                block_y: y,
                block_z: z,
                dist: t,
                face,
                mask,
                state_id,
            };
            visitor.on_hit(&hit);
            return hit;
        }

        visitor.on_air_voxel(x, y, z);

        // Advance one voxel along the earliest axis crossing.
        if t_max_x <= t_max_y && t_max_x <= t_max_z {
            t = t_max_x;
            if t > max_dist {
                return RayHit::miss(max_dist);
            }
            x += step_x;
            t_max_x += t_delta_x;
            face = if step_x > 0 {
                BlockFace::NegX
            } else {
                BlockFace::PosX
            };
        } else if t_max_y <= t_max_z {
            t = t_max_y;
            if t > max_dist {
                return RayHit::miss(max_dist);
            }
            y += step_y;
            t_max_y += t_delta_y;
            face = if step_y > 0 {
                BlockFace::NegY
            } else {
                BlockFace::PosY
            };
        } else {
            t = t_max_z;
            if t > max_dist {
                return RayHit::miss(max_dist);
            }
            z += step_z;
            t_max_z += t_delta_z;
            face = if step_z > 0 {
                BlockFace::NegZ
            } else {
                BlockFace::PosZ
            };
        }
    }
}

/// Scans an entire `RetinaTable` (`width × height`) into `out_grid` with zero
/// per-frame heap allocations once `ray_buf` and `out_grid` are warmed up.
#[allow(clippy::too_many_arguments)]
pub fn scan_retina(
    grid: &LocalChunkGrid<'_>,
    origin: [f32; 3],
    yaw_deg: f32,
    pitch_deg: f32,
    max_dist: f32,
    hit_mask: SemanticFlags,
    table: &RetinaTable,
    ray_buf: &mut WorldRayBuffer,
    out_grid: &mut HitGrid,
) {
    scan_retina_with_visitor(
        grid,
        origin,
        yaw_deg,
        pitch_deg,
        max_dist,
        hit_mask,
        table,
        ray_buf,
        out_grid,
        &mut NoopVisitor,
    );
}

/// Scans an entire `RetinaTable` with a custom `RayVisitor` (e.g. `FogOfWar`).
#[allow(clippy::too_many_arguments)]
pub fn scan_retina_with_visitor<V: RayVisitor>(
    grid: &LocalChunkGrid<'_>,
    origin: [f32; 3],
    yaw_deg: f32,
    pitch_deg: f32,
    max_dist: f32,
    hit_mask: SemanticFlags,
    table: &RetinaTable,
    ray_buf: &mut WorldRayBuffer,
    out_grid: &mut HitGrid,
    visitor: &mut V,
) {
    let basis = CameraBasis::from_mc_degrees(yaw_deg, pitch_deg);
    table.rotate_into(&basis, ray_buf);
    out_grid.resize(table.width(), table.height());

    let n = table.len();
    let dx = &ray_buf.dx[..n];
    let dy = &ray_buf.dy[..n];
    let dz = &ray_buf.dz[..n];
    let out = out_grid.as_mut_slice();

    for k in 0..n {
        out[k] = cast_ray_with_visitor(
            grid,
            origin,
            [dx[k], dy[k], dz[k]],
            max_dist,
            hit_mask,
            visitor,
        );
    }
}

#[inline(always)]
fn init_axis(o: f32, d: f32, coord: i32) -> (i32, f32, f32) {
    if d > 0.0 {
        let inv_d = d.recip();
        let t_max = ((coord + 1) as f32 - o) * inv_d;
        (1, t_max, inv_d)
    } else if d < 0.0 {
        let inv_d = (-d).recip();
        let t_max = (o - coord as f32) * inv_d;
        (-1, t_max, inv_d)
    } else {
        (0, f32::INFINITY, f32::INFINITY)
    }
}

#[inline(always)]
fn section_exit_t(o: f32, step: i32, t_delta: f32, sec_coord: i32) -> f32 {
    if step > 0 {
        (((sec_coord + 1) * 16) as f32 - o) * t_delta
    } else if step < 0 {
        (o - (sec_coord * 16) as f32) * t_delta
    } else {
        f32::INFINITY
    }
}

#[inline(always)]
fn voxel_exit_t(o: f32, step: i32, t_delta: f32, coord: i32) -> f32 {
    if step > 0 {
        ((coord + 1) as f32 - o) * t_delta
    } else if step < 0 {
        (o - coord as f32) * t_delta
    } else {
        f32::INFINITY
    }
}
