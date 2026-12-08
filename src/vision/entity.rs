//! Shared entity mirror and per-bot entity vision (frustum culling, DDA LOS, and 2D projection).
//!
//! Dynamic entities bypass the sparse `120×60` terrain ray grid so small or distant
//! targets are never missed between rays. Instead, each bot iterates the contiguous
//! entity slice for its dimension, applies distance + frustum culling, verifies
//! line-of-sight against the frame's `LocalChunkGrid`, and projects visible AABBs
//! into normalized `[0, 1]²` screen coordinates.

use std::collections::HashMap;

use crate::ipc::proto::v1;
use crate::vision::camera::{CameraBasis, DEFAULT_FOV_X_DEG, DEFAULT_FOV_Y_DEG};
use crate::vision::chunk::SemanticFlags;
use crate::vision::dda::{LocalChunkGrid, cast_ray};

/// Fallback horizontal hitbox width when a server omits `EntityState.width` (0.0).
pub const DEFAULT_ENTITY_WIDTH: f32 = 0.6;
/// Fallback vertical hitbox height when a server omits `EntityState.height` (0.0).
pub const DEFAULT_ENTITY_HEIGHT: f32 = 1.8;
/// Minimum camera-space forward depth used for near-plane checks and corner clamping.
pub const NEAR_PLANE_EPS: f32 = 0.05;
/// Minimum entity height for attempting a secondary head/upper-body LOS ray.
const HEAD_LOS_MIN_HEIGHT: f32 = 0.6;

/// Coarse semantic category derived once on ingest from `EntityState.entity_type`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EntityCategory {
    Player = 0,
    Hostile = 1,
    Passive = 2,
    Item = 3,
    Projectile = 4,
    Vehicle = 5,
    #[default]
    Other = 6,
}

impl EntityCategory {
    /// Classifies a Minecraft entity type identifier (e.g. `"minecraft:zombie"`).
    pub fn from_entity_type(entity_type: &str) -> Self {
        let name = strip_mc_namespace(entity_type);
        match name {
            "player" => Self::Player,
            "zombie"
            | "husk"
            | "drowned"
            | "zombie_villager"
            | "skeleton"
            | "stray"
            | "wither_skeleton"
            | "bogged"
            | "creeper"
            | "spider"
            | "cave_spider"
            | "enderman"
            | "witch"
            | "slime"
            | "magma_cube"
            | "phantom"
            | "blaze"
            | "ghast"
            | "pillager"
            | "vindicator"
            | "evoker"
            | "ravager"
            | "vex"
            | "silverfish"
            | "endermite"
            | "guardian"
            | "elder_guardian"
            | "shulker"
            | "hoglin"
            | "zoglin"
            | "piglin"
            | "piglin_brute"
            | "zombified_piglin"
            | "warden"
            | "wither"
            | "ender_dragon"
            | "breeze" => Self::Hostile,
            "cow"
            | "mooshroom"
            | "pig"
            | "sheep"
            | "chicken"
            | "villager"
            | "wandering_trader"
            | "horse"
            | "donkey"
            | "mule"
            | "skeleton_horse"
            | "zombie_horse"
            | "llama"
            | "trader_llama"
            | "wolf"
            | "cat"
            | "ocelot"
            | "fox"
            | "rabbit"
            | "bee"
            | "iron_golem"
            | "snow_golem"
            | "squid"
            | "glow_squid"
            | "dolphin"
            | "turtle"
            | "axolotl"
            | "goat"
            | "frog"
            | "tadpole"
            | "allay"
            | "camel"
            | "sniffer"
            | "armadillo"
            | "bat"
            | "parrot"
            | "panda"
            | "polar_bear"
            | "cod"
            | "salmon"
            | "pufferfish"
            | "tropical_fish"
            | "strider" => Self::Passive,
            "item" | "experience_orb" => Self::Item,
            "arrow"
            | "spectral_arrow"
            | "trident"
            | "snowball"
            | "egg"
            | "ender_pearl"
            | "potion"
            | "experience_bottle"
            | "fireball"
            | "small_fireball"
            | "dragon_fireball"
            | "wither_skull"
            | "shulker_bullet"
            | "llama_spit"
            | "firework_rocket"
            | "fishing_bobber"
            | "wind_charge" => Self::Projectile,
            "boat"
            | "chest_boat"
            | "minecart"
            | "chest_minecart"
            | "furnace_minecart"
            | "hopper_minecart"
            | "tnt_minecart"
            | "command_block_minecart"
            | "spawner_minecart" => Self::Vehicle,
            _ => Self::Other,
        }
    }
}

/// Strips a leading `"minecraft:"` namespace prefix if present.
#[inline]
pub fn strip_mc_namespace(id: &str) -> &str {
    id.strip_prefix("minecraft:").unwrap_or(id)
}

/// One live entity tracked in `EntityMirror`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackedEntity {
    pub entity_id: i32,
    pub entity_type: String,
    pub category: EntityCategory,
    /// World feet-center position `[x, y, z]`.
    pub pos: [f32; 3],
    /// World velocity `[vx, vy, vz]` in blocks/tick.
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub health: f32,
    /// Horizontal bounding box extent along X and Z.
    pub width: f32,
    /// Vertical bounding box extent above `pos[1]`.
    pub height: f32,
    pub held_item: String,
    pub last_seen_tick: u64,
}

impl TrackedEntity {
    /// Builds a `TrackedEntity` from a protobuf `EntityState`.
    pub fn from_proto(state: &v1::EntityState, server_tick: u64) -> Self {
        let width = sanitize_extent(state.width, DEFAULT_ENTITY_WIDTH);
        let height = sanitize_extent(state.height, DEFAULT_ENTITY_HEIGHT);
        Self {
            entity_id: state.entity_id,
            category: EntityCategory::from_entity_type(&state.entity_type),
            entity_type: state.entity_type.clone(),
            pos: [state.x as f32, state.y as f32, state.z as f32],
            vel: [state.vx as f32, state.vy as f32, state.vz as f32],
            yaw: state.yaw,
            pitch: state.pitch,
            health: state.health,
            width,
            height,
            held_item: state.held_item.clone(),
            last_seen_tick: server_tick,
        }
    }

    /// Updates an existing `TrackedEntity` in place from a protobuf `EntityState`,
    /// avoiding string reallocations when `entity_type` / `held_item` are unchanged.
    pub fn update_from_proto(&mut self, state: &v1::EntityState, server_tick: u64) {
        if self.entity_type != state.entity_type {
            self.entity_type.clear();
            self.entity_type.push_str(&state.entity_type);
            self.category = EntityCategory::from_entity_type(&self.entity_type);
        }
        if self.held_item != state.held_item {
            self.held_item.clear();
            self.held_item.push_str(&state.held_item);
        }
        self.pos = [state.x as f32, state.y as f32, state.z as f32];
        self.vel = [state.vx as f32, state.vy as f32, state.vz as f32];
        self.yaw = state.yaw;
        self.pitch = state.pitch;
        self.health = state.health;
        self.width = sanitize_extent(state.width, DEFAULT_ENTITY_WIDTH);
        self.height = sanitize_extent(state.height, DEFAULT_ENTITY_HEIGHT);
        self.last_seen_tick = server_tick;
    }

    /// World-space center of the entity's AABB.
    #[inline(always)]
    pub fn center(&self) -> [f32; 3] {
        [self.pos[0], self.pos[1] + 0.5 * self.height, self.pos[2]]
    }

    /// World-space upper-body / head LOS target (`y + 0.85 * height`).
    #[inline(always)]
    pub fn head_target(&self) -> [f32; 3] {
        [self.pos[0], self.pos[1] + 0.85 * self.height, self.pos[2]]
    }

    /// Half-diagonal radius of the entity's AABB around `center()`.
    #[inline(always)]
    pub fn bounding_sphere_radius(&self) -> f32 {
        0.5 * (2.0 * self.width * self.width + self.height * self.height).sqrt()
    }

    /// Returns `entity_type` without a leading `"minecraft:"` prefix.
    #[inline(always)]
    pub fn short_name(&self) -> &str {
        strip_mc_namespace(&self.entity_type)
    }
}

#[inline(always)]
fn sanitize_extent(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

#[derive(Clone, Debug, Default)]
struct DimensionEntities {
    entities: Vec<TrackedEntity>,
    index_by_id: HashMap<i32, usize>,
}

impl DimensionEntities {
    fn upsert(&mut self, entity: TrackedEntity) {
        if let Some(&idx) = self.index_by_id.get(&entity.entity_id) {
            self.entities[idx] = entity;
        } else {
            let idx = self.entities.len();
            self.index_by_id.insert(entity.entity_id, idx);
            self.entities.push(entity);
        }
    }

    fn upsert_proto(&mut self, state: &v1::EntityState, server_tick: u64) {
        if let Some(&idx) = self.index_by_id.get(&state.entity_id) {
            self.entities[idx].update_from_proto(state, server_tick);
        } else {
            let idx = self.entities.len();
            self.index_by_id.insert(state.entity_id, idx);
            self.entities
                .push(TrackedEntity::from_proto(state, server_tick));
        }
    }

    fn remove(&mut self, entity_id: i32) -> bool {
        let Some(idx) = self.index_by_id.remove(&entity_id) else {
            return false;
        };
        let last_idx = self.entities.len() - 1;
        self.entities.swap_remove(idx);
        if idx < last_idx {
            let moved_id = self.entities[idx].entity_id;
            self.index_by_id.insert(moved_id, idx);
        }
        true
    }
}

/// Shared multi-dimension entity mirror backed by dense per-dimension `Vec<TrackedEntity>`.
///
/// Updates use O(1) swap-remove on despawn, while per-bot vision scans iterate a
/// contiguous `&[TrackedEntity]` slice with zero `HashMap` lookups.
#[derive(Clone, Debug, Default)]
pub struct EntityMirror {
    dims: HashMap<String, DimensionEntities>,
}

impl EntityMirror {
    pub fn new() -> Self {
        Self::default()
    }

    /// Applies one `EntitySnapshotBatch` from `litmus-server`.
    pub fn ingest_batch(&mut self, batch: &v1::EntitySnapshotBatch) {
        let dim = self.dims.entry(batch.dimension.clone()).or_default();
        for &removed_id in &batch.removed_entity_ids {
            dim.remove(removed_id);
        }
        for state in &batch.entities {
            dim.upsert_proto(state, batch.server_tick);
        }
    }

    /// Inserts or replaces a single `TrackedEntity` in `dimension`.
    pub fn upsert(&mut self, dimension: &str, entity: TrackedEntity) {
        if let Some(dim) = self.dims.get_mut(dimension) {
            dim.upsert(entity);
        } else {
            let mut dim = DimensionEntities::default();
            dim.upsert(entity);
            self.dims.insert(dimension.to_string(), dim);
        }
    }

    /// Removes `entity_id` from `dimension`. Returns `true` if it was present.
    pub fn remove(&mut self, dimension: &str, entity_id: i32) -> bool {
        self.dims
            .get_mut(dimension)
            .is_some_and(|dim| dim.remove(entity_id))
    }

    /// Returns the contiguous slice of tracked entities in `dimension`.
    #[inline]
    pub fn entities_in(&self, dimension: &str) -> &[TrackedEntity] {
        self.dims
            .get(dimension)
            .map_or(&[], |dim| dim.entities.as_slice())
    }

    /// Looks up one entity by ID in `dimension`.
    #[inline]
    pub fn get(&self, dimension: &str, entity_id: i32) -> Option<&TrackedEntity> {
        let dim = self.dims.get(dimension)?;
        let &idx = dim.index_by_id.get(&entity_id)?;
        dim.entities.get(idx)
    }

    /// Total number of tracked entities across all dimensions.
    pub fn entity_count(&self) -> usize {
        self.dims.values().map(|d| d.entities.len()).sum()
    }

    /// Number of tracked entities in `dimension`.
    pub fn entity_count_in(&self, dimension: &str) -> usize {
        self.dims.get(dimension).map_or(0, |d| d.entities.len())
    }

    /// Drops all tracked entities for `dimension`.
    pub fn remove_dimension(&mut self, dimension: &str) {
        self.dims.remove(dimension);
    }

    /// Clears all tracked entities in all dimensions.
    pub fn clear(&mut self) {
        self.dims.clear();
    }
}

/// Line-of-sight occlusion strategy used by `scan_entities`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LosStrategy {
    /// Casts a single DDA ray from camera eye to entity AABB center.
    CenterOnly,
    /// Casts a DDA ray to entity center; if occluded and `height >= 0.6`,
    /// casts one fallback ray to the upper body/head (`y + 0.85 * height`).
    #[default]
    CenterThenHead,
}

/// Configuration for one `scan_entities` pass.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EntityVisionParams {
    pub fov_x_deg: f32,
    pub fov_y_deg: f32,
    pub max_dist: f32,
    pub self_entity_id: Option<i32>,
    pub occluder_mask: SemanticFlags,
    pub los_strategy: LosStrategy,
}

impl Default for EntityVisionParams {
    fn default() -> Self {
        Self {
            fov_x_deg: DEFAULT_FOV_X_DEG,
            fov_y_deg: DEFAULT_FOV_Y_DEG,
            max_dist: 64.0,
            self_entity_id: None,
            occluder_mask: SemanticFlags::SOLID,
            los_strategy: LosStrategy::CenterThenHead,
        }
    }
}

/// One entity verified visible in a bot's camera frustum and line-of-sight.
#[derive(Clone, Debug, PartialEq)]
pub struct VisibleEntity {
    pub entity_id: i32,
    pub entity_type: String,
    pub category: EntityCategory,
    /// World feet-center position `[x, y, z]`.
    pub pos: [f32; 3],
    /// World velocity `[vx, vy, vz]` in blocks/tick.
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub health: f32,
    pub width: f32,
    pub height: f32,
    pub held_item: String,
    /// Euclidean distance from camera eye to entity AABB center.
    pub distance: f32,
    /// Depth along camera forward axis (`dot(center - origin, forward)`).
    pub cam_depth: f32,
    /// Projected center in normalized screen coordinates (`(0, 0)` = top-left, `(1, 1)` = bottom-right).
    pub screen_pos: [f32; 2],
    /// Clamped 2D projected AABB `[min_x, min_y, max_x, max_y]` in `[0, 1]`.
    pub screen_bbox: [f32; 4],
}

impl VisibleEntity {
    /// Returns `entity_type` without a leading `"minecraft:"` prefix.
    #[inline(always)]
    pub fn short_name(&self) -> &str {
        strip_mc_namespace(&self.entity_type)
    }
}

/// Scans `entities` for visibility from `origin` / `basis`, writing visible entities
/// sorted nearest-first into `out` (reusing `out`'s allocation).
pub fn scan_entities(
    entities: &[TrackedEntity],
    grid: &LocalChunkGrid<'_>,
    origin: [f32; 3],
    basis: &CameraBasis,
    params: &EntityVisionParams,
    out: &mut Vec<VisibleEntity>,
) {
    out.clear();

    if !params.max_dist.is_finite()
        || params.max_dist <= 0.0
        || !params.fov_x_deg.is_finite()
        || !params.fov_y_deg.is_finite()
        || params.fov_x_deg <= 0.0
        || params.fov_x_deg >= 180.0
        || params.fov_y_deg <= 0.0
        || params.fov_y_deg >= 180.0
        || !origin[0].is_finite()
        || !origin[1].is_finite()
        || !origin[2].is_finite()
    {
        return;
    }

    let max_dist_sq = params.max_dist * params.max_dist;
    let tan_half_x = (params.fov_x_deg.to_radians() * 0.5).tan();
    let tan_half_y = (params.fov_y_deg.to_radians() * 0.5).tan();
    let inv_tan_x = tan_half_x.recip();
    let inv_tan_y = tan_half_y.recip();
    let sec_x = (1.0 + tan_half_x * tan_half_x).sqrt();
    let sec_y = (1.0 + tan_half_y * tan_half_y).sqrt();

    for entity in entities {
        if params.self_entity_id == Some(entity.entity_id) {
            continue;
        }
        if !entity.pos[0].is_finite() || !entity.pos[1].is_finite() || !entity.pos[2].is_finite() {
            continue;
        }

        let center = entity.center();
        let radius = entity.bounding_sphere_radius();
        let rel = [
            center[0] - origin[0],
            center[1] - origin[1],
            center[2] - origin[2],
        ];
        let dist_sq = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
        if dist_sq > max_dist_sq {
            continue;
        }
        let distance = dist_sq.sqrt();

        let cam_z = dot3(rel, basis.forward);
        if cam_z + radius <= NEAR_PLANE_EPS {
            continue;
        }

        let cam_x = dot3(rel, basis.right);
        let cam_y = dot3(rel, basis.up);

        // Conservative frustum cull using AABB bounding sphere.
        if cam_x.abs() > cam_z.max(0.0) * tan_half_x + radius * sec_x {
            continue;
        }
        if cam_y.abs() > cam_z.max(0.0) * tan_half_y + radius * sec_y {
            continue;
        }

        let Some(screen_bbox) =
            project_aabb(entity, origin, basis, inv_tan_x, inv_tan_y)
        else {
            continue;
        };

        // Line-of-sight occlusion check against the frame's LocalChunkGrid.
        let half_w = 0.5 * entity.width;
        let visible = has_clear_los(grid, origin, center, half_w, params.occluder_mask)
            || (params.los_strategy == LosStrategy::CenterThenHead
                && entity.height >= HEAD_LOS_MIN_HEIGHT
                && has_clear_los(
                    grid,
                    origin,
                    entity.head_target(),
                    half_w,
                    params.occluder_mask,
                ));
        if !visible {
            continue;
        }

        let proj_z = cam_z.max(NEAR_PLANE_EPS);
        let u = (cam_x / proj_z) * inv_tan_x;
        let v = (cam_y / proj_z) * inv_tan_y;
        let screen_pos = [0.5 * (u + 1.0), 0.5 * (1.0 - v)];

        out.push(VisibleEntity {
            entity_id: entity.entity_id,
            entity_type: entity.entity_type.clone(),
            category: entity.category,
            pos: entity.pos,
            vel: entity.vel,
            yaw: entity.yaw,
            pitch: entity.pitch,
            health: entity.health,
            width: entity.width,
            height: entity.height,
            held_item: entity.held_item.clone(),
            distance,
            cam_depth: cam_z,
            screen_pos,
            screen_bbox,
        });
    }

    out.sort_by(|a, b| a.distance.total_cmp(&b.distance));
}

#[inline(always)]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn has_clear_los(
    grid: &LocalChunkGrid<'_>,
    origin: [f32; 3],
    target: [f32; 3],
    half_width: f32,
    occluder_mask: SemanticFlags,
) -> bool {
    let dx = target[0] - origin[0];
    let dy = target[1] - origin[1];
    let dz = target[2] - origin[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if !dist.is_finite() || dist <= NEAR_PLANE_EPS {
        return true;
    }
    let los_dist = (dist - half_width).max(0.0);
    if los_dist <= NEAR_PLANE_EPS {
        return true;
    }
    let inv_dist = dist.recip();
    let dir = [dx * inv_dist, dy * inv_dist, dz * inv_dist];
    !cast_ray(grid, origin, dir, los_dist, occluder_mask).hit
}

fn project_aabb(
    entity: &TrackedEntity,
    origin: [f32; 3],
    basis: &CameraBasis,
    inv_tan_x: f32,
    inv_tan_y: f32,
) -> Option<[f32; 4]> {
    let hw = 0.5 * entity.width;
    let xs = [entity.pos[0] - hw, entity.pos[0] + hw];
    let ys = [entity.pos[1], entity.pos[1] + entity.height];
    let zs = [entity.pos[2] - hw, entity.pos[2] + hw];

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any_in_front = false;

    for &wx in &xs {
        for &wy in &ys {
            for &wz in &zs {
                let rel = [wx - origin[0], wy - origin[1], wz - origin[2]];
                let cz = dot3(rel, basis.forward);
                if cz > NEAR_PLANE_EPS {
                    any_in_front = true;
                }
                let proj_z = cz.max(NEAR_PLANE_EPS);
                let cx = dot3(rel, basis.right);
                let cy = dot3(rel, basis.up);

                let sx = 0.5 * ((cx / proj_z) * inv_tan_x + 1.0);
                let sy = 0.5 * (1.0 - (cy / proj_z) * inv_tan_y);

                min_x = min_x.min(sx);
                max_x = max_x.max(sx);
                min_y = min_y.min(sy);
                max_y = max_y.max(sy);
            }
        }
    }

    if !any_in_front {
        return None;
    }

    let c_min_x = min_x.clamp(0.0, 1.0);
    let c_min_y = min_y.clamp(0.0, 1.0);
    let c_max_x = max_x.clamp(0.0, 1.0);
    let c_max_y = max_y.clamp(0.0, 1.0);

    if c_max_x <= c_min_x || c_max_y <= c_min_y {
        return None;
    }

    Some([c_min_x, c_min_y, c_max_x, c_max_y])
}
