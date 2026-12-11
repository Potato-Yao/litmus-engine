pub mod camera;
pub mod chunk;
pub mod dda;
pub mod entity;
pub mod fog;
pub mod palette;
pub mod shm;
pub mod world;

pub use camera::{
    CameraBasis, DEFAULT_FOV_X_DEG, DEFAULT_FOV_Y_DEG, DEFAULT_RETINA_HEIGHT,
    DEFAULT_RETINA_WIDTH, RetinaTable, WorldRayBuffer,
};
pub use chunk::{
    LIGHT_PLANE_BYTES, MASK_PLANE_BYTES, SECTION_SIDE, SECTION_VOLUME, STATE_ID_PLANE_BYTES,
    SectionKey, SemanticFlags, local_index, unpack_nibble,
};
pub use dda::{
    BlockFace, HitGrid, LOCAL_GRID_CELLS, LOCAL_GRID_RADIUS, LOCAL_GRID_SIDE, LocalChunkGrid,
    NoopVisitor, RayHit, RayVisitor, cast_ray, cast_ray_with_visitor, scan_retina,
    scan_retina_with_visitor,
};
pub use entity::{
    DEFAULT_ENTITY_HEIGHT, DEFAULT_ENTITY_WIDTH, EntityCategory, EntityMirror, EntityVisionParams,
    LosStrategy, NEAR_PLANE_EPS, TrackedEntity, VisibleEntity, scan_entities, strip_mc_namespace,
};
pub use fog::{FOG_RING_SECTIONS, FOG_SLOT_COUNT, FogOfWar, FogRayVisitor, FogSection};
pub use palette::{NavCell, NavPalette, classify_block, classify_from_flags};
pub use shm::{
    FLAG_EMPTY, FLAG_HAS_LIGHT, FLAG_UNMAPPED, HEADER_SIZE, META_STRIDE, SHM_MAGIC, SHM_VERSION,
    SLOT_STRIDE, SectionMapping, ShmArena, ShmArenaDescriptor, ShmError, ShmSectionRef,
    ShmSectionView, SlotMeta,
};
pub use world::{
    ChunkColumn, IngestFailure, IngestOutcome, IngestReport, SectionSlot, WorldMirror,
};
