pub mod chunk;
pub mod shm;
pub mod world;

pub use chunk::{
    LIGHT_PLANE_BYTES, MASK_PLANE_BYTES, SECTION_SIDE, SECTION_VOLUME, STATE_ID_PLANE_BYTES,
    SectionKey, SemanticFlags, local_index, unpack_nibble,
};
pub use shm::{
    FLAG_EMPTY, FLAG_HAS_LIGHT, FLAG_UNMAPPED, HEADER_SIZE, META_STRIDE, SHM_MAGIC, SHM_VERSION,
    SLOT_STRIDE, SectionMapping, ShmArena, ShmArenaDescriptor, ShmError, ShmSectionRef,
    ShmSectionView, SlotMeta,
};
pub use world::{
    ChunkColumn, IngestFailure, IngestOutcome, IngestReport, SectionSlot, WorldMirror,
};
