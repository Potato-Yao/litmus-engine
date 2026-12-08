//! Generated Protobuf types from `litmus/server/v1/server.proto` and conversions
//! to `vision::shm` descriptors.

use std::path::PathBuf;

use crate::vision::{ShmArenaDescriptor, ShmSectionRef};

pub mod v1 {
    include!(concat!(env!("OUT_DIR"), "/litmus.server.v1.rs"));
}

impl From<&v1::ShmArenaInfo> for ShmArenaDescriptor {
    fn from(info: &v1::ShmArenaInfo) -> Self {
        Self {
            path: PathBuf::from(&info.path),
            size_bytes: info.size_bytes,
            meta_offset: info.meta_offset,
            data_offset: info.data_offset,
            slot_count: info.slot_count,
            slot_stride: info.slot_stride,
        }
    }
}

impl From<&v1::ShmSectionEntry> for ShmSectionRef {
    fn from(entry: &v1::ShmSectionEntry) -> Self {
        Self {
            dim_id: entry.dim_id,
            chunk_x: entry.chunk_x,
            section_y: entry.section_y,
            chunk_z: entry.chunk_z,
            slot_index: entry.slot_index,
            data_offset: entry.data_offset,
            data_size: entry.data_size,
            generation: entry.generation,
            flags: entry.flags,
        }
    }
}
