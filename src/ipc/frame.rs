//! 12-byte little-endian binary frame codec matching `dev.litmus.server.core.protocol.Frame`.
//!
//! Wire layout:
//! - `0..4`   `payload_len` (`u32` LE)
//! - `4..6`   `msg_type` (`u16` LE)
//! - `6`      `flags` (`u8`)
//! - `7`      `version` (`u8`, currently `1`)
//! - `8..12`  `seq_id` (`u32` LE)
//! - `12..N`  `payload` (`payload_len` bytes)

use std::fmt;
use std::io::{self, Read, Write};

pub const HEADER_SIZE: usize = 12;
pub const PROTOCOL_VERSION: u8 = 1;
pub const MAX_PAYLOAD_BYTES: usize = 16 * 1024 * 1024; // 16 MiB

pub const FLAG_LZ4_COMPRESSED: u8 = 0x01;
pub const FLAG_IS_RESPONSE: u8 = 0x02;
pub const FLAG_IS_ERROR: u8 = 0x04;

/// Wire opcodes matching `dev.litmus.server.core.protocol.MessageType`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum MessageType {
    AuthReq = 0x0001,
    AuthOk = 0x0002,
    Error = 0x0003,
    ServerShutdown = 0x0004,
    TickControlReq = 0x0005,
    TickControlResp = 0x0006,

    BotSpawn = 0x0010,
    BotDespawn = 0x0011,
    BotList = 0x0012,
    SetObsProfile = 0x0013,

    BotActionFrame = 0x0020,

    BotTickState = 0x0030,
    PaletteSync = 0x0031,
    ChunkSectionData = 0x0032,
    BlockDeltaBatch = 0x0033,
    EntitySnapshot = 0x0034,
    BotEventBatch = 0x0035,
    ShmSectionBatch = 0x0036,
}

impl MessageType {
    pub fn from_code(code: u16) -> Result<Self, FrameError> {
        match code {
            0x0001 => Ok(Self::AuthReq),
            0x0002 => Ok(Self::AuthOk),
            0x0003 => Ok(Self::Error),
            0x0004 => Ok(Self::ServerShutdown),
            0x0005 => Ok(Self::TickControlReq),
            0x0006 => Ok(Self::TickControlResp),
            0x0010 => Ok(Self::BotSpawn),
            0x0011 => Ok(Self::BotDespawn),
            0x0012 => Ok(Self::BotList),
            0x0013 => Ok(Self::SetObsProfile),
            0x0020 => Ok(Self::BotActionFrame),
            0x0030 => Ok(Self::BotTickState),
            0x0031 => Ok(Self::PaletteSync),
            0x0032 => Ok(Self::ChunkSectionData),
            0x0033 => Ok(Self::BlockDeltaBatch),
            0x0034 => Ok(Self::EntitySnapshot),
            0x0035 => Ok(Self::BotEventBatch),
            0x0036 => Ok(Self::ShmSectionBatch),
            other => Err(FrameError::UnknownMessageType(other)),
        }
    }

    #[inline(always)]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// Decoded Litmus IPC binary frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub msg_type: MessageType,
    pub flags: u8,
    pub version: u8,
    pub seq_id: u32,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn request(msg_type: MessageType, seq_id: u32, payload: Vec<u8>) -> Self {
        Self {
            msg_type,
            flags: 0,
            version: PROTOCOL_VERSION,
            seq_id,
            payload,
        }
    }

    pub fn response(msg_type: MessageType, seq_id: u32, payload: Vec<u8>) -> Self {
        Self {
            msg_type,
            flags: FLAG_IS_RESPONSE,
            version: PROTOCOL_VERSION,
            seq_id,
            payload,
        }
    }

    #[inline(always)]
    pub const fn is_compressed(&self) -> bool {
        (self.flags & FLAG_LZ4_COMPRESSED) != 0
    }

    #[inline(always)]
    pub const fn is_response(&self) -> bool {
        (self.flags & FLAG_IS_RESPONSE) != 0
    }

    #[inline(always)]
    pub const fn is_error(&self) -> bool {
        (self.flags & FLAG_IS_ERROR) != 0
    }
}

/// Errors produced while encoding or decoding binary frames.
#[derive(Debug)]
pub enum FrameError {
    Io(io::Error),
    UnsupportedVersion(u8),
    UnknownMessageType(u16),
    PayloadTooLarge(usize),
    UnsupportedCompression,
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "frame I/O error: {err}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported protocol version: {v}"),
            Self::UnknownMessageType(code) => write!(f, "unknown message type: {code:#06x}"),
            Self::PayloadTooLarge(len) => {
                write!(f, "frame payload too large: {len} > {MAX_PAYLOAD_BYTES}")
            }
            Self::UnsupportedCompression => {
                write!(f, "received LZ4-compressed frame, but LZ4 is disabled")
            }
        }
    }
}

impl std::error::Error for FrameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for FrameError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Writes one `Frame` to `writer` using the 12-byte little-endian header.
pub fn write_frame<W: Write>(writer: &mut W, frame: &Frame) -> Result<(), FrameError> {
    if frame.payload.len() > MAX_PAYLOAD_BYTES {
        return Err(FrameError::PayloadTooLarge(frame.payload.len()));
    }
    let mut header = [0u8; HEADER_SIZE];
    header[0..4].copy_from_slice(&(frame.payload.len() as u32).to_le_bytes());
    header[4..6].copy_from_slice(&frame.msg_type.code().to_le_bytes());
    header[6] = frame.flags;
    header[7] = frame.version;
    header[8..12].copy_from_slice(&frame.seq_id.to_le_bytes());

    writer.write_all(&header)?;
    if !frame.payload.is_empty() {
        writer.write_all(&frame.payload)?;
    }
    writer.flush()?;
    Ok(())
}

/// Reads and validates one `Frame` from `reader`.
pub fn read_frame<R: Read>(reader: &mut R) -> Result<Frame, FrameError> {
    let mut header = [0u8; HEADER_SIZE];
    reader.read_exact(&mut header)?;

    let payload_len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let msg_code = u16::from_le_bytes([header[4], header[5]]);
    let flags = header[6];
    let version = header[7];
    let seq_id = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);

    if version != PROTOCOL_VERSION {
        return Err(FrameError::UnsupportedVersion(version));
    }
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(FrameError::PayloadTooLarge(payload_len));
    }
    let msg_type = MessageType::from_code(msg_code)?;
    if (flags & FLAG_LZ4_COMPRESSED) != 0 {
        return Err(FrameError::UnsupportedCompression);
    }

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader.read_exact(&mut payload)?;
    }

    Ok(Frame {
        msg_type,
        flags,
        version,
        seq_id,
        payload,
    })
}
