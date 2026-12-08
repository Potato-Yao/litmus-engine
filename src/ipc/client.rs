//! Synchronous Unix domain socket (UDS) client for `litmus-server`.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, BufReader, BufWriter};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use prost::Message;

use crate::ipc::frame::{Frame, FrameError, MessageType, PROTOCOL_VERSION, read_frame, write_frame};
use crate::ipc::proto::v1;

/// Returns the Minecraft player eye height offset above feet Y (`BotTickState.y`).
#[inline]
pub fn bot_eye_height(pose: &str, is_sneaking: bool) -> f32 {
    if is_sneaking || pose.eq_ignore_ascii_case("CROUCHING") {
        1.27
    } else if pose.eq_ignore_ascii_case("SWIMMING") || pose.eq_ignore_ascii_case("FALL_FLYING") {
        0.40
    } else if pose.eq_ignore_ascii_case("SLEEPING") {
        0.20
    } else {
        1.62
    }
}

/// Errors produced by `LitmusClient`.
#[derive(Debug)]
pub enum ClientError {
    Io(io::Error),
    Frame(FrameError),
    Decode(prost::DecodeError),
    ServerError { code: u32, message: String },
    UnexpectedResponse { expected: MessageType, actual: MessageType },
    ServerShutdown(String),
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "UDS I/O error: {err}"),
            Self::Frame(err) => write!(f, "{err}"),
            Self::Decode(err) => write!(f, "protobuf decode error: {err}"),
            Self::ServerError { code, message } => {
                write!(f, "server error {code}: {message}")
            }
            Self::UnexpectedResponse { expected, actual } => {
                write!(f, "unexpected response type: expected {expected:?}, got {actual:?}")
            }
            Self::ServerShutdown(reason) => write!(f, "server shutting down: {reason}"),
        }
    }
}

impl std::error::Error for ClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Frame(err) => Some(err),
            Self::Decode(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ClientError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<FrameError> for ClientError {
    fn from(err: FrameError) -> Self {
        Self::Frame(err)
    }
}

impl From<prost::DecodeError> for ClientError {
    fn from(err: prost::DecodeError) -> Self {
        Self::Decode(err)
    }
}

/// Blocking UDS client speaking the `litmus-server` v1 binary protocol.
pub struct LitmusClient {
    reader: BufReader<UnixStream>,
    writer: BufWriter<UnixStream>,
    next_seq: u32,
    pending_pushes: VecDeque<Frame>,
}

impl LitmusClient {
    /// Connects to `socket_path` and completes the `AUTH_REQ` / `AUTH_OK` handshake.
    pub fn connect_and_auth(
        socket_path: impl AsRef<Path>,
        token: &str,
        client_name: &str,
        supports_shm: bool,
    ) -> Result<(Self, v1::AuthResponse), ClientError> {
        let stream = UnixStream::connect(socket_path)?;
        let reader_stream = stream.try_clone()?;
        let mut client = Self {
            reader: BufReader::new(reader_stream),
            writer: BufWriter::new(stream),
            next_seq: 1,
            pending_pushes: VecDeque::new(),
        };

        let req = v1::AuthRequest {
            protocol_version: PROTOCOL_VERSION as u32,
            token: token.to_string(),
            supports_lz4: false,
            client_name: client_name.to_string(),
            supports_shm,
        };
        let resp_frame = client.rpc(MessageType::AuthReq, MessageType::AuthOk, &req)?;
        let auth = v1::AuthResponse::decode(resp_frame.payload.as_slice())?;
        Ok((client, auth))
    }

    /// Queries all currently spawned bots via `BOT_LIST`.
    pub fn list_bots(&mut self) -> Result<Vec<v1::BotSummary>, ClientError> {
        let req = v1::BotListRequest {};
        let resp = self.rpc(MessageType::BotList, MessageType::BotList, &req)?;
        let decoded = v1::BotListResponse::decode(resp.payload.as_slice())?;
        Ok(decoded.bots)
    }

    /// Subscribes to observations for a bot via `SET_OBS_PROFILE`.
    pub fn set_observation_profile(
        &mut self,
        profile: v1::ObservationProfile,
    ) -> Result<v1::SetObservationProfileResponse, ClientError> {
        let req = v1::SetObservationProfileRequest {
            profile: Some(profile),
        };
        let resp = self.rpc(MessageType::SetObsProfile, MessageType::SetObsProfile, &req)?;
        Ok(v1::SetObservationProfileResponse::decode(
            resp.payload.as_slice(),
        )?)
    }

    /// Sends a fire-and-forget `BOT_ACTION_FRAME` control message to `litmus-server`.
    pub fn send_action_frame(&mut self, action: &v1::BotActionFrame) -> Result<(), ClientError> {
        let seq_id = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let frame = Frame::request(MessageType::BotActionFrame, seq_id, action.encode_to_vec());
        write_frame(&mut self.writer, &frame)?;
        Ok(())
    }

    /// Configures a read timeout on the underlying UDS socket (useful for responsive interactive loops).
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.reader.get_ref().set_read_timeout(timeout)
    }

    /// Returns the next frame from the server (draining any push frames buffered during RPCs first).
    pub fn next_frame(&mut self) -> Result<Frame, ClientError> {
        if let Some(frame) = self.pending_pushes.pop_front() {
            return Ok(frame);
        }
        Ok(read_frame(&mut self.reader)?)
    }

    fn rpc<M: Message>(
        &mut self,
        req_type: MessageType,
        expected_resp: MessageType,
        msg: &M,
    ) -> Result<Frame, ClientError> {
        let seq_id = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);

        let frame = Frame::request(req_type, seq_id, msg.encode_to_vec());
        write_frame(&mut self.writer, &frame)?;

        loop {
            let incoming = read_frame(&mut self.reader)?;
            if incoming.msg_type == MessageType::ServerShutdown {
                let reason = v1::ServerShutdown::decode(incoming.payload.as_slice())
                    .map(|s| s.reason)
                    .unwrap_or_else(|_| "server shutdown".to_string());
                return Err(ClientError::ServerShutdown(reason));
            }
            if incoming.is_response() && incoming.seq_id == seq_id {
                if incoming.is_error() || incoming.msg_type == MessageType::Error {
                    let err = v1::ErrorPayload::decode(incoming.payload.as_slice())?;
                    return Err(ClientError::ServerError {
                        code: err.code,
                        message: err.message,
                    });
                }
                if incoming.msg_type != expected_resp {
                    return Err(ClientError::UnexpectedResponse {
                        expected: expected_resp,
                        actual: incoming.msg_type,
                    });
                }
                return Ok(incoming);
            }
            self.pending_pushes.push_back(incoming);
        }
    }
}
