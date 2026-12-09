use std::io::Cursor;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use prost::Message;

use litmus_engine::ipc::proto::v1;
use litmus_engine::ipc::{
    ClientError, FLAG_IS_ERROR, FLAG_IS_RESPONSE, FLAG_LZ4_COMPRESSED, Frame, FrameError,
    HEADER_SIZE, LitmusClient, MessageType, PROTOCOL_VERSION, ServerPush, bot_eye_height,
    read_frame, write_frame,
};
use litmus_engine::vision::{ShmArenaDescriptor, ShmSectionRef};

#[test]
fn frame_codec_matches_12_byte_le_wire_layout_and_validates_errors() {
    let frame = Frame::request(MessageType::AuthReq, 42, vec![1, 2, 3, 4]);
    let mut buf = Vec::new();
    write_frame(&mut buf, &frame).expect("write frame");

    assert_eq!(buf.len(), HEADER_SIZE + 4);
    assert_eq!(&buf[0..4], &4u32.to_le_bytes());
    assert_eq!(&buf[4..6], &0x0001u16.to_le_bytes());
    assert_eq!(buf[6], 0);
    assert_eq!(buf[7], PROTOCOL_VERSION);
    assert_eq!(&buf[8..12], &42u32.to_le_bytes());
    assert_eq!(&buf[12..16], &[1, 2, 3, 4]);

    let decoded = read_frame(&mut Cursor::new(&buf)).expect("read frame");
    assert_eq!(decoded, frame);

    // Bad version
    let mut bad_ver = buf.clone();
    bad_ver[7] = 9;
    assert!(matches!(
        read_frame(&mut Cursor::new(&bad_ver)),
        Err(FrameError::UnsupportedVersion(9))
    ));

    // Unknown msg type
    let mut bad_type = buf.clone();
    bad_type[4..6].copy_from_slice(&0x9999u16.to_le_bytes());
    assert!(matches!(
        read_frame(&mut Cursor::new(&bad_type)),
        Err(FrameError::UnknownMessageType(0x9999))
    ));

    // LZ4 compressed flag rejected when disabled
    let mut compressed = buf.clone();
    compressed[6] = FLAG_LZ4_COMPRESSED;
    assert!(matches!(
        read_frame(&mut Cursor::new(&compressed)),
        Err(FrameError::UnsupportedCompression)
    ));
}

#[test]
fn proto_conversions_and_eye_height_match_minecraft_rules() {
    let info = v1::ShmArenaInfo {
        path: "/dev/shm/litmus.shm".to_string(),
        size_bytes: 269_488_128,
        meta_offset: 4096,
        data_offset: 1_052_672,
        slot_count: 16_384,
        slot_stride: 16_384,
    };
    let desc = ShmArenaDescriptor::from(&info);
    assert_eq!(desc.path, PathBuf::from("/dev/shm/litmus.shm"));
    assert_eq!(desc.slot_count, 16_384);

    let entry = v1::ShmSectionEntry {
        dim_id: 1,
        chunk_x: -3,
        section_y: 4,
        chunk_z: 7,
        slot_index: 12,
        data_offset: 1_101_824,
        data_size: 4096,
        generation: 2,
        flags: 2,
    };
    let sref = ShmSectionRef::from(&entry);
    assert_eq!(sref.dim_id, 1);
    assert_eq!(sref.chunk_x, -3);
    assert_eq!(sref.slot_index, 12);
    assert_eq!(sref.generation, 2);

    assert!((bot_eye_height("STANDING", false) - 1.62).abs() < 1e-5);
    assert!((bot_eye_height("STANDING", true) - 1.27).abs() < 1e-5);
    assert!((bot_eye_height("CROUCHING", false) - 1.27).abs() < 1e-5);
    assert!((bot_eye_height("SWIMMING", false) - 0.40).abs() < 1e-5);
    assert!((bot_eye_height("SLEEPING", false) - 0.20).abs() < 1e-5);
}

#[test]
fn uds_client_handshakes_lists_bots_subscribes_and_buffers_pushes() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sock_path = std::env::temp_dir().join(format!(
        "litmus_ipc_test_{}_{}.sock",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).expect("bind uds");

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept client");

        // 1. AUTH_REQ -> AUTH_OK + interleaved PALETTE_SYNC push
        let req = read_frame(&mut stream).expect("read auth");
        assert_eq!(req.msg_type, MessageType::AuthReq);
        let auth_req = v1::AuthRequest::decode(req.payload.as_slice()).expect("decode auth");
        assert_eq!(auth_req.token, "secret");
        assert!(auth_req.supports_shm);

        let auth_resp = v1::AuthResponse {
            server_version: "litmus-server/0.1.0".to_string(),
            mc_version: "1.19.4".to_string(),
            tps_target: 20.0,
            dimensions: vec!["minecraft:overworld".to_string()],
            palette_hash: 0x1234,
            shm_arena: None,
        };
        write_frame(
            &mut stream,
            &Frame::response(MessageType::AuthOk, req.seq_id, auth_resp.encode_to_vec()),
        )
        .expect("write auth ok");

        // Push PALETTE_SYNC before BOT_LIST reply to verify pending_pushes buffering
        let palette = v1::PaletteSync {
            palette_hash: 0x1234,
            entries: vec![],
        };
        write_frame(
            &mut stream,
            &Frame {
                msg_type: MessageType::PaletteSync,
                flags: 0,
                version: PROTOCOL_VERSION,
                seq_id: 0,
                payload: palette.encode_to_vec(),
            },
        )
        .expect("write palette push");

        // 2. BOT_LIST -> BotListResponse
        let list_req = read_frame(&mut stream).expect("read bot list");
        assert_eq!(list_req.msg_type, MessageType::BotList);
        let list_resp = v1::BotListResponse {
            bots: vec![v1::BotSummary {
                bot_id: 7,
                name: "Steve".to_string(),
                uuid: "0000".to_string(),
                dimension: "minecraft:overworld".to_string(),
                x: 1.5,
                y: 64.0,
                z: -2.5,
                alive: true,
            }],
        };
        write_frame(
            &mut stream,
            &Frame {
                msg_type: MessageType::BotList,
                flags: FLAG_IS_RESPONSE,
                version: PROTOCOL_VERSION,
                seq_id: list_req.seq_id,
                payload: list_resp.encode_to_vec(),
            },
        )
        .expect("write bot list");

        // 3. SET_OBS_PROFILE -> applied=true + BOT_TICK_STATE push
        let obs_req = read_frame(&mut stream).expect("read obs req");
        assert_eq!(obs_req.msg_type, MessageType::SetObsProfile);
        let obs_resp = v1::SetObservationProfileResponse {
            bot_id: 7,
            applied: true,
        };
        write_frame(
            &mut stream,
            &Frame::response(
                MessageType::SetObsProfile,
                obs_req.seq_id,
                obs_resp.encode_to_vec(),
            ),
        )
        .expect("write obs resp");

        let tick_state = v1::BotTickState {
            server_tick: 100,
            bot_id: 7,
            dimension: "minecraft:overworld".to_string(),
            x: 1.5,
            y: 64.0,
            z: -2.5,
            yaw: 90.0,
            pitch: 15.0,
            pose: "STANDING".to_string(),
            ..Default::default()
        };
        write_frame(
            &mut stream,
            &Frame::request(MessageType::BotTickState, 100, tick_state.encode_to_vec()),
        )
        .expect("write tick state");

        // 4. Receive fire-and-forget BOT_ACTION_FRAME
        let act_frame = read_frame(&mut stream).expect("read action frame");
        assert_eq!(act_frame.msg_type, MessageType::BotActionFrame);
        let act = v1::BotActionFrame::decode(act_frame.payload.as_slice()).expect("decode action");
        assert_eq!(act.bot_id, 7);
        assert!(act.has_movement);
        assert_eq!(act.forward, 1.0);
        assert!(act.jump);
    });

    let (mut client, auth) =
        LitmusClient::connect_and_auth(&sock_path, "secret", "test-client", true)
            .expect("connect and auth");
    assert_eq!(auth.mc_version, "1.19.4");

    let bots = client.list_bots().expect("list bots");
    assert_eq!(bots.len(), 1);
    assert_eq!(bots[0].bot_id, 7);
    assert_eq!(bots[0].name, "Steve");

    let obs = client
        .set_observation_profile(v1::ObservationProfile {
            bot_id: 7,
            tick_stride: 1,
            chunk_radius: 4,
            ..Default::default()
        })
        .expect("set obs profile");
    assert!(obs.applied);

    // First next_frame drains the buffered PALETTE_SYNC push, second reads BOT_TICK_STATE
    let f1 = client.next_frame().expect("palette frame");
    assert_eq!(f1.msg_type, MessageType::PaletteSync);
    let f2 = client.next_frame().expect("tick frame");
    assert_eq!(f2.msg_type, MessageType::BotTickState);
    let state = v1::BotTickState::decode(f2.payload.as_slice()).expect("decode state");
    assert_eq!(state.bot_id, 7);
    assert_eq!(state.yaw, 90.0);

    client
        .send_action_frame(&v1::BotActionFrame {
            bot_id: 7,
            has_movement: true,
            forward: 1.0,
            jump: true,
            ..Default::default()
        })
        .expect("send action frame");

    server.join().expect("server thread joined");
    let _ = std::fs::remove_file(&sock_path);
}

#[test]
fn uds_client_supports_spawn_despawn_tick_control_errors_and_typed_pushes() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sock_path = std::env::temp_dir().join(format!(
        "litmus_ipc_rpc_test_{}_{}.sock",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).expect("bind uds");

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept client");

        // 1. AUTH_REQ -> AUTH_OK
        let req = read_frame(&mut stream).expect("read auth");
        assert_eq!(req.msg_type, MessageType::AuthReq);
        let auth_resp = v1::AuthResponse {
            server_version: "litmus-server/0.1.0".to_string(),
            mc_version: "1.19.4".to_string(),
            tps_target: 20.0,
            dimensions: vec!["minecraft:overworld".to_string()],
            palette_hash: 0x5678,
            shm_arena: None,
        };
        write_frame(
            &mut stream,
            &Frame::response(MessageType::AuthOk, req.seq_id, auth_resp.encode_to_vec()),
        )
        .expect("write auth ok");

        // 2. BOT_SPAWN -> BotSpawnResponse (with interleaved BotEventBatch push)
        let spawn_req = read_frame(&mut stream).expect("read spawn");
        assert_eq!(spawn_req.msg_type, MessageType::BotSpawn);
        let decoded_spawn =
            v1::BotSpawnRequest::decode(spawn_req.payload.as_slice()).expect("decode spawn");
        assert_eq!(decoded_spawn.name, "litmus_bot1");
        assert_eq!(decoded_spawn.gamemode, v1::GameMode::Survival as i32);

        let event_batch = v1::BotEventBatch {
            server_tick: 12,
            bot_id: 9,
            events: vec![v1::BotEvent {
                r#type: v1::BotEventType::BotEventDamageTaken as i32,
                source: "zombie".to_string(),
                amount: 3.5,
                success: true,
                ..Default::default()
            }],
        };
        write_frame(
            &mut stream,
            &Frame::request(
                MessageType::BotEventBatch,
                12,
                event_batch.encode_to_vec(),
            ),
        )
        .expect("write event push");

        let spawn_resp = v1::BotSpawnResponse {
            bot_id: 9,
            name: "litmus_bot1".to_string(),
            uuid: "uuid-9".to_string(),
            dimension: "minecraft:overworld".to_string(),
            x: 10.0,
            y: 65.0,
            z: -4.0,
        };
        write_frame(
            &mut stream,
            &Frame::response(
                MessageType::BotSpawn,
                spawn_req.seq_id,
                spawn_resp.encode_to_vec(),
            ),
        )
        .expect("write spawn resp");

        // 3. TICK_CONTROL_REQ -> TickControlResponse
        let tick_req = read_frame(&mut stream).expect("read tick control");
        assert_eq!(tick_req.msg_type, MessageType::TickControlReq);
        let decoded_tick =
            v1::TickControlRequest::decode(tick_req.payload.as_slice()).expect("decode tick");
        assert_eq!(decoded_tick.mode, v1::TickMode::Step as i32);
        assert_eq!(decoded_tick.step_ticks, 5);
        let tick_resp = v1::TickControlResponse {
            frozen: true,
            remaining_steps: 5,
            current_tick: 42,
        };
        write_frame(
            &mut stream,
            &Frame::response(
                MessageType::TickControlResp,
                tick_req.seq_id,
                tick_resp.encode_to_vec(),
            ),
        )
        .expect("write tick resp");

        // 4. BOT_DESPAWN -> BotDespawnResponse
        let despawn_req = read_frame(&mut stream).expect("read despawn");
        assert_eq!(despawn_req.msg_type, MessageType::BotDespawn);
        let decoded_despawn =
            v1::BotDespawnRequest::decode(despawn_req.payload.as_slice()).expect("decode despawn");
        assert_eq!(decoded_despawn.bot_id, 9);
        assert_eq!(decoded_despawn.reason, "test complete");
        let despawn_resp = v1::BotDespawnResponse {
            bot_id: 9,
            removed: true,
        };
        write_frame(
            &mut stream,
            &Frame::response(
                MessageType::BotDespawn,
                despawn_req.seq_id,
                despawn_resp.encode_to_vec(),
            ),
        )
        .expect("write despawn resp");

        // 5. BOT_DESPAWN (missing) -> ErrorPayload response
        let err_req = read_frame(&mut stream).expect("read err req");
        let err_payload = v1::ErrorPayload {
            code: 404,
            message: "unknown bot".to_string(),
        };
        write_frame(
            &mut stream,
            &Frame {
                msg_type: MessageType::Error,
                flags: FLAG_IS_RESPONSE | FLAG_IS_ERROR,
                version: PROTOCOL_VERSION,
                seq_id: err_req.seq_id,
                payload: err_payload.encode_to_vec(),
            },
        )
        .expect("write error resp");

        // 6. Push remaining push types + ServerShutdown
        let delta_batch = v1::BlockDeltaBatch {
            server_tick: 13,
            dimension: "minecraft:overworld".to_string(),
            deltas: vec![v1::BlockDelta {
                x: 1,
                y: 64,
                z: 2,
                state_id: 1,
                semantic_mask: 0x01,
            }],
        };
        write_frame(
            &mut stream,
            &Frame::request(
                MessageType::BlockDeltaBatch,
                13,
                delta_batch.encode_to_vec(),
            ),
        )
        .expect("write delta push");

        let entity_batch = v1::EntitySnapshotBatch {
            server_tick: 13,
            dimension: "minecraft:overworld".to_string(),
            entities: vec![],
            removed_entity_ids: vec![77],
        };
        write_frame(
            &mut stream,
            &Frame::request(
                MessageType::EntitySnapshot,
                13,
                entity_batch.encode_to_vec(),
            ),
        )
        .expect("write entity push");

        let shutdown = v1::ServerShutdown {
            reason: "maintenance".to_string(),
        };
        write_frame(
            &mut stream,
            &Frame::request(MessageType::ServerShutdown, 0, shutdown.encode_to_vec()),
        )
        .expect("write shutdown");
    });

    let (mut client, _) =
        LitmusClient::connect_and_auth(&sock_path, "secret", "test-client", false)
            .expect("connect and auth");

    let spawned = client
        .spawn_bot(v1::BotSpawnRequest {
            name: "litmus_bot1".to_string(),
            dimension: "minecraft:overworld".to_string(),
            x: 10.0,
            y: 65.0,
            z: -4.0,
            gamemode: v1::GameMode::Survival as i32,
            ..Default::default()
        })
        .expect("spawn bot");
    assert_eq!(spawned.bot_id, 9);
    assert_eq!(spawned.name, "litmus_bot1");

    let tick = client
        .control_tick(v1::TickMode::Step, 5)
        .expect("control tick");
    assert!(tick.frozen);
    assert_eq!(tick.remaining_steps, 5);
    assert_eq!(tick.current_tick, 42);

    let despawned = client
        .despawn_bot(9, "test complete")
        .expect("despawn bot");
    assert_eq!(despawned.bot_id, 9);
    assert!(despawned.removed);

    let err = client.despawn_bot(999, "missing").unwrap_err();
    assert!(matches!(
        err,
        ClientError::ServerError { code: 404, ref message } if message == "unknown bot"
    ));

    // Drains buffered BotEventBatch first, then BlockDeltaBatch, EntitySnapshot, ServerShutdown
    match client.next_push().expect("event push") {
        ServerPush::BotEventBatch(batch) => {
            assert_eq!(batch.bot_id, 9);
            assert_eq!(batch.events.len(), 1);
            assert_eq!(batch.events[0].source, "zombie");
        }
        other => panic!("expected BotEventBatch, got {other:?}"),
    }

    match client.next_push().expect("delta push") {
        ServerPush::BlockDeltaBatch(batch) => {
            assert_eq!(batch.deltas.len(), 1);
            assert_eq!(batch.deltas[0].x, 1);
        }
        other => panic!("expected BlockDeltaBatch, got {other:?}"),
    }

    match client.next_push().expect("entity push") {
        ServerPush::EntitySnapshot(batch) => {
            assert_eq!(batch.removed_entity_ids, vec![77]);
        }
        other => panic!("expected EntitySnapshot, got {other:?}"),
    }

    match client.next_push().expect("shutdown push") {
        ServerPush::ServerShutdown(s) => assert_eq!(s.reason, "maintenance"),
        other => panic!("expected ServerShutdown, got {other:?}"),
    }

    // Non-push frame returns UnexpectedPush
    let non_push = Frame::response(MessageType::BotList, 1, vec![]);
    assert!(matches!(
        ServerPush::decode_frame(&non_push),
        Err(ClientError::UnexpectedPush(MessageType::BotList))
    ));

    // Boxed BotTickState push decodes cleanly
    let tick_frame = Frame::request(
        MessageType::BotTickState,
        55,
        v1::BotTickState {
            server_tick: 55,
            bot_id: 9,
            health: 18.5,
            ..Default::default()
        }
        .encode_to_vec(),
    );
    match ServerPush::decode_frame(&tick_frame).expect("decode tick push") {
        ServerPush::BotTickState(state) => {
            assert_eq!(state.bot_id, 9);
            assert_eq!(state.health, 18.5);
        }
        other => panic!("expected BotTickState, got {other:?}"),
    }

    server.join().expect("server thread joined");
    let _ = std::fs::remove_file(&sock_path);
}
