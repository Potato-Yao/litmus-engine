use std::os::unix::net::UnixListener;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use prost::Message;

use litmus_engine::control::{
    BotActionBuilder, HeldAction, LookCommand, MovementInput, look_angles_to,
};
use litmus_engine::ipc::proto::v1;
use litmus_engine::ipc::{Frame, LitmusClient, MessageType, read_frame, write_frame};
use litmus_engine::vision::CameraBasis;

#[test]
fn look_angles_to_matches_camera_basis_and_handles_degenerate_inputs() {
    let cases = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0f32, 0.0, 1.0]), // +Z (South, yaw=0)
        ([0.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),  // -X (West, yaw=90)
        ([0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 1.0, 0.0]),    // +Y (Up, pitch=-90)
        ([0.0, 0.0, 0.0], [0.0, -5.0, 0.0], [0.0, -1.0, 0.0]),  // -Y (Down, pitch=+90)
        ([1.0, 64.0, -2.0], [4.0, 67.0, 2.0], {
            let d = [3.0f32, 3.0, 4.0];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            [d[0] / len, d[1] / len, d[2] / len]
        }),
    ];

    for (eye, target, expected_dir) in cases {
        let (yaw, pitch) = look_angles_to(eye, target).expect("valid look angles");
        let basis = CameraBasis::from_mc_degrees(yaw, pitch);
        for axis in 0..3 {
            assert!(
                (basis.forward[axis] - expected_dir[axis]).abs() < 1e-4,
                "axis {axis}: got {:?}, expected {:?} (yaw={yaw}, pitch={pitch})",
                basis.forward,
                expected_dir
            );
        }
    }

    assert_eq!(look_angles_to([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), None);
    assert_eq!(look_angles_to([f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]), None);
    assert_eq!(
        look_angles_to([0.0, 0.0, 0.0], [f64::INFINITY, 0.0, 0.0]),
        None
    );
}

#[test]
fn builder_clamps_movement_look_held_actions_and_hotbar_slot() {
    let empty = BotActionBuilder::new(3);
    assert!(empty.is_empty());
    assert_eq!(empty.bot_id(), 3);

    let frame = BotActionBuilder::new(3)
        .movement(MovementInput {
            forward: 2.5,
            strafe: -9.0,
            sneak: true,
            sprint: false,
            jump: true,
        })
        .look_at_angles(45.0, 120.0)
        .attack(HeldAction::Interval(0))
        .use_item(HeldAction::Continuous)
        .select_hotbar_slot(99)
        .build();

    assert_eq!(frame.bot_id, 3);
    assert!(frame.has_movement);
    assert_eq!(frame.forward, 1.0);
    assert_eq!(frame.strafe, -1.0);
    assert!(frame.sneak);
    assert!(!frame.sprint);
    assert!(frame.jump);

    assert!(frame.has_look);
    assert!(!frame.look_relative);
    assert_eq!(frame.yaw, 45.0);
    assert_eq!(frame.pitch, 90.0);

    assert_eq!(
        frame.attack_mode,
        v1::HeldActionMode::HeldActionInterval as i32
    );
    assert_eq!(frame.attack_interval, 1);
    assert_eq!(
        frame.use_mode,
        v1::HeldActionMode::HeldActionContinuous as i32
    );
    assert_eq!(frame.use_interval, 0);

    assert_eq!(frame.discrete_actions.len(), 1);
    assert_eq!(
        frame.discrete_actions[0].action,
        Some(v1::discrete_action::Action::SelectHotbarSlot(
            v1::SelectHotbarSlot { slot: 8 }
        ))
    );

    // Non-finite movement and zero-distance look_at_point stay safe
    let safe = BotActionBuilder::new(3)
        .movement(MovementInput {
            forward: f32::NAN,
            strafe: f32::INFINITY,
            ..Default::default()
        })
        .look_at_point([5.0, 64.0, 5.0], [5.0, 64.0, 5.0])
        .build();
    assert_eq!(safe.forward, 0.0);
    assert_eq!(safe.strafe, 0.0);
    assert!(!safe.has_look);
}

#[test]
fn builder_encodes_all_discrete_actions_and_held_modes() {
    let builder = BotActionBuilder::new(5)
        .stop_movement()
        .look(LookCommand::Relative {
            dyaw: -12.5,
            dpitch: 4.0,
        })
        .attack(HeldAction::Stop)
        .use_item(HeldAction::Once)
        .select_hotbar_slot(2)
        .drop_item(true)
        .swap_hands()
        .mount(true)
        .dismount()
        .click_container_slot(4, 12, 0, v1::ContainerClickType::ClickQuickMove)
        .close_container()
        .send_chat("hello world")
        .run_command("time set day")
        .respawn()
        .stop_all();

    assert!(!builder.is_empty());
    let from_ref = v1::BotActionFrame::from(&builder);
    let frame = builder.build();
    assert_eq!(from_ref, frame);

    assert!(frame.has_movement);
    assert_eq!(frame.forward, 0.0);
    assert_eq!(frame.strafe, 0.0);
    assert!(frame.has_look);
    assert!(frame.look_relative);
    assert_eq!(frame.yaw, -12.5);
    assert_eq!(frame.pitch, 4.0);
    assert_eq!(frame.attack_mode, v1::HeldActionMode::HeldActionNone as i32);
    assert_eq!(frame.use_mode, v1::HeldActionMode::HeldActionOnce as i32);

    assert_eq!(frame.discrete_actions.len(), 11);
    let actions: Vec<_> = frame
        .discrete_actions
        .iter()
        .map(|d| d.action.as_ref().expect("discrete action set"))
        .collect();

    assert!(matches!(
        actions[0],
        v1::discrete_action::Action::SelectHotbarSlot(v1::SelectHotbarSlot { slot: 2 })
    ));
    assert!(matches!(
        actions[1],
        v1::discrete_action::Action::DropItem(v1::DropItem { all_stack: true })
    ));
    assert!(matches!(
        actions[2],
        v1::discrete_action::Action::SwapHands(v1::SwapHands {})
    ));
    assert!(matches!(
        actions[3],
        v1::discrete_action::Action::Mount(v1::MountAction { only_riders: true })
    ));
    assert!(matches!(
        actions[4],
        v1::discrete_action::Action::Dismount(v1::DismountAction {})
    ));
    assert!(matches!(
        actions[5],
        v1::discrete_action::Action::ClickContainerSlot(v1::ClickContainerSlot {
            container_id: 4,
            slot: 12,
            button: 0,
            click_type,
        }) if *click_type == v1::ContainerClickType::ClickQuickMove as i32
    ));
    assert!(matches!(
        actions[6],
        v1::discrete_action::Action::CloseContainer(v1::CloseContainer {})
    ));
    assert!(matches!(
        actions[7],
        v1::discrete_action::Action::SendChat(v1::SendChat { text }) if text == "hello world"
    ));
    assert!(matches!(
        actions[8],
        v1::discrete_action::Action::RunCommand(v1::RunCommand { command }) if command == "time set day"
    ));
    assert!(matches!(
        actions[9],
        v1::discrete_action::Action::Respawn(v1::RespawnAction {})
    ));
    assert!(matches!(
        actions[10],
        v1::discrete_action::Action::StopAll(v1::StopAllActions {})
    ));
}

#[test]
fn client_send_action_transmits_built_action_frame_over_uds() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sock_path = std::env::temp_dir().join(format!(
        "litmus_control_test_{}_{}.sock",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).expect("bind uds");

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept client");
        let auth = read_frame(&mut stream).expect("read auth");
        let resp = v1::AuthResponse {
            server_version: "litmus-server/0.1.0".to_string(),
            mc_version: "1.19.4".to_string(),
            tps_target: 20.0,
            dimensions: vec!["minecraft:overworld".to_string()],
            palette_hash: 1,
            shm_arena: None,
        };
        write_frame(
            &mut stream,
            &Frame::response(MessageType::AuthOk, auth.seq_id, resp.encode_to_vec()),
        )
        .expect("write auth ok");

        let act_frame = read_frame(&mut stream).expect("read action");
        assert_eq!(act_frame.msg_type, MessageType::BotActionFrame);
        let decoded = v1::BotActionFrame::decode(act_frame.payload.as_slice()).expect("decode");
        assert_eq!(decoded.bot_id, 11);
        assert!(decoded.has_look);
        assert!(!decoded.look_relative);
        assert!((decoded.yaw - 90.0).abs() < 1e-4);
        assert!((decoded.pitch - 0.0).abs() < 1e-4);
        assert_eq!(
            decoded.attack_mode,
            v1::HeldActionMode::HeldActionInterval as i32
        );
        assert_eq!(decoded.attack_interval, 10);
        assert_eq!(decoded.discrete_actions.len(), 1);
    });

    let (mut client, _) =
        LitmusClient::connect_and_auth(&sock_path, "secret", "control-test", false)
            .expect("connect and auth");

    client
        .send_action(
            BotActionBuilder::new(11)
                .look_at_point([0.0, 65.62, 0.0], [-4.0, 65.62, 0.0])
                .attack(HeldAction::Interval(10))
                .swap_hands(),
        )
        .expect("send action");

    server.join().expect("server thread joined");
    let _ = std::fs::remove_file(&sock_path);
}
