//! Interactive first-person terminal simulator for `litmus-engine`'s 120×60 3D DDA vision.
//!
//! Examples:
//!   # Control a live bot on litmus-server with WASD, Space, Shift/C, Arrows/IJKL
//!   LITMUS_AUTH_TOKEN=test-token cargo run --release --example vision_preview -- \
//!     --socket /path/to/litmus.sock --bot litmus-bot1
//!
//!   # Interactive free-cam in the built-in 3D demo scene
//!   cargo run --release --example vision_preview -- --demo
//!
//!   # Dump a single frame to PPM (non-interactive)
//!   cargo run --release --example vision_preview -- --demo --once --ppm /tmp/demo.ppm

use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{
    self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
    ModifierKeyCode, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    self, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen,
    supports_keyboard_enhancement,
};
use memmap2::MmapMut;

use litmus_engine::control::{BotActionBuilder, HeldAction, MovementInput};
use litmus_engine::ipc::proto::v1;
use litmus_engine::ipc::{ClientError, FrameError, LitmusClient, ServerPush, bot_eye_height};
use litmus_engine::vision::{
    BlockFace, CameraBasis, EntityCategory, EntityMirror, EntityVisionParams, HEADER_SIZE, HitGrid,
    LIGHT_PLANE_BYTES, LocalChunkGrid, MASK_PLANE_BYTES, META_STRIDE, RayHit, RetinaTable,
    SHM_MAGIC, SHM_VERSION, SLOT_STRIDE, STATE_ID_PLANE_BYTES, SectionKey, SemanticFlags, ShmArena,
    ShmArenaDescriptor, ShmSectionRef, TrackedEntity, VisibleEntity, WorldMirror, WorldRayBuffer,
    local_index, scan_entities, scan_retina,
};

const HOLD_DECAY: Duration = Duration::from_millis(220);
const TURN_YAW_DEG: f32 = 5.0;
const TURN_PITCH_DEG: f32 = 4.0;

struct CliArgs {
    socket_path: Option<PathBuf>,
    token: Option<String>,
    bot: Option<String>,
    spawn_name: Option<String>,
    despawn_on_exit: bool,
    radius: u32,
    entity_radius: f32,
    once: bool,
    shm_path: Option<PathBuf>,
    dim_id: u32,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    max_dist: f32,
    ppm_path: Option<PathBuf>,
    scale: usize,
    ascii: bool,
    watch_ms: Option<u64>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            socket_path: None,
            token: None,
            bot: None,
            spawn_name: None,
            despawn_on_exit: false,
            radius: 4,
            entity_radius: 64.0,
            once: false,
            shm_path: None,
            dim_id: 0,
            pos: [0.5, 66.2, 0.5],
            yaw: 0.0,
            pitch: 10.0,
            max_dist: 64.0,
            ppm_path: None,
            scale: 4,
            ascii: false,
            watch_ms: None,
        }
    }
}

fn parse_args() -> Result<CliArgs, String> {
    let mut cfg = CliArgs::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--demo" => {
                cfg.socket_path = None;
                cfg.shm_path = None;
            }
            "--socket" => {
                let p = args.next().ok_or("--socket requires a Unix socket path")?;
                cfg.socket_path = Some(PathBuf::from(p));
            }
            "--token" => {
                let t = args.next().ok_or("--token requires an auth token")?;
                cfg.token = Some(t);
            }
            "--bot" => {
                let b = args
                    .next()
                    .ok_or("--bot requires a bot name or numeric id")?;
                cfg.bot = Some(b);
            }
            "--spawn" => {
                let name = args.next().ok_or("--spawn requires a bot name")?;
                cfg.spawn_name = Some(name);
            }
            "--despawn-on-exit" => cfg.despawn_on_exit = true,
            "--radius" => {
                let v = args.next().ok_or("--radius requires an integer")?;
                cfg.radius = v.parse().map_err(|_| format!("invalid --radius: {v}"))?;
            }
            "--entity-radius" => {
                let v = args.next().ok_or("--entity-radius requires float")?;
                cfg.entity_radius = v
                    .parse()
                    .map_err(|_| format!("invalid --entity-radius: {v}"))?;
            }
            "--once" => cfg.once = true,
            "--shm" => {
                let p = args.next().ok_or("--shm requires a file path")?;
                cfg.shm_path = Some(PathBuf::from(p));
            }
            "--dim" => {
                let v = args.next().ok_or("--dim requires an integer")?;
                cfg.dim_id = v.parse().map_err(|_| format!("invalid --dim: {v}"))?;
            }
            "--pos" => {
                let x: f32 = args
                    .next()
                    .ok_or("--pos requires x y z")?
                    .parse()
                    .map_err(|_| "invalid pos x")?;
                let y: f32 = args
                    .next()
                    .ok_or("--pos requires x y z")?
                    .parse()
                    .map_err(|_| "invalid pos y")?;
                let z: f32 = args
                    .next()
                    .ok_or("--pos requires x y z")?
                    .parse()
                    .map_err(|_| "invalid pos z")?;
                cfg.pos = [x, y, z];
            }
            "--yaw" => {
                let v = args.next().ok_or("--yaw requires degrees")?;
                cfg.yaw = v.parse().map_err(|_| format!("invalid --yaw: {v}"))?;
            }
            "--pitch" => {
                let v = args.next().ok_or("--pitch requires degrees")?;
                cfg.pitch = v.parse().map_err(|_| format!("invalid --pitch: {v}"))?;
            }
            "--max-dist" => {
                let v = args.next().ok_or("--max-dist requires float")?;
                cfg.max_dist = v.parse().map_err(|_| format!("invalid --max-dist: {v}"))?;
            }
            "--ppm" => {
                let p = args.next().ok_or("--ppm requires an output path")?;
                cfg.ppm_path = Some(PathBuf::from(p));
            }
            "--scale" => {
                let v = args.next().ok_or("--scale requires integer")?;
                cfg.scale = v.parse().map_err(|_| format!("invalid --scale: {v}"))?;
                if cfg.scale == 0 {
                    return Err("--scale must be >= 1".to_string());
                }
            }
            "--ascii" => cfg.ascii = true,
            "--watch" => {
                let v = args.next().ok_or("--watch requires interval ms")?;
                cfg.watch_ms = Some(v.parse().map_err(|_| format!("invalid --watch: {v}"))?);
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

fn print_usage() {
    println!(
        "Usage: cargo run --release --example vision_preview -- [OPTIONS]\n\
         \n\
         Interactive controls:\n\
           W/A/S/D           Move forward / left / back / right\n\
           Space             Jump (live bot) / fly up (offline demo)\n\
           Shift / C         Sneak (Shift+WASD, bare Shift on Kitty terminals, or C toggle)\n\
           R                 Toggle sprint\n\
           Arrows / I J K L  Look up / left / down / right\n\
           F / E             Attack / Use once (live bot)\n\
           Z / U             Toggle continuous attack / use (live bot)\n\
           1-9               Select hotbar slot (live bot)\n\
           X                 Swap main-hand and off-hand (live bot)\n\
           G / Shift+G       Drop 1 item / full stack (live bot)\n\
           M / N             Mount / Dismount (live bot)\n\
           V                 Respawn if dead (live bot)\n\
           P / ]             Toggle tick freeze / Step 1 tick (live bot)\n\
           Q / Esc / Ctrl-C  Stop bot and quit\n\
         \n\
         Live bot simulator (UDS + SHM):\n\
           --socket <path>        Connect to litmus-server Unix domain socket\n\
           --token <token>        Auth token (defaults to LITMUS_AUTH_TOKEN env var)\n\
           --bot <name|id>        Bot name (case-insensitive) or numeric bot_id\n\
           --spawn <name>         Spawn a new bot via BOT_SPAWN at --pos/--yaw/--pitch\n\
           --despawn-on-exit      Despawn the bot via BOT_DESPAWN on exit\n\
           --radius <chunks>      Observation chunk radius (default: 4)\n\
           --entity-radius <f32>  Observation entity radius in blocks (default: 64.0)\n\
           --once                 Render one frame and exit (non-interactive)\n\
         \n\
         Offline / raw SHM free-cam:\n\
           --demo                 Built-in 3D demo scene (default)\n\
           --shm <path>           Attach read-only to a raw SHM file without UDS\n\
           --dim <id>             Dimension ID for --shm mode (default: 0)\n\
           --pos <x> <y> <z>      Initial camera eye position (default: 0.5 66.2 0.5)\n\
           --yaw <deg>            Initial Minecraft yaw in degrees (default: 0.0)\n\
           --pitch <deg>          Initial Minecraft pitch in degrees (default: 10.0)\n\
           --watch <ms>           Frame interval in ms for offline mode (default: 50)\n\
         \n\
         Output options:\n\
           --max-dist <f32>       Max ray distance in blocks (default: 64.0)\n\
           --ppm <path>           Write RGB PPM image file (upscaled by --scale)\n\
           --scale <n>            PPM upscale factor (default: 4 -> 480x240)\n\
           --ascii                Render plain ASCII instead of ANSI Truecolor"
    );
}

/// RAII guard for crossterm raw mode, alternate screen, cursor hide, and Kitty key events.
struct TerminalGuard {
    enhanced_keys: bool,
}

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, Hide, Clear(ClearType::All))?;
        let enhanced_keys = supports_keyboard_enhancement().unwrap_or(false);
        if enhanced_keys {
            let _ = execute!(
                stdout,
                PushKeyboardEnhancementFlags(
                    KeyboardEnhancementFlags::REPORT_EVENT_TYPES
                        | KeyboardEnhancementFlags::REPORT_ALL_KEYS_AS_ESCAPE_CODES
                )
            );
        }
        Ok(Self { enhanced_keys })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let mut stdout = io::stdout();
        if self.enhanced_keys {
            let _ = execute!(stdout, PopKeyboardEnhancementFlags);
        }
        let _ = execute!(stdout, Show, LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
    }
}

#[derive(Default)]
struct HoldKey {
    down: bool,
    expires_at: Option<Instant>,
}

impl HoldKey {
    fn on_press(&mut self, now: Instant, use_decay: bool) {
        self.down = true;
        self.expires_at = use_decay.then_some(now + HOLD_DECAY);
    }

    fn on_release(&mut self) {
        self.down = false;
        self.expires_at = None;
    }

    fn is_active(&mut self, now: Instant) -> bool {
        if self.down
            && let Some(exp) = self.expires_at
            && now >= exp
        {
            self.down = false;
            self.expires_at = None;
        }
        self.down
    }
}

#[derive(Default)]
struct SimInput {
    use_decay: bool,
    quit: bool,
    w: HoldKey,
    s: HoldKey,
    a: HoldKey,
    d: HoldKey,
    jump: HoldKey,
    shift: HoldKey,
    sneak_toggle: bool,
    sprint_toggle: bool,
    pending_dyaw: f32,
    pending_dpitch: f32,
    pending_attack: bool,
    pending_use: bool,
    continuous_attack: bool,
    continuous_attack_dirty: bool,
    continuous_use: bool,
    continuous_use_dirty: bool,
    pending_slot: Option<u32>,
    pending_swap_hands: bool,
    pending_drop: Option<bool>,
    pending_mount: bool,
    pending_dismount: bool,
    pending_respawn: bool,
    pending_toggle_freeze: bool,
    pending_step_tick: bool,
}

impl SimInput {
    fn new(enhanced_keys: bool) -> Self {
        Self {
            use_decay: !enhanced_keys,
            ..Default::default()
        }
    }

    fn poll_events(&mut self) -> io::Result<()> {
        let now = Instant::now();
        while event::poll(Duration::from_millis(0))? {
            if let Event::Key(key) = event::read()? {
                self.handle_key(key, now);
            }
        }
        Ok(())
    }

    fn handle_key(&mut self, key: KeyEvent, now: Instant) {
        let is_release = key.kind == KeyEventKind::Release;

        if !is_release
            && ((key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('c' | 'C')))
                || matches!(key.code, KeyCode::Esc | KeyCode::Char('q' | 'Q')))
        {
            self.quit = true;
            return;
        }

        // Shift modifier held along with a movement key (fallback for terminals without bare-Shift events)
        if !is_release && key.modifiers.contains(KeyModifiers::SHIFT) {
            self.shift.on_press(now, true);
        }

        match key.code {
            KeyCode::Char('w' | 'W') => {
                if is_release {
                    self.w.on_release();
                } else {
                    self.w.on_press(now, self.use_decay);
                }
            }
            KeyCode::Char('s' | 'S') => {
                if is_release {
                    self.s.on_release();
                } else {
                    self.s.on_press(now, self.use_decay);
                }
            }
            KeyCode::Char('a' | 'A') => {
                if is_release {
                    self.a.on_release();
                } else {
                    self.a.on_press(now, self.use_decay);
                }
            }
            KeyCode::Char('d' | 'D') => {
                if is_release {
                    self.d.on_release();
                } else {
                    self.d.on_press(now, self.use_decay);
                }
            }
            KeyCode::Char(' ') => {
                if is_release {
                    self.jump.on_release();
                } else {
                    self.jump.on_press(now, self.use_decay);
                }
            }
            KeyCode::Modifier(ModifierKeyCode::LeftShift | ModifierKeyCode::RightShift) => {
                if is_release {
                    self.shift.on_release();
                } else {
                    self.shift.on_press(now, false);
                }
            }
            KeyCode::Char('c' | 'C') if !is_release && key.kind == KeyEventKind::Press => {
                self.sneak_toggle = !self.sneak_toggle;
            }
            KeyCode::Char('r' | 'R') if !is_release && key.kind == KeyEventKind::Press => {
                self.sprint_toggle = !self.sprint_toggle;
            }
            KeyCode::Left | KeyCode::Char('j' | 'J') if !is_release => {
                self.pending_dyaw -= TURN_YAW_DEG;
            }
            KeyCode::Right | KeyCode::Char('l' | 'L') if !is_release => {
                self.pending_dyaw += TURN_YAW_DEG;
            }
            KeyCode::Up | KeyCode::Char('i' | 'I') if !is_release => {
                self.pending_dpitch -= TURN_PITCH_DEG;
            }
            KeyCode::Down | KeyCode::Char('k' | 'K') if !is_release => {
                self.pending_dpitch += TURN_PITCH_DEG;
            }
            KeyCode::Char('f' | 'F') if !is_release => {
                self.pending_attack = true;
            }
            KeyCode::Char('e' | 'E') if !is_release => {
                self.pending_use = true;
            }
            KeyCode::Char('z' | 'Z') if !is_release && key.kind == KeyEventKind::Press => {
                self.continuous_attack = !self.continuous_attack;
                self.continuous_attack_dirty = true;
            }
            KeyCode::Char('u' | 'U') if !is_release && key.kind == KeyEventKind::Press => {
                self.continuous_use = !self.continuous_use;
                self.continuous_use_dirty = true;
            }
            KeyCode::Char('x' | 'X') if !is_release && key.kind == KeyEventKind::Press => {
                self.pending_swap_hands = true;
            }
            KeyCode::Char('g') if !is_release && key.kind == KeyEventKind::Press => {
                self.pending_drop = Some(key.modifiers.contains(KeyModifiers::SHIFT));
            }
            KeyCode::Char('G') if !is_release && key.kind == KeyEventKind::Press => {
                self.pending_drop = Some(true);
            }
            KeyCode::Char('m' | 'M') if !is_release && key.kind == KeyEventKind::Press => {
                self.pending_mount = true;
            }
            KeyCode::Char('n' | 'N') if !is_release && key.kind == KeyEventKind::Press => {
                self.pending_dismount = true;
            }
            KeyCode::Char('v' | 'V') if !is_release && key.kind == KeyEventKind::Press => {
                self.pending_respawn = true;
            }
            KeyCode::Char('p' | 'P') if !is_release && key.kind == KeyEventKind::Press => {
                self.pending_toggle_freeze = true;
            }
            KeyCode::Char(']') if !is_release => {
                self.pending_step_tick = true;
            }
            KeyCode::Char(c @ '1'..='9') if !is_release => {
                self.pending_slot = Some((c as u32) - ('1' as u32));
            }
            _ => {}
        }
    }

    fn snapshot_axes(&mut self) -> (f32, f32, bool, bool, bool) {
        let now = Instant::now();
        let fwd = (self.w.is_active(now) as i32 - self.s.is_active(now) as i32) as f32;
        // Carpet/MC convention: +1 = strafe left (A), -1 = strafe right (D)
        let strafe = (self.a.is_active(now) as i32 - self.d.is_active(now) as i32) as f32;
        let jump = self.jump.is_active(now);
        let sneak = self.sneak_toggle || self.shift.is_active(now);
        let sprint = self.sprint_toggle && !sneak;
        (fwd, strafe, jump, sneak, sprint)
    }

    fn take_look_delta(&mut self) -> (f32, f32) {
        let d = (self.pending_dyaw, self.pending_dpitch);
        self.pending_dyaw = 0.0;
        self.pending_dpitch = 0.0;
        d
    }

    fn status_badge(&mut self) -> String {
        let (fwd, strafe, jump, sneak, sprint) = self.snapshot_axes();
        let mut tags = Vec::new();
        if fwd > 0.0 {
            tags.push("W");
        } else if fwd < 0.0 {
            tags.push("S");
        }
        if strafe > 0.0 {
            tags.push("A");
        } else if strafe < 0.0 {
            tags.push("D");
        }
        if jump {
            tags.push("JUMP");
        }
        if sneak {
            tags.push("SNEAK");
        }
        if sprint {
            tags.push("SPRINT");
        }
        if self.continuous_attack {
            tags.push("ATK*");
        }
        if self.continuous_use {
            tags.push("USE*");
        }
        if tags.is_empty() {
            "IDLE".to_string()
        } else {
            tags.join("+")
        }
    }
}

fn pixel_rgb(hit: &RayHit, max_dist: f32) -> [u8; 3] {
    let sky = [115.0f32, 170.0, 235.0];
    if !hit.hit {
        return [sky[0] as u8, sky[1] as u8, sky[2] as u8];
    }

    let base: [f32; 3] = if hit.mask.is_hazardous() {
        [255.0, 95.0, 25.0]
    } else if hit.mask.is_liquid() {
        [45.0, 130.0, 235.0]
    } else if hit.mask.is_interactable() {
        [240.0, 195.0, 55.0]
    } else if hit.mask.is_climbable() {
        [95.0, 185.0, 85.0]
    } else {
        let checker = ((hit.block_x + hit.block_y + hit.block_z) & 1) as f32;
        let tint = 1.0 - checker * 0.08;
        [155.0 * tint, 168.0 * tint, 172.0 * tint]
    };

    let face_shade = match hit.face {
        BlockFace::PosY => 1.00,
        BlockFace::NegZ | BlockFace::PosZ => 0.84,
        BlockFace::NegX | BlockFace::PosX => 0.70,
        BlockFace::NegY => 0.50,
        BlockFace::Inside => 0.40,
    };

    let fog = (hit.dist / max_dist.max(1.0)).clamp(0.0, 1.0).powf(1.6) * 0.65;
    let r = (base[0] * face_shade) * (1.0 - fog) + sky[0] * fog;
    let g = (base[1] * face_shade) * (1.0 - fog) + sky[1] * fog;
    let b = (base[2] * face_shade) * (1.0 - fog) + sky[2] * fog;
    [r as u8, g as u8, b as u8]
}

fn entity_rgb(cat: EntityCategory) -> [f32; 3] {
    match cat {
        EntityCategory::Hostile => [235.0, 55.0, 65.0],
        EntityCategory::Player => [45.0, 225.0, 240.0],
        EntityCategory::Passive => [80.0, 225.0, 110.0],
        EntityCategory::Item => [250.0, 220.0, 65.0],
        EntityCategory::Projectile => [235.0, 95.0, 235.0],
        EntityCategory::Vehicle => [215.0, 155.0, 85.0],
        EntityCategory::Other => [195.0, 165.0, 245.0],
    }
}

fn entity_ascii(cat: EntityCategory) -> char {
    match cat {
        EntityCategory::Hostile => 'H',
        EntityCategory::Player => 'P',
        EntityCategory::Passive => 'A',
        EntityCategory::Item => '*',
        EntityCategory::Projectile => '^',
        EntityCategory::Vehicle => 'V',
        EntityCategory::Other => 'E',
    }
}

fn format_entity_hud(entities: &[VisibleEntity]) -> String {
    if entities.is_empty() {
        return "entities=0".to_string();
    }
    let preview: Vec<String> = entities
        .iter()
        .take(4)
        .map(|e| format!("{} {:.1}m", e.short_name(), e.distance))
        .collect();
    if entities.len() > 4 {
        format!(
            "entities={} [{}, +{}]",
            entities.len(),
            preview.join(", "),
            entities.len() - 4
        )
    } else {
        format!("entities={} [{}]", entities.len(), preview.join(", "))
    }
}

fn compose_frame_rgb(
    grid: &HitGrid,
    entities: &[VisibleEntity],
    max_dist: f32,
    rgb_buf: &mut Vec<[u8; 3]>,
) {
    let w = grid.width();
    let h = grid.height();
    let hits = grid.as_slice();
    rgb_buf.resize(w * h, [0, 0, 0]);
    for (idx, hit) in hits.iter().enumerate() {
        rgb_buf[idx] = pixel_rgb(hit, max_dist);
    }

    let sky = [115.0f32, 170.0, 235.0];
    // Paint farthest-to-nearest so closer entities win overlaps.
    for e in entities.iter().rev() {
        let x0 = ((e.screen_bbox[0] * w as f32).floor() as usize).min(w - 1);
        let x1 = ((e.screen_bbox[2] * w as f32).ceil() as usize)
            .saturating_sub(1)
            .min(w - 1)
            .max(x0);
        let y0 = ((e.screen_bbox[1] * h as f32).floor() as usize).min(h - 1);
        let y1 = ((e.screen_bbox[3] * h as f32).ceil() as usize)
            .saturating_sub(1)
            .min(h - 1)
            .max(y0);
        let base = entity_rgb(e.category);
        let fog = (e.distance / max_dist.max(1.0)).clamp(0.0, 1.0).powf(1.6) * 0.55;
        let front_dist = (e.distance - 0.5 * e.width).max(0.0);

        for py in y0..=y1 {
            let row_off = py * w;
            let on_v_edge = py == y0 || py == y1;
            for px in x0..=x1 {
                let idx = row_off + px;
                let terrain_dist = if hits[idx].hit {
                    hits[idx].dist
                } else {
                    f32::INFINITY
                };
                if front_dist <= terrain_dist {
                    let shade = if on_v_edge || px == x0 || px == x1 {
                        1.0
                    } else {
                        0.78
                    };
                    let r = (base[0] * shade) * (1.0 - fog) + sky[0] * fog;
                    let g = (base[1] * shade) * (1.0 - fog) + sky[1] * fog;
                    let b = (base[2] * shade) * (1.0 - fog) + sky[2] * fog;
                    rgb_buf[idx] = [r as u8, g as u8, b as u8];
                }
            }
        }
    }
}

fn render_ansi_halfblock(
    grid: &HitGrid,
    entities: &[VisibleEntity],
    max_dist: f32,
    raw_mode: bool,
    rgb_buf: &mut Vec<[u8; 3]>,
    out: &mut impl Write,
) -> io::Result<()> {
    compose_frame_rgb(grid, entities, max_dist, rgb_buf);
    let eol = if raw_mode { "\r\n" } else { "\n" };
    let w = grid.width();
    let h = grid.height();
    let mut y = 0;
    while y < h {
        let top_off = y * w;
        let bot_off = if y + 1 < h { (y + 1) * w } else { top_off };
        for x in 0..w {
            let [tr, tg, tb] = rgb_buf[top_off + x];
            let [br, bg, bb] = rgb_buf[bot_off + x];
            write!(out, "\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m▀")?;
        }
        write!(out, "\x1b[0m{eol}")?;
        y += 2;
    }
    Ok(())
}

fn render_ascii(
    grid: &HitGrid,
    entities: &[VisibleEntity],
    max_dist: f32,
    raw_mode: bool,
    out: &mut impl Write,
) -> io::Result<()> {
    const RAMP: &[u8] = b"@%#*+=-:. ";
    let eol = if raw_mode { "\r\n" } else { "\n" };
    let w = grid.width();
    let h = grid.height();
    for y in (0..h).step_by(2) {
        let row = grid.row(y);
        for (x, hit) in row[..w].iter().enumerate() {
            let terrain_dist = if hit.hit { hit.dist } else { f32::INFINITY };
            let nx = (x as f32 + 0.5) / w as f32;
            let ny = (y as f32 + 0.5) / h as f32;
            let entity_glyph = entities.iter().find_map(|e| {
                let [x0, y0, x1, y1] = e.screen_bbox;
                let front_dist = (e.distance - 0.5 * e.width).max(0.0);
                (nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1 && front_dist <= terrain_dist)
                    .then(|| entity_ascii(e.category))
            });
            let ch = if let Some(glyph) = entity_glyph {
                glyph
            } else if !hit.hit {
                ' '
            } else if hit.mask.is_hazardous() {
                'L'
            } else if hit.mask.is_liquid() {
                '~'
            } else if hit.mask.is_interactable() {
                'C'
            } else {
                let norm = (hit.dist / max_dist.max(1.0)).clamp(0.0, 0.999);
                RAMP[(norm * (RAMP.len() - 1) as f32) as usize] as char
            };
            write!(out, "{ch}")?;
        }
        write!(out, "{eol}")?;
    }
    Ok(())
}

fn write_ppm(
    path: &Path,
    grid: &HitGrid,
    entities: &[VisibleEntity],
    max_dist: f32,
    scale: usize,
) -> io::Result<()> {
    let mut rgb_buf = Vec::new();
    compose_frame_rgb(grid, entities, max_dist, &mut rgb_buf);
    let w = grid.width() * scale;
    let h = grid.height() * scale;
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "P6\n{w} {h}\n255")?;
    for y in 0..grid.height() {
        let row = &rgb_buf[y * grid.width()..(y + 1) * grid.width()];
        for _ in 0..scale {
            for rgb in row {
                for _ in 0..scale {
                    f.write_all(rgb)?;
                }
            }
        }
    }
    f.flush()
}

fn resolve_target_bot(
    bots: &[v1::BotSummary],
    selector: Option<&str>,
) -> Result<v1::BotSummary, String> {
    if bots.is_empty() {
        return Err("no bots are currently spawned on litmus-server".to_string());
    }
    if let Some(sel) = selector {
        if let Ok(id) = sel.parse::<u32>()
            && let Some(bot) = bots.iter().find(|b| b.bot_id == id)
        {
            return Ok(bot.clone());
        }
        if let Some(bot) = bots.iter().find(|b| b.name.eq_ignore_ascii_case(sel)) {
            return Ok(bot.clone());
        }
        let available: Vec<String> = bots
            .iter()
            .map(|b| format!("{} (#{}, {})", b.name, b.bot_id, b.dimension))
            .collect();
        return Err(format!(
            "bot '{sel}' not found; active bots: {}",
            available.join(", ")
        ));
    }
    if bots.len() == 1 {
        return Ok(bots[0].clone());
    }
    let available: Vec<String> = bots
        .iter()
        .map(|b| format!("{} (#{}, {})", b.name, b.bot_id, b.dimension))
        .collect();
    Err(format!(
        "multiple bots active; pass --bot <name|id>. Active bots: {}",
        available.join(", ")
    ))
}

fn is_timeout_err(err: &ClientError) -> bool {
    matches!(
        err,
        ClientError::Frame(FrameError::Io(io_err))
            if matches!(
                io_err.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            )
    )
}

fn send_stop_all(client: &mut LitmusClient, bot_id: u32) {
    let _ = client.send_action(
        BotActionBuilder::new(bot_id)
            .stop_movement()
            .attack(HeldAction::Stop)
            .use_item(HeldAction::Stop)
            .stop_all(),
    );
}

fn format_bot_event(ev: &v1::BotEvent) -> String {
    match v1::BotEventType::try_from(ev.r#type) {
        Ok(v1::BotEventType::BotEventDamageTaken) => format!("dmg({:.1} {})", ev.amount, ev.source),
        Ok(v1::BotEventType::BotEventDeath) => "DEATH".to_string(),
        Ok(v1::BotEventType::BotEventRespawn) => "RESPAWN".to_string(),
        Ok(v1::BotEventType::BotEventChatReceived) => format!("chat({})", ev.message),
        Ok(v1::BotEventType::BotEventItemPickup) => format!("pickup({})", ev.source),
        Ok(v1::BotEventType::BotEventContainerOpened) => format!("open(#{})", ev.container_id),
        Ok(v1::BotEventType::BotEventContainerClosed) => format!("close(#{})", ev.container_id),
        Ok(v1::BotEventType::BotEventActionResult) => {
            format!("act({}:{})", ev.source, if ev.success { "ok" } else { "err" })
        }
        Err(_) => format!("ev({})", ev.r#type),
    }
}

fn run_live_bot_view(cfg: &CliArgs, socket_path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let token = cfg
        .token
        .clone()
        .or_else(|| env::var("LITMUS_AUTH_TOKEN").ok())
        .ok_or("missing auth token: pass --token <token> or set LITMUS_AUTH_TOKEN")?;

    let (mut client, auth) =
        LitmusClient::connect_and_auth(socket_path, &token, "litmus-vision-preview", true)?;

    let arena_info = auth
        .shm_arena
        .as_ref()
        .ok_or("litmus-server did not advertise an SHM arena (is SHM enabled on the server?)")?;
    let descriptor = ShmArenaDescriptor::from(arena_info);
    let arena = ShmArena::open_verified(&descriptor)?;

    let mut dim_ids: HashMap<String, u32> = HashMap::new();
    for (idx, dim) in auth.dimensions.iter().enumerate() {
        dim_ids.insert(dim.clone(), idx as u32);
    }

    let target = if let Some(spawn_name) = &cfg.spawn_name {
        let spawned = client.spawn_bot(v1::BotSpawnRequest {
            name: spawn_name.clone(),
            dimension: "minecraft:overworld".to_string(),
            x: cfg.pos[0] as f64,
            y: cfg.pos[1] as f64,
            z: cfg.pos[2] as f64,
            yaw: cfg.yaw,
            pitch: cfg.pitch,
            gamemode: v1::GameMode::Survival as i32,
            flying: false,
        })?;
        v1::BotSummary {
            bot_id: spawned.bot_id,
            name: spawned.name,
            uuid: spawned.uuid,
            dimension: spawned.dimension,
            x: spawned.x,
            y: spawned.y,
            z: spawned.z,
            alive: true,
        }
    } else {
        let bots = client.list_bots()?;
        resolve_target_bot(&bots, cfg.bot.as_deref())?
    };
    let resp = client.set_observation_profile(v1::ObservationProfile {
        bot_id: target.bot_id,
        tick_stride: 1,
        chunk_radius: cfg.radius,
        entity_radius: cfg.entity_radius,
        include_light: true,
        include_inventory: false,
        include_raycast: false,
        semantic_mask_only: false,
    })?;
    if !resp.applied {
        return Err(format!(
            "server rejected observation profile for bot #{}",
            target.bot_id
        )
        .into());
    }

    let interactive = !cfg.once && io::stdin().is_terminal() && io::stdout().is_terminal();
    let term_guard = if interactive {
        Some(TerminalGuard::enter()?)
    } else {
        None
    };
    let mut input = SimInput::new(term_guard.as_ref().is_some_and(|g| g.enhanced_keys));
    if interactive {
        client.set_read_timeout(Some(Duration::from_millis(20)))?;
    }

    let mut mirror = WorldMirror::new();
    mirror.sync_from_arena(&arena);
    let mut entity_mirror = EntityMirror::new();
    let mut visible_entities: Vec<VisibleEntity> = Vec::new();
    let mut rgb_buf: Vec<[u8; 3]> = Vec::new();

    let table = RetinaTable::default();
    let mut ray_buf = WorldRayBuffer::with_capacity(table.len());
    let mut hit_grid = HitGrid::new(table.width(), table.height());
    let hit_mask = SemanticFlags::from_bits(
        SemanticFlags::SOLID.bits()
            | SemanticFlags::LIQUID.bits()
            | SemanticFlags::HAZARDOUS.bits()
            | SemanticFlags::INTERACTABLE.bits(),
    );

    let mut last_sent_axes = (0.0f32, 0.0f32, false, false, false);
    let mut last_action_send = Instant::now();
    let mut tick_frozen = false;
    let mut last_event_note = String::new();
    let stdout = io::stdout();

    loop {
        if interactive {
            input.poll_events()?;
            if input.quit {
                send_stop_all(&mut client, target.bot_id);
                if cfg.despawn_on_exit {
                    let _ = client.despawn_bot(target.bot_id, "vision_preview exit");
                }
                break;
            }

            if std::mem::take(&mut input.pending_toggle_freeze) {
                let next_mode = if tick_frozen {
                    v1::TickMode::Realtime
                } else {
                    v1::TickMode::Frozen
                };
                if let Ok(resp) = client.control_tick(next_mode, 0) {
                    tick_frozen = resp.frozen;
                }
            }
            if std::mem::take(&mut input.pending_step_tick)
                && let Ok(resp) = client.control_tick(v1::TickMode::Step, 1)
            {
                tick_frozen = resp.frozen;
            }

            let axes = input.snapshot_axes();
            let (dyaw, dpitch) = input.take_look_delta();
            let attack_once = std::mem::take(&mut input.pending_attack);
            let use_once = std::mem::take(&mut input.pending_use);
            let attack_dirty = std::mem::take(&mut input.continuous_attack_dirty);
            let use_dirty = std::mem::take(&mut input.continuous_use_dirty);
            let slot = input.pending_slot.take();
            let swap_hands = std::mem::take(&mut input.pending_swap_hands);
            let drop_item = input.pending_drop.take();
            let mount = std::mem::take(&mut input.pending_mount);
            let dismount = std::mem::take(&mut input.pending_dismount);
            let respawn = std::mem::take(&mut input.pending_respawn);

            let axes_changed = axes != last_sent_axes;
            let heartbeat = axes != (0.0, 0.0, false, false, false)
                && last_action_send.elapsed() >= Duration::from_millis(45);

            let mut builder = BotActionBuilder::new(target.bot_id);
            if axes_changed || heartbeat {
                builder = builder.movement(MovementInput {
                    forward: axes.0,
                    strafe: axes.1,
                    jump: axes.2,
                    sneak: axes.3,
                    sprint: axes.4,
                });
            }
            if dyaw != 0.0 || dpitch != 0.0 {
                builder = builder.turn(dyaw, dpitch);
            }
            if attack_dirty {
                builder = builder.attack(if input.continuous_attack {
                    HeldAction::Continuous
                } else {
                    HeldAction::Stop
                });
            } else if attack_once {
                builder = builder.attack(HeldAction::Once);
            }
            if use_dirty {
                builder = builder.use_item(if input.continuous_use {
                    HeldAction::Continuous
                } else {
                    HeldAction::Stop
                });
            } else if use_once {
                builder = builder.use_item(HeldAction::Once);
            }
            if let Some(s) = slot {
                builder = builder.select_hotbar_slot(s);
            }
            if swap_hands {
                builder = builder.swap_hands();
            }
            if let Some(all_stack) = drop_item {
                builder = builder.drop_item(all_stack);
            }
            if mount {
                builder = builder.mount(false);
            }
            if dismount {
                builder = builder.dismount();
            }
            if respawn {
                builder = builder.respawn();
            }

            if !builder.is_empty() {
                client.send_action(builder)?;
                last_sent_axes = axes;
                last_action_send = Instant::now();
            }
        }

        let push = match client.next_push() {
            Ok(p) => p,
            Err(err) if is_timeout_err(&err) => continue,
            Err(err) => {
                if interactive {
                    send_stop_all(&mut client, target.bot_id);
                    if cfg.despawn_on_exit {
                        let _ = client.despawn_bot(target.bot_id, "vision_preview error");
                    }
                }
                return Err(err.into());
            }
        };

        match push {
            ServerPush::ShmSectionBatch(batch) => {
                let refs: Vec<ShmSectionRef> = batch.sections.iter().map(Into::into).collect();
                mirror.ingest_shm_batch(&arena, &refs);
            }
            ServerPush::EntitySnapshot(batch) => {
                entity_mirror.ingest_batch(&batch);
            }
            ServerPush::BotEventBatch(batch) => {
                if batch.bot_id == target.bot_id
                    && let Some(ev) = batch.events.last()
                {
                    last_event_note = format_bot_event(ev);
                }
            }
            ServerPush::BotTickState(state) => {
                if state.bot_id != target.bot_id {
                    continue;
                }
                let next_dim_id = dim_ids.len() as u32;
                let dim_id = *dim_ids.entry(state.dimension.clone()).or_insert(next_dim_id);
                let eye_y = state.y as f32 + bot_eye_height(&state.pose, state.is_sneaking);
                let origin = [state.x as f32, eye_y, state.z as f32];

                let grid = LocalChunkGrid::snapshot(&mirror, &arena, dim_id, origin[0], origin[2]);
                let basis = CameraBasis::from_mc_degrees(state.yaw, state.pitch);
                let entity_params = EntityVisionParams {
                    max_dist: cfg.max_dist,
                    self_entity_id: (state.entity_id != 0).then_some(state.entity_id),
                    ..Default::default()
                };
                let t0 = Instant::now();
                scan_retina(
                    &grid,
                    origin,
                    state.yaw,
                    state.pitch,
                    cfg.max_dist,
                    hit_mask,
                    &table,
                    &mut ray_buf,
                    &mut hit_grid,
                );
                scan_entities(
                    entity_mirror.entities_in(&state.dimension),
                    &grid,
                    origin,
                    &basis,
                    &entity_params,
                    &mut visible_entities,
                );
                let elapsed_us = t0.elapsed().as_micros();
                let hit_count = hit_grid.as_slice().iter().filter(|h| h.hit).count();
                let entity_hud = format_entity_hud(&visible_entities);

                let mut out = BufWriter::new(stdout.lock());
                let eol = if interactive { "\r\n" } else { "\n" };
                if interactive {
                    execute!(out, MoveTo(0, 0))?;
                }
                write!(
                    out,
                    "bot={} (#{}) | dim={} tick={} | eye=({:.2}, {:.2}, {:.2}) yaw={:.1}° pitch={:.1}° | chunks={} hits={}/{} | {} | scan={} µs\x1b[K{eol}",
                    target.name,
                    target.bot_id,
                    state.dimension,
                    state.server_tick,
                    origin[0],
                    origin[1],
                    origin[2],
                    state.yaw,
                    state.pitch,
                    mirror.chunk_count(),
                    hit_count,
                    table.len(),
                    entity_hud,
                    elapsed_us
                )?;
                if interactive {
                    let freeze_tag = if tick_frozen { " | FROZEN" } else { "" };
                    let event_tag = if last_event_note.is_empty() {
                        String::new()
                    } else {
                        format!(" | ev={last_event_note}")
                    };
                    write!(
                        out,
                        "[WASD] Move [Space] Jump [Shift/C] Sneak [R] Sprint [IJKL] Look [F/E] Atk/Use [Z/U] Hold [1-9] Slot [X] Swap [G] Drop [M/N] Ride [V] Respawn [P/]] Tick [Q] Quit | [{}]{freeze_tag}{event_tag}\x1b[K{eol}",
                        input.status_badge()
                    )?;
                }
                if cfg.ascii {
                    render_ascii(&hit_grid, &visible_entities, cfg.max_dist, interactive, &mut out)?;
                } else {
                    render_ansi_halfblock(
                        &hit_grid,
                        &visible_entities,
                        cfg.max_dist,
                        interactive,
                        &mut rgb_buf,
                        &mut out,
                    )?;
                }
                out.flush()?;

                if let Some(ppm_path) = &cfg.ppm_path {
                    write_ppm(ppm_path, &hit_grid, &visible_entities, cfg.max_dist, cfg.scale)?;
                    if !interactive {
                        eprintln!(
                            "wrote {} ({}x{})",
                            ppm_path.display(),
                            hit_grid.width() * cfg.scale,
                            hit_grid.height() * cfg.scale
                        );
                    }
                }

                if cfg.once {
                    if cfg.despawn_on_exit {
                        let _ = client.despawn_bot(target.bot_id, "vision_preview once");
                    }
                    break;
                }
            }
            ServerPush::ServerShutdown(s) => {
                drop(term_guard);
                let msg = if s.reason.is_empty() {
                    "server shutdown"
                } else {
                    s.reason.as_str()
                };
                eprintln!("litmus-server shut down: {msg}");
                break;
            }
            _ => {}
        }
    }

    Ok(())
}

struct DemoSlab {
    path: PathBuf,
    _mmap: MmapMut,
}

impl Drop for DemoSlab {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn build_demo_slab() -> io::Result<DemoSlab> {
    let slot_count = 64u32;
    let slots = slot_count as usize;
    let meta_offset = HEADER_SIZE;
    let masks_offset = (meta_offset + slots * META_STRIDE + HEADER_SIZE - 1) & !(HEADER_SIZE - 1);
    let state_ids_offset = masks_offset + slots * MASK_PLANE_BYTES;
    let sky_light_offset = state_ids_offset + slots * STATE_ID_PLANE_BYTES;
    let block_light_offset = sky_light_offset + slots * LIGHT_PLANE_BYTES;
    let total_bytes = block_light_offset + slots * LIGHT_PLANE_BYTES;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let path = env::temp_dir().join(format!(
        "litmus_vision_demo_{}_{}.shm",
        std::process::id(),
        nanos
    ));
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(true)
        .open(&path)?;
    file.set_len(total_bytes as u64)?;
    let mut mmap = unsafe { MmapMut::map_mut(&file)? };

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

    let mut active: HashMap<SectionKey, u32> = HashMap::new();
    let mut free: VecDeque<u32> = (0..slot_count).collect();

    let mut set_block = |x: i32, y: i32, z: i32, state_id: u16, mask: u8| {
        let key = SectionKey::new(0, x >> 4, y >> 4, z >> 4);
        let slot = if let Some(&s) = active.get(&key) {
            s
        } else {
            let s = free.pop_front().expect("demo slab slot available");
            let meta_off = meta_offset + (s as usize) * META_STRIDE;
            mmap[meta_off + 8..meta_off + 12].copy_from_slice(&0u32.to_le_bytes());
            mmap[meta_off + 12..meta_off + 16].copy_from_slice(&key.chunk_x.to_le_bytes());
            mmap[meta_off + 16..meta_off + 20].copy_from_slice(&key.section_y.to_le_bytes());
            mmap[meta_off + 20..meta_off + 24].copy_from_slice(&key.chunk_z.to_le_bytes());
            unsafe {
                (*(mmap.as_ptr().add(meta_off + 24) as *const AtomicU32))
                    .store(0, Ordering::Release);
                (*(mmap.as_ptr().add(meta_off + 28) as *const AtomicU16))
                    .store(0, Ordering::Release);
                (*(mmap.as_ptr().add(meta_off) as *const AtomicU64))
                    .store(2u64.to_le(), Ordering::Release);
            }
            active.insert(key, s);
            s
        };
        let s = slot as usize;
        let idx = local_index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        let state_off = state_ids_offset + s * STATE_ID_PLANE_BYTES + idx * 2;
        let mask_off = masks_offset + s * MASK_PLANE_BYTES + idx;
        let meta_off = meta_offset + s * META_STRIDE;
        unsafe {
            let state_ptr = mmap.as_ptr().add(state_off) as *const AtomicU16;
            let prev = u16::from_le((*state_ptr).load(Ordering::Relaxed));
            (*state_ptr).store(state_id.to_le(), Ordering::Release);
            (*(mmap.as_ptr().add(mask_off) as *const AtomicU8)).store(mask, Ordering::Release);
            let cnt_ptr = mmap.as_ptr().add(meta_off + 28) as *const AtomicU16;
            let cnt = u16::from_le((*cnt_ptr).load(Ordering::Relaxed));
            if prev == 0 && state_id != 0 {
                (*cnt_ptr).store((cnt + 1).to_le(), Ordering::Release);
            }
        }
    };

    for x in -14..=14 {
        for z in -2..=24 {
            set_block(x, 63, z, 1, SemanticFlags::SOLID.bits());
        }
    }
    for x in -7..=-3 {
        for z in 5..=10 {
            set_block(x, 63, z, 2, SemanticFlags::LIQUID.bits());
        }
    }
    for x in 3..=7 {
        for z in 6..=10 {
            set_block(
                x,
                63,
                z,
                3,
                SemanticFlags::LIQUID.bits() | SemanticFlags::HAZARDOUS.bits(),
            );
        }
    }
    for y in 64..=69 {
        set_block(-4, y, 14, 4, SemanticFlags::SOLID.bits());
        set_block(4, y, 14, 4, SemanticFlags::SOLID.bits());
    }
    for x in -4..=4 {
        set_block(x, 70, 14, 4, SemanticFlags::SOLID.bits());
    }
    for x in -10..=10 {
        for y in 64..=68 {
            set_block(x, y, 22, 5, SemanticFlags::SOLID.bits());
        }
    }
    set_block(
        0,
        64,
        7,
        10,
        SemanticFlags::SOLID.bits() | SemanticFlags::INTERACTABLE.bits(),
    );

    Ok(DemoSlab { path, _mmap: mmap })
}

fn build_demo_entities() -> EntityMirror {
    let mut mirror = EntityMirror::new();
    let dim = "demo";
    let samples = [
        (1, "minecraft:zombie", [0.5, 64.0, 14.5], 0.6, 1.95),
        (2, "minecraft:cow", [-4.0, 64.0, 11.5], 0.9, 1.4),
        (3, "minecraft:item", [1.3, 64.0, 7.5], 0.25, 0.25),
        // Occluded behind the back wall at z = 22 until you fly over it.
        (4, "minecraft:skeleton", [0.0, 64.0, 24.0], 0.6, 1.99),
    ];
    for (id, ty, pos, width, height) in samples {
        mirror.upsert(
            dim,
            TrackedEntity {
                entity_id: id,
                category: EntityCategory::from_entity_type(ty),
                entity_type: ty.to_string(),
                pos,
                vel: [0.0; 3],
                yaw: 0.0,
                pitch: 0.0,
                health: 20.0,
                width,
                height,
                held_item: String::new(),
                last_seen_tick: 0,
            },
        );
    }
    mirror
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}\n");
            print_usage();
            std::process::exit(2);
        }
    };

    if let Some(socket_path) = &cfg.socket_path {
        return run_live_bot_view(&cfg, socket_path);
    }

    let _demo_guard = if cfg.shm_path.is_none() {
        Some(build_demo_slab()?)
    } else {
        None
    };
    let shm_path = cfg
        .shm_path
        .as_deref()
        .unwrap_or_else(|| _demo_guard.as_ref().expect("demo slab").path.as_path());

    let arena = ShmArena::open(shm_path)?;
    let mut mirror = WorldMirror::new();
    let demo_entities = if cfg.shm_path.is_none() {
        build_demo_entities()
    } else {
        EntityMirror::new()
    };
    let mut visible_entities: Vec<VisibleEntity> = Vec::new();
    let mut rgb_buf: Vec<[u8; 3]> = Vec::new();
    let table = RetinaTable::default();
    let mut ray_buf = WorldRayBuffer::with_capacity(table.len());
    let mut hit_grid = HitGrid::new(table.width(), table.height());
    let hit_mask = SemanticFlags::from_bits(
        SemanticFlags::SOLID.bits()
            | SemanticFlags::LIQUID.bits()
            | SemanticFlags::HAZARDOUS.bits()
            | SemanticFlags::INTERACTABLE.bits(),
    );

    let interactive = !cfg.once
        && cfg.ppm_path.is_none()
        && io::stdin().is_terminal()
        && io::stdout().is_terminal();
    let term_guard = if interactive {
        Some(TerminalGuard::enter()?)
    } else {
        None
    };
    let mut input = SimInput::new(term_guard.as_ref().is_some_and(|g| g.enhanced_keys));

    let mut pos = cfg.pos;
    let mut yaw = cfg.yaw;
    let mut pitch = cfg.pitch;
    let frame_dt = Duration::from_millis(cfg.watch_ms.unwrap_or(50));
    let stdout = io::stdout();

    loop {
        if interactive {
            input.poll_events()?;
            if input.quit {
                break;
            }
            let (dyaw, dpitch) = input.take_look_delta();
            yaw = (yaw + dyaw).rem_euclid(360.0);
            pitch = (pitch + dpitch).clamp(-89.0, 89.0);

            let (fwd, strafe, up, down, sprint) = input.snapshot_axes();
            let speed = if sprint { 0.45 } else { 0.22 };
            let basis = CameraBasis::from_mc_degrees(yaw, 0.0);
            // strafe > 0 is left (-right), strafe < 0 is right (+right)
            pos[0] += (basis.forward[0] * fwd - basis.right[0] * strafe) * speed;
            pos[2] += (basis.forward[2] * fwd - basis.right[2] * strafe) * speed;
            if up {
                pos[1] += speed;
            }
            if down {
                pos[1] -= speed;
            }
        }

        let slots = mirror.sync_from_arena(&arena);
        let grid = LocalChunkGrid::snapshot(&mirror, &arena, cfg.dim_id, pos[0], pos[2]);

        let t0 = Instant::now();
        scan_retina(
            &grid,
            pos,
            yaw,
            pitch,
            cfg.max_dist,
            hit_mask,
            &table,
            &mut ray_buf,
            &mut hit_grid,
        );
        let cam_basis = CameraBasis::from_mc_degrees(yaw, pitch);
        let entity_params = EntityVisionParams {
            max_dist: cfg.max_dist,
            ..Default::default()
        };
        scan_entities(
            demo_entities.entities_in("demo"),
            &grid,
            pos,
            &cam_basis,
            &entity_params,
            &mut visible_entities,
        );
        let elapsed_us = t0.elapsed().as_micros();
        let hit_count = hit_grid.as_slice().iter().filter(|h| h.hit).count();
        let entity_hud = format_entity_hud(&visible_entities);

        let mut out = BufWriter::new(stdout.lock());
        let eol = if interactive { "\r\n" } else { "\n" };
        if interactive {
            execute!(out, MoveTo(0, 0))?;
        }
        writeln_eol(
            &mut out,
            &format!(
                "litmus-engine DDA simulator | slots={slots} | pos=({:.2}, {:.2}, {:.2}) yaw={:.1}° pitch={:.1}° | hits={}/{} | {} | scan={} µs\x1b[K",
                pos[0], pos[1], pos[2], yaw, pitch, hit_count, table.len(), entity_hud, elapsed_us
            ),
            eol,
        )?;
        if interactive {
            writeln_eol(
                &mut out,
                &format!(
                    "[WASD] Move  [Space] Up  [Shift/C] Down  [R] Fast  [Arrows/IJKL] Look  [Q] Quit | [{}]\x1b[K",
                    input.status_badge()
                ),
                eol,
            )?;
        }
        if cfg.ascii {
            render_ascii(&hit_grid, &visible_entities, cfg.max_dist, interactive, &mut out)?;
        } else {
            render_ansi_halfblock(
                &hit_grid,
                &visible_entities,
                cfg.max_dist,
                interactive,
                &mut rgb_buf,
                &mut out,
            )?;
        }
        out.flush()?;

        if let Some(ppm_path) = &cfg.ppm_path {
            write_ppm(ppm_path, &hit_grid, &visible_entities, cfg.max_dist, cfg.scale)?;
            if !interactive {
                eprintln!(
                    "wrote {} ({}x{})",
                    ppm_path.display(),
                    hit_grid.width() * cfg.scale,
                    hit_grid.height() * cfg.scale
                );
            }
        }

        if !interactive && cfg.watch_ms.is_none() {
            break;
        }
        std::thread::sleep(frame_dt);
    }

    Ok(())
}

fn writeln_eol(out: &mut impl Write, line: &str, eol: &str) -> io::Result<()> {
    write!(out, "{line}{eol}")
}
