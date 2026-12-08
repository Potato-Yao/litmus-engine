//! Visual preview tool for `litmus-engine`'s 120×60 3D DDA retina output.
//!
//! Examples:
//!   cargo run --example vision_preview -- --demo
//!   cargo run --example vision_preview -- --demo --ppm /tmp/demo.ppm
//!   cargo run --example vision_preview -- --shm /dev/shm/litmus-12345.shm --pos 0.5 70.6 0.5 --yaw 0 --pitch 10
//!   cargo run --example vision_preview -- --shm /dev/shm/litmus-12345.shm --pos 0.5 70.6 0.5 --watch 100

use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use memmap2::MmapMut;

use litmus_engine::vision::{
    BlockFace, HEADER_SIZE, HitGrid, LIGHT_PLANE_BYTES, LocalChunkGrid, MASK_PLANE_BYTES,
    META_STRIDE, RayHit, RetinaTable, SHM_MAGIC, SHM_VERSION, SLOT_STRIDE, STATE_ID_PLANE_BYTES,
    SectionKey, SemanticFlags, ShmArena, WorldMirror, WorldRayBuffer, local_index, scan_retina,
};

struct CliArgs {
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
            "--demo" => cfg.shm_path = None,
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
        "Usage: cargo run --example vision_preview -- [OPTIONS]\n\
         \n\
         Options:\n\
           --demo                 Render built-in 3D demo scene (default)\n\
           --shm <path>           Attach read-only to a live litmus-server SHM file\n\
           --dim <id>             Dimension ID (default: 0)\n\
           --pos <x> <y> <z>      Camera eye position (default: 0.5 66.2 0.5)\n\
           --yaw <deg>            Minecraft yaw in degrees (default: 0.0, +Z South)\n\
           --pitch <deg>          Minecraft pitch in degrees (default: 10.0)\n\
           --max-dist <f32>       Max ray distance in blocks (default: 64.0)\n\
           --ppm <path>           Write RGB PPM image file (upscaled by --scale)\n\
           --scale <n>            PPM upscale factor (default: 4 -> 480x240)\n\
           --ascii                Render plain ASCII instead of ANSI Truecolor\n\
           --watch <ms>           Refresh continuously in terminal every <ms>"
    );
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
        // Subtle per-block checker variation so voxel grid edges are clearly visible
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

fn render_ansi_halfblock(grid: &HitGrid, max_dist: f32, out: &mut impl Write) -> io::Result<()> {
    let w = grid.width();
    let h = grid.height();
    let mut y = 0;
    while y < h {
        let row_top = grid.row(y);
        let row_bot = if y + 1 < h { grid.row(y + 1) } else { row_top };
        for x in 0..w {
            let [tr, tg, tb] = pixel_rgb(&row_top[x], max_dist);
            let [br, bg, bb] = pixel_rgb(&row_bot[x], max_dist);
            write!(out, "\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m▀")?;
        }
        writeln!(out, "\x1b[0m")?;
        y += 2;
    }
    Ok(())
}

fn render_ascii(grid: &HitGrid, max_dist: f32, out: &mut impl Write) -> io::Result<()> {
    const RAMP: &[u8] = b"@%#*+=-:. ";
    let w = grid.width();
    let h = grid.height();
    for y in (0..h).step_by(2) {
        let row = grid.row(y);
        for hit in &row[..w] {
            let ch = if !hit.hit {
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
        writeln!(out)?;
    }
    Ok(())
}

fn write_ppm(path: &Path, grid: &HitGrid, max_dist: f32, scale: usize) -> io::Result<()> {
    let w = grid.width() * scale;
    let h = grid.height() * scale;
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "P6\n{w} {h}\n255")?;
    for y in 0..grid.height() {
        let row = grid.row(y);
        for _ in 0..scale {
            for hit in row {
                let rgb = pixel_rgb(hit, max_dist);
                for _ in 0..scale {
                    f.write_all(&rgb)?;
                }
            }
        }
    }
    f.flush()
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

    // Floor at y = 63
    for x in -14..=14 {
        for z in -2..=24 {
            set_block(x, 63, z, 1, SemanticFlags::SOLID.bits());
        }
    }
    // Water pool on the left
    for x in -7..=-3 {
        for z in 5..=10 {
            set_block(x, 63, z, 2, SemanticFlags::LIQUID.bits());
        }
    }
    // Lava pit on the right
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
    // Stone archway at z = 14
    for y in 64..=69 {
        set_block(-4, y, 14, 4, SemanticFlags::SOLID.bits());
        set_block(4, y, 14, 4, SemanticFlags::SOLID.bits());
    }
    for x in -4..=4 {
        set_block(x, 70, 14, 4, SemanticFlags::SOLID.bits());
    }
    // Distant back wall at z = 22
    for x in -10..=10 {
        for y in 64..=68 {
            set_block(x, y, 22, 5, SemanticFlags::SOLID.bits());
        }
    }
    // Interactable chest in the foreground
    set_block(0, 64, 7, 10, SemanticFlags::SOLID.bits() | SemanticFlags::INTERACTABLE.bits());

    Ok(DemoSlab { path, _mmap: mmap })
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
    let table = RetinaTable::default();
    let mut ray_buf = WorldRayBuffer::with_capacity(table.len());
    let mut hit_grid = HitGrid::new(table.width(), table.height());
    let hit_mask = SemanticFlags::from_bits(
        SemanticFlags::SOLID.bits()
            | SemanticFlags::LIQUID.bits()
            | SemanticFlags::HAZARDOUS.bits()
            | SemanticFlags::INTERACTABLE.bits(),
    );

    let stdout = io::stdout();
    loop {
        let slots = mirror.sync_from_arena(&arena);
        let grid = LocalChunkGrid::snapshot(&mirror, &arena, cfg.dim_id, cfg.pos[0], cfg.pos[2]);

        let t0 = Instant::now();
        scan_retina(
            &grid,
            cfg.pos,
            cfg.yaw,
            cfg.pitch,
            cfg.max_dist,
            hit_mask,
            &table,
            &mut ray_buf,
            &mut hit_grid,
        );
        let elapsed_us = t0.elapsed().as_micros();

        let hit_count = hit_grid.as_slice().iter().filter(|h| h.hit).count();
        let mut out = BufWriter::new(stdout.lock());
        if cfg.watch_ms.is_some() {
            write!(out, "\x1b[H\x1b[2J")?;
        }
        writeln!(
            out,
            "litmus-engine DDA preview | slots={slots} | pos=({:.1}, {:.1}, {:.1}) yaw={:.1}° pitch={:.1}° | hits={}/{} | scan={} µs",
            cfg.pos[0],
            cfg.pos[1],
            cfg.pos[2],
            cfg.yaw,
            cfg.pitch,
            hit_count,
            table.len(),
            elapsed_us
        )?;
        if cfg.ascii {
            render_ascii(&hit_grid, cfg.max_dist, &mut out)?;
        } else {
            render_ansi_halfblock(&hit_grid, cfg.max_dist, &mut out)?;
        }
        out.flush()?;

        if let Some(ppm_path) = &cfg.ppm_path {
            write_ppm(ppm_path, &hit_grid, cfg.max_dist, cfg.scale)?;
            eprintln!(
                "wrote {} ({}x{})",
                ppm_path.display(),
                hit_grid.width() * cfg.scale,
                hit_grid.height() * cfg.scale
            );
        }

        let Some(ms) = cfg.watch_ms else {
            break;
        };
        thread::sleep(Duration::from_millis(ms));
    }

    Ok(())
}
