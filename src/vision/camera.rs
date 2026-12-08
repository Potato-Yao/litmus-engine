//! Pinhole camera basis and precomputed SoA ray table for retina DDA scanning.
//!
//! Follows Minecraft's right-handed coordinate system:
//! - `+Y` is up
//! - `yaw = 0°` faces `+Z` (South), `yaw = 90°` faces `-X` (West)
//! - `pitch = -90°` looks straight up (`+Y`), `pitch = +90°` looks straight down (`-Y`)

pub const DEFAULT_RETINA_WIDTH: usize = 120;
pub const DEFAULT_RETINA_HEIGHT: usize = 60;
pub const DEFAULT_FOV_X_DEG: f32 = 90.0;
pub const DEFAULT_FOV_Y_DEG: f32 = 60.0;

/// Orthonormal camera basis `(forward, right, up)` in world space.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CameraBasis {
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
}

impl CameraBasis {
    /// Builds an orthonormal camera basis from Minecraft `yaw` and `pitch` in radians.
    ///
    /// Uses the analytic right vector `(-cos(yaw), 0, -sin(yaw))` so looking
    /// straight up or down (`pitch = ±90°`) never degenerates.
    #[inline]
    pub fn from_mc_radians(yaw_rad: f32, pitch_rad: f32) -> Self {
        let (sin_y, cos_y) = yaw_rad.sin_cos();
        let (sin_p, cos_p) = pitch_rad.sin_cos();

        let forward = [-sin_y * cos_p, -sin_p, cos_y * cos_p];
        let right = [-cos_y, 0.0, -sin_y];
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];

        Self { forward, right, up }
    }

    /// Builds an orthonormal camera basis from Minecraft `yaw` and `pitch` in degrees
    /// (matching `BotTickState.yaw` and `BotTickState.pitch`).
    #[inline]
    pub fn from_mc_degrees(yaw_deg: f32, pitch_deg: f32) -> Self {
        Self::from_mc_radians(yaw_deg.to_radians(), pitch_deg.to_radians())
    }
}

/// Precomputed local-space unit ray directions stored in Structure-of-Arrays (SoA)
/// layout for AVX2/AVX-512 auto-vectorized per-frame rotation.
///
/// Pixels are stored row-major (`index = row * width + col`, top-to-bottom, left-to-right).
#[derive(Clone, Debug)]
pub struct RetinaTable {
    width: usize,
    height: usize,
    lx: Vec<f32>,
    ly: Vec<f32>,
    lz: Vec<f32>,
}

impl Default for RetinaTable {
    fn default() -> Self {
        Self::new(
            DEFAULT_RETINA_WIDTH,
            DEFAULT_RETINA_HEIGHT,
            DEFAULT_FOV_X_DEG,
            DEFAULT_FOV_Y_DEG,
        )
    }
}

impl RetinaTable {
    /// Precomputes normalized local-space ray directions for a `width × height` retina.
    pub fn new(width: usize, height: usize, fov_x_deg: f32, fov_y_deg: f32) -> Self {
        assert!(width > 0 && height > 0, "retina dimensions must be > 0");
        assert!(
            fov_x_deg > 0.0 && fov_x_deg < 180.0 && fov_y_deg > 0.0 && fov_y_deg < 180.0,
            "FOV degrees must be in (0, 180)"
        );

        let count = width * height;
        let mut lx = Vec::with_capacity(count);
        let mut ly = Vec::with_capacity(count);
        let mut lz = Vec::with_capacity(count);

        let tan_half_x = (fov_x_deg.to_radians() * 0.5).tan();
        let tan_half_y = (fov_y_deg.to_radians() * 0.5).tan();
        let inv_w = 2.0 / (width as f32);
        let inv_h = 2.0 / (height as f32);

        for j in 0..height {
            let v = 1.0 - (j as f32 + 0.5) * inv_h;
            let ry = v * tan_half_y;
            for i in 0..width {
                let u = (i as f32 + 0.5) * inv_w - 1.0;
                let rx = u * tan_half_x;
                let inv_len = (rx * rx + ry * ry + 1.0).sqrt().recip();
                lx.push(rx * inv_len);
                ly.push(ry * inv_len);
                lz.push(inv_len);
            }
        }

        Self {
            width,
            height,
            lx,
            ly,
            lz,
        }
    }

    #[inline(always)]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    pub const fn height(&self) -> usize {
        self.height
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.lx.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.lx.is_empty()
    }

    /// Rotates all local-space rays into world space using `basis` and writes
    /// them into `out` without allocating once `out` is sized.
    pub fn rotate_into(&self, basis: &CameraBasis, out: &mut WorldRayBuffer) {
        let n = self.lx.len();
        out.resize(n);

        let [rx, ry, rz] = basis.right;
        let [ux, uy, uz] = basis.up;
        let [fx, fy, fz] = basis.forward;

        let lx = &self.lx[..n];
        let ly = &self.ly[..n];
        let lz = &self.lz[..n];
        let dx = &mut out.dx[..n];
        let dy = &mut out.dy[..n];
        let dz = &mut out.dz[..n];

        for k in 0..n {
            let x = lx[k];
            let y = ly[k];
            let z = lz[k];
            dx[k] = x * rx + y * ux + z * fx;
            dy[k] = x * ry + y * uy + z * fy;
            dz[k] = x * rz + y * uz + z * fz;
        }
    }
}

/// Reusable SoA buffer holding rotated world-space unit ray directions for one frame.
#[derive(Clone, Debug, Default)]
pub struct WorldRayBuffer {
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub dz: Vec<f32>,
}

impl WorldRayBuffer {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            dx: Vec::with_capacity(count),
            dy: Vec::with_capacity(count),
            dz: Vec::with_capacity(count),
        }
    }

    pub fn resize(&mut self, count: usize) {
        if self.dx.len() != count {
            self.dx.resize(count, 0.0);
            self.dy.resize(count, 0.0);
            self.dz.resize(count, 0.0);
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.dx.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.dx.is_empty()
    }
}
