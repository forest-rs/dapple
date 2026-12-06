// Copyright 2026 the Dapple Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Headless previews: tiled, raking-light, mip, typed-raster and diff
//! views, and contact sheets.
//!
//! Previews are linear RGB [`Picture`]s, rows from the top, with domain
//! `+y` up. They are deterministic software renders meant for review and
//! regression, not for final looks (an external renderer does those):
//!
//! - [`base_color`] and [`tiled`]: the color map, and a repeat of any
//!   picture to show seams;
//! - [`raking`]: shading from the material's bound `GeometryNormal` (or,
//!   when absent, normals derived from [`dapple_material::Aux::Height`])
//!   under one directional light, with a Blinn–Phong highlight from the coat
//!   (or the specular layer) at its roughness; a low elevation shows relief
//!   the way a grazing view does;
//! - [`raster`] and [`channel`]: channel-agnostic inspection of any
//!   [`TypedRaster`] or material [`ChannelId`], dispatching to
//!   [`scalar_normalized`], [`mask`], [`normal`], [`id_palette`], linear
//!   color, or vector views;
//! - [`diff_heatmap`]: two-raster difference heatmap (auto-scaled or
//!   fixed-scale, with exact categorical mismatch for identifiers);
//! - [`mips`]: the base color's mip chain side by side, each level scaled
//!   back up by texel replication, to compare levels;
//! - [`contact_sheet`]: pictures on a grid, for parameter sweeps.

use alloc::vec;
use alloc::vec::Vec;

use dapple_encode::{Filter, Image, color_mips};
use dapple_field::hash::hash;
use dapple_field::{PortType, Value};
use dapple_material::{Channel, ChannelId, Material, MaterialError, Param};
use dapple_raster::typed::{Storage, TypedRaster};
use dapple_raster::{HeightToNormal, RasterOp};
use glam::Vec3;

/// A linear RGB picture, rows from the top.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// Pixels per row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// Row-major linear RGB.
    pub pixels: Vec<[f32; 3]>,
}

impl Picture {
    /// A picture of `color`.
    #[must_use]
    pub fn filled(width: u32, height: u32, color: [f32; 3]) -> Self {
        Self {
            width,
            height,
            pixels: vec![color; width as usize * height as usize],
        }
    }

    /// The pixel at `(x, y)`, from the top left.
    #[must_use]
    pub fn at(&self, x: u32, y: u32) -> [f32; 3] {
        self.pixels[y as usize * self.width as usize + x as usize]
    }

    /// The picture sRGB-encoded as 8-bit RGB bytes, row-major.
    #[must_use]
    pub fn srgb8(&self) -> Vec<u8> {
        self.pixels
            .iter()
            .flatten()
            .map(|&c| {
                dapple_encode::quantize_unorm8(dapple_encode::linear_to_srgb(c.clamp(0.0, 1.0)))
            })
            .collect()
    }

    /// Writes the picture as an sRGB 8-bit PNG.
    ///
    /// # Errors
    ///
    /// File or encoding errors.
    #[cfg(feature = "std")]
    pub fn write_png(&self, path: &std::path::Path) -> Result<(), std::io::Error> {
        let file = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut encoder = png::Encoder::new(file, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(std::io::Error::other)?;
        writer
            .write_image_data(&self.srgb8())
            .map_err(std::io::Error::other)
    }
}

/// Texel index `(x, row)` in picture order: domain `+y` up.
const fn grid_texel(width: u32, height: u32, x: u32, row: u32) -> usize {
    (height - 1 - row) as usize * width as usize + x as usize
}

/// Texel `i` of the material's grid in picture order: domain `+y` up.
fn texel_of(m: &Material, x: u32, row: u32) -> usize {
    let g = m.grid();
    grid_texel(g.width, g.height, x, row)
}

/// Highlight color used for non-finite (`NaN`/`Inf`) texels in inspection
/// previews.
const NON_FINITE_COLOR: [f32; 3] = [1.0, 0.0, 1.0];

fn vec3(v: Value) -> Vec3 {
    match v {
        Value::Vector3(v) => v,
        other => Vec3::splat(other.component(0).unwrap_or(0.0)),
    }
}

/// The base color.
#[must_use]
pub fn base_color(m: &Material) -> Picture {
    let g = m.grid();
    let mut pixels = Vec::with_capacity(g.len());
    for row in 0..g.height {
        for x in 0..g.width {
            pixels.push(
                vec3(m.value(ChannelId::Param(Param::BaseColor), texel_of(m, x, row))).to_array(),
            );
        }
    }
    Picture {
        width: g.width,
        height: g.height,
        pixels,
    }
}

/// `picture` repeated `nx` × `ny` times.
#[must_use]
pub fn tiled(picture: &Picture, nx: u32, ny: u32) -> Picture {
    let (w, h) = (picture.width * nx, picture.height * ny);
    let mut pixels = Vec::with_capacity(w as usize * h as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push(picture.at(x % picture.width, y % picture.height));
        }
    }
    Picture {
        width: w,
        height: h,
        pixels,
    }
}

/// The material shaded under a directional light at `azimuth` and
/// `elevation` (radians; azimuth from the domain's `+x` toward `+y`), seen
/// from straight on, with a sky fill of a fifth.
///
/// Honors bound [`Param::GeometryNormal`] when present, falling back to
/// normals derived from [`dapple_material::Aux::Height`] only when
/// `GeometryNormal` is unbound.
///
/// # Errors
///
/// Never for a valid material.
pub fn raking(m: &Material, azimuth: f32, elevation: f32) -> Result<Picture, MaterialError> {
    let g = m.grid();
    let has_bound_normal = m.param(Param::GeometryNormal).is_some();
    let height_normals = if has_bound_normal {
        None
    } else {
        Some(HeightToNormal { scale: 1.0 }.apply(&m.height()?)?)
    };
    let light = Vec3::new(
        libm::cosf(elevation) * libm::cosf(azimuth),
        libm::cosf(elevation) * libm::sinf(azimuth),
        libm::sinf(elevation),
    );
    let half = (light + Vec3::Z).normalize();
    let p = ChannelId::Param;
    let mut pixels = Vec::with_capacity(g.len());
    for row in 0..g.height {
        for x in 0..g.width {
            let i = texel_of(m, x, row);
            let n = match &height_normals {
                Some(normals) => Vec3::from_array(normals.values()[i]),
                None => vec3(m.value(p(Param::GeometryNormal), i)).normalize_or(Vec3::Z),
            };
            let albedo = vec3(m.value(p(Param::BaseColor), i));
            let coat = m.value(p(Param::CoatWeight), i).component(0).unwrap_or(0.0);
            let rough = if coat > 0.5 {
                m.value(p(Param::CoatRoughness), i)
                    .component(0)
                    .unwrap_or(0.0)
            } else {
                m.value(p(Param::SpecularRoughness), i)
                    .component(0)
                    .unwrap_or(0.5)
            };
            let diffuse = n.dot(light).max(0.0);
            let alpha = (rough * rough).max(0.02);
            let shininess = 2.0 / (alpha * alpha) - 2.0;
            let spec = libm::powf(n.dot(half).max(0.0), shininess) * (1.0 - rough) * 0.5;
            pixels.push((albedo * (0.2 + 0.9 * diffuse) + Vec3::splat(spec)).to_array());
        }
    }
    Ok(Picture {
        width: g.width,
        height: g.height,
        pixels,
    })
}

/// Deterministic false-color linear RGB for an identifier `id`.
///
/// Identifier `0` (unowned/background) maps to dark neutral charcoal; non-zero
/// identifiers hash into distinct saturated hues so adjacent regions remain
/// visually separable.
fn id_color(id: u32) -> [f32; 3] {
    if id == 0 {
        return [0.08, 0.08, 0.08];
    }
    let h = hash(0x6964_5f70_616c_6574, &[u64::from(id)]); // "id_palet"
    #[expect(
        clippy::cast_precision_loss,
        reason = "16-bit hash slices fit cleanly in f32"
    )]
    let hue = ((h & 0xffff) as f32) / 65_536.0 * 6.0;
    #[expect(
        clippy::cast_precision_loss,
        reason = "8-bit hash slices fit cleanly in f32"
    )]
    let sat = 0.55 + 0.35 * (((h >> 16) & 0xff) as f32 / 255.0);
    #[expect(
        clippy::cast_precision_loss,
        reason = "8-bit hash slices fit cleanly in f32"
    )]
    let val = 0.45 + 0.45 * (((h >> 24) & 0xff) as f32 / 255.0);
    let sector = libm::floorf(hue);
    let frac = hue - sector;
    let p = val * (1.0 - sat);
    let q = val * (1.0 - sat * frac);
    let t = val * (1.0 - sat * (1.0 - frac));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "sector is in 0..6"
    )]
    match (sector as u32) % 6 {
        0 => [val, t, p],
        1 => [q, val, p],
        2 => [p, val, t],
        3 => [p, q, val],
        4 => [t, p, val],
        _ => [val, p, q],
    }
}

/// Maps a normalized difference `t` in `[0, 1]` to a perceptual heatmap color.
///
/// `0.0` maps to exact black so identical texels stay dark; increasing values
/// sweep through blue, crimson, orange and bright yellow-white.
fn heatmap_color(t: f32) -> [f32; 3] {
    const STOPS: [[f32; 3]; 5] = [
        [0.00, 0.00, 0.00],
        [0.05, 0.15, 0.65],
        [0.75, 0.10, 0.35],
        [0.95, 0.50, 0.05],
        [1.00, 0.98, 0.85],
    ];
    let t = t.clamp(0.0, 1.0);
    let scaled = t * 4.0;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled is clamped to [0, 4]"
    )]
    let idx = (scaled as usize).min(3);
    let frac = scaled - idx as f32;
    let a = STOPS[idx];
    let b = STOPS[idx + 1];
    [
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
    ]
}

fn render_raster(r: &TypedRaster, pixel: impl Fn(usize) -> [f32; 3]) -> Picture {
    let (w, h) = (r.width(), r.height());
    let mut pixels = Vec::with_capacity(r.len());
    for row in 0..h {
        for x in 0..w {
            pixels.push(pixel(grid_texel(w, h, x, row)));
        }
    }
    Picture {
        width: w,
        height: h,
        pixels,
    }
}

/// Min-max normalized grayscale preview of a scalar or height raster.
///
/// Finite values linearly remap from `[min, max]` to `[0, 1]` (a uniform
/// raster renders as mid-gray `0.5`). Non-finite texels render as magenta.
/// For multi-component rasters, component 0 is visualized.
#[must_use]
pub fn scalar_normalized(r: &TypedRaster) -> Picture {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..r.len() {
        let v = r.value(i).component(0).unwrap_or(0.0);
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let span = hi - lo;
    render_raster(r, |i| {
        let v = r.value(i).component(0).unwrap_or(0.0);
        if !v.is_finite() {
            NON_FINITE_COLOR
        } else if !span.is_finite() || span <= 0.0 {
            [0.5; 3]
        } else {
            let t = ((v - lo) / span).clamp(0.0, 1.0);
            [t; 3]
        }
    })
}

/// Direct `[0, 1]` grayscale preview of a mask or coverage raster (without
/// min-max rescaling). Non-finite texels render as magenta.
#[must_use]
pub fn mask(r: &TypedRaster) -> Picture {
    render_raster(r, |i| {
        let v = r.value(i).component(0).unwrap_or(0.0);
        if !v.is_finite() {
            NON_FINITE_COLOR
        } else {
            let t = v.clamp(0.0, 1.0);
            [t; 3]
        }
    })
}

/// Standard tangent/domain normal RGB preview: unit normal `n` mapped to
/// `0.5 * n + 0.5` (so flat `+Z` renders as `[0.5, 0.5, 1.0]`). Non-finite
/// texels render as magenta.
#[must_use]
pub fn normal(r: &TypedRaster) -> Picture {
    render_raster(r, |i| {
        let v = vec3(r.value(i));
        if !v.is_finite() {
            NON_FINITE_COLOR
        } else {
            (v.normalize_or(Vec3::Z) * 0.5 + Vec3::splat(0.5)).to_array()
        }
    })
}

/// Deterministic false-color categorical preview for identifier, region, or
/// surface-ID rasters.
#[must_use]
pub fn id_palette(r: &TypedRaster) -> Picture {
    render_raster(r, |i| match r.value(i) {
        Value::Id(id) => id_color(id),
        other => {
            let v = other.component(0).unwrap_or(0.0);
            if v.is_finite() && v >= 0.0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "fallback id preview for non-Id rasters"
                )]
                id_color(v as u32)
            } else {
                NON_FINITE_COLOR
            }
        }
    })
}

/// Channel-agnostic preview of any [`TypedRaster`], choosing the view from
/// its semantic [`PortType`]:
///
/// - [`PortType::Scalar`] — [`scalar_normalized`];
/// - [`PortType::Mask`] — [`mask`];
/// - [`PortType::Normal`] — [`normal`];
/// - [`PortType::Id`] — [`id_palette`];
/// - [`PortType::Color`] — linear RGB;
/// - [`PortType::Direction`] — doubled-angle `(x, y)` mapped into `[0, 1]` RG
///   with `0.5` blue;
/// - [`PortType::Vector2`] / [`PortType::Vector3`] — symmetrically normalized
///   around `0.5`.
#[must_use]
pub fn raster(r: &TypedRaster) -> Picture {
    match r.port() {
        PortType::Scalar => scalar_normalized(r),
        PortType::Mask => mask(r),
        PortType::Normal(_) => normal(r),
        PortType::Id => id_palette(r),
        PortType::Color(_) => render_raster(r, |i| {
            let v = vec3(r.value(i));
            if !v.is_finite() {
                NON_FINITE_COLOR
            } else {
                v.to_array()
            }
        }),
        PortType::Direction => render_raster(r, |i| match r.value(i) {
            Value::Vector2(v) if v.is_finite() => [
                (0.5 + 0.5 * v.x).clamp(0.0, 1.0),
                (0.5 + 0.5 * v.y).clamp(0.0, 1.0),
                0.5,
            ],
            _ => NON_FINITE_COLOR,
        }),
        PortType::Vector2 => {
            let mut max_abs = 0.0_f32;
            for i in 0..r.len() {
                if let Value::Vector2(v) = r.value(i)
                    && v.is_finite()
                {
                    max_abs = max_abs.max(v.x.abs()).max(v.y.abs());
                }
            }
            render_raster(r, |i| match r.value(i) {
                Value::Vector2(v) if v.is_finite() => {
                    if max_abs > 0.0 {
                        [
                            (0.5 + 0.5 * v.x / max_abs).clamp(0.0, 1.0),
                            (0.5 + 0.5 * v.y / max_abs).clamp(0.0, 1.0),
                            0.5,
                        ]
                    } else {
                        [0.5; 3]
                    }
                }
                _ => NON_FINITE_COLOR,
            })
        }
        PortType::Vector3 => {
            let mut max_abs = 0.0_f32;
            for i in 0..r.len() {
                if let Value::Vector3(v) = r.value(i)
                    && v.is_finite()
                {
                    max_abs = max_abs.max(v.x.abs()).max(v.y.abs()).max(v.z.abs());
                }
            }
            render_raster(r, |i| match r.value(i) {
                Value::Vector3(v) if v.is_finite() => {
                    if max_abs > 0.0 {
                        [
                            (0.5 + 0.5 * v.x / max_abs).clamp(0.0, 1.0),
                            (0.5 + 0.5 * v.y / max_abs).clamp(0.0, 1.0),
                            (0.5 + 0.5 * v.z / max_abs).clamp(0.0, 1.0),
                        ]
                    } else {
                        [0.5; 3]
                    }
                }
                _ => NON_FINITE_COLOR,
            })
        }
    }
}

/// Channel-agnostic preview of any [`ChannelId`] on `m` (bound map, constant,
/// or default).
#[must_use]
pub fn channel(m: &Material, id: ChannelId) -> Picture {
    if let Some(Channel::Map(r)) = m.channel(id) {
        return raster(r);
    }
    let g = m.grid();
    let v = m.constant(id).unwrap_or_else(|| id.default_value());
    let color = match id.port() {
        PortType::Scalar => {
            let x = v.component(0).unwrap_or(0.0);
            if x.is_finite() {
                [0.5; 3]
            } else {
                NON_FINITE_COLOR
            }
        }
        PortType::Mask => {
            let x = v.component(0).unwrap_or(0.0);
            if x.is_finite() {
                [x.clamp(0.0, 1.0); 3]
            } else {
                NON_FINITE_COLOR
            }
        }
        PortType::Normal(_) => {
            let n = vec3(v);
            if n.is_finite() {
                (n.normalize_or(Vec3::Z) * 0.5 + Vec3::splat(0.5)).to_array()
            } else {
                NON_FINITE_COLOR
            }
        }
        PortType::Id => match v {
            Value::Id(n) => id_color(n),
            _ => NON_FINITE_COLOR,
        },
        PortType::Color(_) => {
            let c = vec3(v);
            if c.is_finite() {
                c.to_array()
            } else {
                NON_FINITE_COLOR
            }
        }
        PortType::Direction => match v {
            Value::Vector2(d) if d.is_finite() => [
                (0.5 + 0.5 * d.x).clamp(0.0, 1.0),
                (0.5 + 0.5 * d.y).clamp(0.0, 1.0),
                0.5,
            ],
            _ => NON_FINITE_COLOR,
        },
        PortType::Vector2 | PortType::Vector3 => [0.5; 3],
    };
    Picture::filled(g.width, g.height, color)
}

/// Visual difference heatmap between two [`TypedRaster`]s of matching
/// dimensions and storage kind.
///
/// - For float rasters (`F32`, `F32x2`, `F32x3`), per-texel difference is the
///   Euclidean norm `||a - b||_2`.
/// - For identifier rasters (`U32`), per-texel difference is `0.0` for equal
///   IDs and `1.0` for differing IDs.
/// - When `scale > 0.0`, differences divide by `scale` (clamped to `[0, 1]`).
/// - When `scale == 0.0`, differences auto-scale to the raster's maximum
///   finite difference (rendering all black when identical).
/// - Non-finite texel differences render as bright magenta.
///
/// # Errors
///
/// [`MaterialError::GridMismatch`] if dimensions or storage kinds differ;
/// [`MaterialError::InvalidParameter`] if `scale` is negative or non-finite.
pub fn diff_heatmap(
    a: &TypedRaster,
    b: &TypedRaster,
    scale: f32,
) -> Result<Picture, MaterialError> {
    if !scale.is_finite() || scale < 0.0 {
        return Err(MaterialError::InvalidParameter("scale"));
    }
    if a.width() != b.width()
        || a.height() != b.height()
        || a.storage().kind() != b.storage().kind()
    {
        return Err(MaterialError::GridMismatch);
    }
    let len = a.len();
    let mut diffs = Vec::with_capacity(len);
    let mut max_diff = 0.0_f32;
    match (a.storage(), b.storage()) {
        (Storage::F32(ra), Storage::F32(rb)) => {
            for (&x, &y) in ra.values().iter().zip(rb.values()) {
                let d = (x - y).abs();
                if d.is_finite() {
                    max_diff = max_diff.max(d);
                }
                diffs.push(d);
            }
        }
        (Storage::U32(ra), Storage::U32(rb)) => {
            for (&x, &y) in ra.values().iter().zip(rb.values()) {
                let d = if x == y { 0.0 } else { 1.0 };
                max_diff = max_diff.max(d);
                diffs.push(d);
            }
        }
        (Storage::F32x2(ra), Storage::F32x2(rb)) => {
            for (&x, &y) in ra.values().iter().zip(rb.values()) {
                let (dx, dy) = (x[0] - y[0], x[1] - y[1]);
                let d = libm::sqrtf(dx * dx + dy * dy);
                if d.is_finite() {
                    max_diff = max_diff.max(d);
                }
                diffs.push(d);
            }
        }
        (Storage::F32x3(ra), Storage::F32x3(rb)) => {
            for (&x, &y) in ra.values().iter().zip(rb.values()) {
                let (dx, dy, dz) = (x[0] - y[0], x[1] - y[1], x[2] - y[2]);
                let d = libm::sqrtf(dx * dx + dy * dy + dz * dz);
                if d.is_finite() {
                    max_diff = max_diff.max(d);
                }
                diffs.push(d);
            }
        }
        _ => return Err(MaterialError::GridMismatch),
    }
    let denom = if scale > 0.0 { scale } else { max_diff };
    Ok(render_raster(a, |i| {
        let d = diffs[i];
        if !d.is_finite() {
            NON_FINITE_COLOR
        } else if denom <= 0.0 {
            [0.0; 3]
        } else {
            heatmap_color(d / denom)
        }
    }))
}

/// The base color's first `levels` mip levels side by side, each scaled
/// up to the material's size by texel replication.
///
/// # Errors
///
/// Never for a valid material.
pub fn mips(m: &Material, levels: usize) -> Result<Picture, MaterialError> {
    let g = m.grid();
    let picture = base_color(m);
    let mut values = Vec::with_capacity(g.len() * 4);
    for c in &picture.pixels {
        values.extend_from_slice(c);
        values.push(1.0);
    }
    let image = Image::new(g.width, g.height, 4, g.edge, values)
        .map_err(|_| MaterialError::GridMismatch)?;
    let chain = color_mips(&image, Filter::Box);
    let levels: Vec<&Image> = chain.levels().iter().take(levels.max(1)).collect();
    let count = u32::try_from(levels.len()).unwrap_or(1);
    let mut out = Picture::filled(g.width * count, g.height, [0.0; 3]);
    for (k, level) in (0_u32..).zip(&levels) {
        for y in 0..g.height {
            for x in 0..g.width {
                let (lx, ly) = (x * level.width() / g.width, y * level.height() / g.height);
                let t = level.texel(lx, ly);
                out.pixels[(y * out.width + k * g.width + x) as usize] = [t[0], t[1], t[2]];
            }
        }
    }
    Ok(out)
}

/// `pictures` on a grid of `columns`, `gap` pixels apart on a dark ground;
/// cells take the largest picture's size.
#[must_use]
pub fn contact_sheet(pictures: &[Picture], columns: u32, gap: u32) -> Picture {
    let columns = columns.max(1);
    let cw = pictures.iter().map(|p| p.width).max().unwrap_or(1);
    let ch = pictures.iter().map(|p| p.height).max().unwrap_or(1);
    let rows = u32::try_from(pictures.len())
        .unwrap_or(1)
        .div_ceil(columns)
        .max(1);
    let (w, h) = (
        columns * cw + (columns + 1) * gap,
        rows * ch + (rows + 1) * gap,
    );
    let mut out = Picture::filled(w, h, [0.02; 3]);
    for (k, p) in (0_u32..).zip(pictures) {
        let (ox, oy) = (
            gap + (k % columns) * (cw + gap),
            gap + (k / columns) * (ch + gap),
        );
        for y in 0..p.height {
            for x in 0..p.width {
                out.pixels[((oy + y) * w + ox + x) as usize] = p.at(x, y);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use dapple_field::PortType;
    use dapple_material::{Aux, Channel, Grid, param_port};
    use glam::Vec2;

    use super::*;
    use crate::material::unit_tile;

    /// A tile whose base color runs red with domain `x` and green with
    /// domain `y`, over a bumpy height, so every preview has something to
    /// show and orientation can be told.
    fn material(grid: Grid) -> Material {
        let mut m = Material::new(grid);
        let color: Vec<Value> = (0..grid.len())
            .map(|i| {
                let c = grid.center(i);
                Value::Vector3(Vec3::new(c.x, c.y, 0.25))
            })
            .collect();
        m.set_param(
            Param::BaseColor,
            Channel::Map(grid.typed(param_port(Param::BaseColor), color).unwrap()),
        )
        .unwrap();
        let height: Vec<Value> = (0..grid.len())
            .map(|i| {
                let c: Vec2 = grid.center(i);
                Value::Scalar(0.02 * libm::sinf(core::f32::consts::TAU * 2.0 * c.x))
            })
            .collect();
        m.set_aux(
            Aux::Height,
            Channel::Map(grid.typed(PortType::Scalar, height).unwrap()),
        )
        .unwrap();
        m
    }

    #[test]
    fn base_color_has_the_grids_size_and_domain_y_up() {
        let m = material(unit_tile(16));
        let p = base_color(&m);
        assert_eq!((p.width, p.height), (16, 16));
        assert_eq!(p.pixels.len(), 256);
        // The top row is the largest domain y; the left column the smallest x.
        let (top, bottom) = (p.at(0, 0), p.at(0, 15));
        assert!(top[1] > bottom[1], "{top:?} over {bottom:?}");
        assert!(p.at(15, 8)[0] > p.at(0, 8)[0]);
        assert_eq!(p.at(3, 4)[2], 0.25);
    }

    #[test]
    fn tiling_repeats_the_picture() {
        let p = base_color(&material(unit_tile(8)));
        let t = tiled(&p, 3, 2);
        assert_eq!((t.width, t.height), (24, 16));
        assert_eq!(t.at(8 + 3, 8 + 5), p.at(3, 5));
        assert_eq!(t.at(23, 15), p.at(7, 7));
    }

    #[test]
    fn raking_light_is_deterministic_and_shows_relief() {
        let m = material(unit_tile(32));
        let a = raking(&m, 2.4, 0.3).expect("renders");
        assert_eq!((a.width, a.height), (32, 32));
        assert_eq!(a, raking(&m, 2.4, 0.3).unwrap(), "deterministic");
        assert!(
            a.pixels
                .iter()
                .flatten()
                .all(|c| c.is_finite() && *c >= 0.0)
        );
        // Under a low light a gray ground shows its bumps; flat, it shows
        // none.
        let spread = |mut m: Material, flatten: bool| {
            m.set_param(
                Param::BaseColor,
                Channel::Constant(Value::Vector3(Vec3::splat(0.5))),
            )
            .unwrap();
            if flatten {
                m.set_aux(Aux::Height, Channel::Constant(Value::Scalar(0.0)))
                    .unwrap();
            }
            let p = raking(&m, 2.4, 0.3).unwrap();
            let (lo, hi) = p
                .pixels
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), c| (l.min(c[0]), h.max(c[0])));
            hi - lo
        };
        assert!(spread(m.clone(), false) > 0.05, "relief varies the shade");
        assert!(spread(m.clone(), true) < 1e-6, "a flat ground is uniform");
        // Another light makes another picture.
        assert_ne!(a, raking(&m, 0.4, 0.3).unwrap());
    }

    #[test]
    fn mips_put_each_level_beside_the_last_at_full_size() {
        let m = material(unit_tile(16));
        let p = mips(&m, 3).expect("renders");
        assert_eq!((p.width, p.height), (48, 16));
        assert_eq!(p, mips(&m, 3).unwrap(), "deterministic");
        // Level 0 is the base color; the coarser levels are blockier.
        let base = base_color(&m);
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(p.at(x, y), base.at(x, y));
            }
        }
        assert_eq!(p.at(16, 0), p.at(17, 0), "level 1 repeats texels in pairs");
        // Zero levels still shows the base.
        assert_eq!(mips(&m, 0).unwrap().width, 16);
    }

    #[test]
    fn contact_sheets_lay_out_on_a_grid_with_gaps() {
        let a = Picture::filled(4, 2, [1.0; 3]);
        let b = Picture::filled(2, 3, [0.5; 3]);
        let sheet = contact_sheet(&[a.clone(), b.clone(), a.clone()], 2, 1);
        // Two columns of the widest (4), two rows of the tallest (3).
        assert_eq!((sheet.width, sheet.height), (2 * 4 + 3, 2 * 3 + 3));
        assert_eq!(sheet.at(1, 1), [1.0; 3], "the first picture");
        assert_eq!(sheet.at(1 + 5, 1), [0.5; 3], "the second, a gap over");
        assert_eq!(sheet.at(0, 0), [0.02; 3], "the ground shows in the gap");
        let empty = contact_sheet(&[], 3, 2);
        assert_eq!((empty.width, empty.height), (11, 5));
    }

    #[test]
    fn pictures_encode_as_srgb_bytes() {
        let p = Picture::filled(2, 1, [0.0, 1.0, 2.0]);
        // Out-of-range values clamp; linear 0 and 1 map to 0 and 255.
        assert_eq!(p.srgb8(), [0, 255, 255, 0, 255, 255]);
        let mid = Picture::filled(1, 1, [0.5; 3]).srgb8();
        assert!((185..=190).contains(&mid[0]), "{}", mid[0]);
    }

    #[test]
    fn raking_honors_bound_geometry_normal_over_height() {
        let g = unit_tile(16);
        let mut flat_with_normal = Material::new(g);
        flat_with_normal
            .set_param(
                Param::BaseColor,
                Channel::Constant(Value::Vector3(Vec3::splat(0.5))),
            )
            .unwrap();
        // Flat height (0 everywhere), but tilted GeometryNormal tilted toward +X.
        let tilted: Vec<Value> = (0..g.len())
            .map(|i| {
                let c = g.center(i);
                let tilt = 0.5 * libm::sinf(core::f32::consts::TAU * c.x);
                Value::Vector3(Vec3::new(tilt, 0.0, 1.0).normalize())
            })
            .collect();
        flat_with_normal
            .set_param(
                Param::GeometryNormal,
                Channel::Map(g.typed(param_port(Param::GeometryNormal), tilted).unwrap()),
            )
            .unwrap();
        let lit = raking(&flat_with_normal, 0.0, 0.3).expect("renders");
        let (lo, hi) = lit
            .pixels
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), c| (l.min(c[0]), h.max(c[0])));
        assert!(
            hi - lo > 0.1,
            "bound GeometryNormal must drive shading even when height is flat: spread {}",
            hi - lo
        );

        // A bumpy height with flat +Z GeometryNormal bound renders flat (honoring GeometryNormal).
        let mut bumpy_with_flat_normal = material(g);
        bumpy_with_flat_normal
            .set_param(
                Param::BaseColor,
                Channel::Constant(Value::Vector3(Vec3::splat(0.5))),
            )
            .unwrap();
        bumpy_with_flat_normal
            .set_param(
                Param::GeometryNormal,
                Channel::Constant(Value::Vector3(Vec3::Z)),
            )
            .unwrap();
        let flat_lit = raking(&bumpy_with_flat_normal, 2.4, 0.3).expect("renders");
        let (lo, hi) = flat_lit
            .pixels
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), c| (l.min(c[0]), h.max(c[0])));
        assert!(
            hi - lo < 1e-6,
            "bound flat GeometryNormal overrides height-derived normals: spread {}",
            hi - lo
        );
    }

    #[test]
    fn typed_raster_previewers_render_every_port_type_deterministically() {
        let g = unit_tile(8);

        // Normalized scalar/height: range [-2, 6] maps to [0, 1], with +y up.
        let scalar_vals: Vec<Value> = (0..g.len())
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small test grid")]
                let t = i as f32 / (g.len() - 1) as f32;
                Value::Scalar(-2.0 + 8.0 * t)
            })
            .collect();
        let height = g.typed(PortType::Scalar, scalar_vals).unwrap();
        let hp = raster(&height);
        assert_eq!(hp, scalar_normalized(&height));
        // Texel 0 is bottom-left (row 7, x 0) -> value -2.0 -> 0.0.
        assert_eq!(hp.at(0, 7), [0.0; 3]);
        // Last texel is top-right (row 0, x 7) -> value 6.0 -> 1.0.
        assert_eq!(hp.at(7, 0), [1.0; 3]);

        // Constant scalar renders as mid-gray 0.5.
        let flat = g
            .typed(PortType::Scalar, vec![Value::Scalar(42.0); g.len()])
            .unwrap();
        assert_eq!(scalar_normalized(&flat).at(0, 0), [0.5; 3]);

        // Mask does NOT rescale: constant 0.25 stays 0.25.
        let msk = g
            .typed(PortType::Mask, vec![Value::Scalar(0.25); g.len()])
            .unwrap();
        assert_eq!(raster(&msk), mask(&msk));
        assert_eq!(raster(&msk).at(0, 0), [0.25; 3]);

        // Normal RGB maps +Z to [0.5, 0.5, 1.0] and +X to [1.0, 0.5, 0.5].
        let mut nvals = vec![Value::Vector3(Vec3::Z); g.len()];
        nvals[0] = Value::Vector3(Vec3::X);
        let nrm = g.typed(param_port(Param::GeometryNormal), nvals).unwrap();
        let np = raster(&nrm);
        assert_eq!(np, normal(&nrm));
        assert_eq!(np.at(0, 7), [1.0, 0.5, 0.5]);
        assert_eq!(np.at(1, 7), [0.5, 0.5, 1.0]);

        // False-color ID palette: 0 is neutral dark charcoal; distinct IDs differ.
        let ids: Vec<Value> = (0..g.len())
            .map(|i| {
                #[expect(clippy::cast_possible_truncation, reason = "small test grid")]
                Value::Id((i % 4) as u32)
            })
            .collect();
        let id_raster = g.typed(PortType::Id, ids).unwrap();
        let ip = raster(&id_raster);
        assert_eq!(ip, id_palette(&id_raster));
        assert_eq!(ip.at(0, 7), [0.08, 0.08, 0.08], "id 0 is charcoal");
        assert_ne!(ip.at(1, 7), ip.at(2, 7));
        assert_ne!(ip.at(2, 7), ip.at(3, 7));
        assert_eq!(ip.at(1, 7), ip.at(5, 7), "same id gets same color");

        // Channel previewer works on both bound maps and constants.
        let m = material(g);
        assert_eq!(
            channel(&m, ChannelId::Param(Param::BaseColor)),
            base_color(&m)
        );
        assert_eq!(
            channel(&m, ChannelId::Aux(Aux::Occlusion)).at(0, 0),
            [1.0; 3],
            "default occlusion is 1.0"
        );
    }

    #[test]
    fn diff_heatmap_highlights_differences_and_rejects_mismatches() {
        let g = unit_tile(8);
        let a = g
            .typed(PortType::Scalar, vec![Value::Scalar(0.2); g.len()])
            .unwrap();
        let mut b_vals = vec![Value::Scalar(0.2); g.len()];
        b_vals[0] = Value::Scalar(0.7); // diff = 0.5 at bottom-left (0, 7)
        let b = g.typed(PortType::Scalar, b_vals).unwrap();

        // Identical rasters render exact black.
        let zero = diff_heatmap(&a, &a, 0.0).expect("identical");
        assert!(zero.pixels.iter().all(|&p| p == [0.0; 3]));

        // Auto-scaled diff: matching texels are black, max-diff texel is hot.
        let auto = diff_heatmap(&a, &b, 0.0).expect("auto diff");
        assert_eq!(auto.at(1, 7), [0.0; 3]);
        assert_eq!(auto.at(0, 7), [1.0, 0.98, 0.85]);

        // Fixed scale: diff 0.5 / scale 1.0 -> mid ramp (t = 0.5).
        let fixed = diff_heatmap(&a, &b, 1.0).expect("fixed diff");
        assert_eq!(fixed.at(0, 7), [0.75, 0.10, 0.35]);

        // Categorical ID diff: equal -> black, different -> max heat.
        let id_a = g.typed(PortType::Id, vec![Value::Id(1); g.len()]).unwrap();
        let mut id_b_vals = vec![Value::Id(1); g.len()];
        id_b_vals[0] = Value::Id(2);
        let id_b = g.typed(PortType::Id, id_b_vals).unwrap();
        let id_diff = diff_heatmap(&id_a, &id_b, 0.0).expect("id diff");
        assert_eq!(id_diff.at(1, 7), [0.0; 3]);
        assert_eq!(id_diff.at(0, 7), [1.0, 0.98, 0.85]);

        // Mismatched sizes, mismatched storage kinds, and invalid scales fail.
        let small = unit_tile(4)
            .typed(PortType::Scalar, vec![Value::Scalar(0.0); 16])
            .unwrap();
        assert_eq!(
            diff_heatmap(&a, &small, 0.0),
            Err(MaterialError::GridMismatch)
        );
        assert_eq!(
            diff_heatmap(&a, &id_a, 0.0),
            Err(MaterialError::GridMismatch)
        );
        assert_eq!(
            diff_heatmap(&a, &b, -1.0),
            Err(MaterialError::InvalidParameter("scale"))
        );
        assert_eq!(
            diff_heatmap(&a, &b, f32::NAN),
            Err(MaterialError::InvalidParameter("scale"))
        );
    }
}
