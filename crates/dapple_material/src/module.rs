// Copyright 2026 the Dapple Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Parameterized material modules.
//!
//! A [`Module`] publishes an [`Interface`] independent of how it is built:
//!
//! - a versioned identity ([`ModuleId`]);
//! - typed **parameters** with units, ranges and defaults ([`ParamDecl`]),
//!   so an oak board exposes board width, grain scale and seed, not
//!   `warp_17.amount`;
//! - **inputs**: materials, maps and host-resolved resources
//!   ([`InputDecl`]);
//! - named, typed **outputs** ([`OutputDecl`]).
//!
//! **Instantiation** ([`Context::instantiate`]) binds parameters and inputs
//! explicitly ([`Bind`]), checks them against the interface (unknown names,
//! wrong kinds and out-of-range values are errors, not clamps), fills
//! defaults, resolves resources through the host, and checks the outputs
//! the body returns, including that every material output keeps its
//! tiling promise ([`crate::Tiling`]): a seam along a promised axis is an
//! error, not a surprise in a render. Modules instantiate modules the same way, so an
//! instance has a **path** (`wall/glaze`), and its seeds derive from that
//! path and its `seed` parameter ([`Args::seed`]): two instances of one
//! module differ, and one instance keeps its randomness however its
//! siblings change.
//!
//! **Diagnostics keep the module boundary.** Material operations run inside
//! a module record their reports with [`Context::record`]; each
//! [`Entry`] names the instance path and module that made it, even though
//! the result is one flat material. The module body is Rust (a builder,
//! identified by its [`ModuleId`] as a registered function is by its name);
//! what it builds, and every instance's arguments, are inspectable values.
//!
//! **Reuse is opt-in.** A context with an [`InstanceCache`] attached
//! ([`Context::with_cache`]) hands back an instance's kept result, and
//! replays its diagnostics, when the instance's arguments are exactly those
//! of an earlier one; nested instances are kept and found the same way.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use dapple_field::hash::hash;
use dapple_field::scoped::name_word;
use dapple_field::{Edge, PortType, SampleImage, SamplePolicy};
use dapple_raster::typed::TypedRaster;
use glam::Vec3;

pub use crate::cache::{CacheStats, InstanceCache, ModuleStats};
use crate::cache::{Key, Resolution};
use crate::material::{Grid, Material, MaterialError};
use crate::report::Report;
use crate::resource::{self, Resolved, ResourceError, ResourceHost, ResourceRef, ResourceRequest};

/// A module's versioned identity. A new version is a new module: instances
/// name the version they were written against.
///
/// Names are borrowed for modules compiled into the program and owned for
/// modules loaded as data (packages). Identities order by name, then
/// version.
#[derive(Clone, Debug, Eq, PartialEq, Hash, PartialOrd, Ord)]
pub struct ModuleId {
    /// The module's stable name, such as `"dapple_library.mortar"`.
    pub name: Cow<'static, str>,
    /// Its interface and behavior version.
    pub version: u32,
}

impl ModuleId {
    /// The identity `name@version`.
    #[must_use]
    pub const fn new(name: &'static str, version: u32) -> Self {
        Self {
            name: Cow::Borrowed(name),
            version,
        }
    }
}

impl fmt::Display for ModuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.version)
    }
}

/// A parameter's physical unit.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Unit {
    /// Dimensionless.
    None,
    /// Meters.
    Meters,
    /// A fraction in `[0, 1]`: of coverage, of an area.
    Fraction,
    /// Radians.
    Radians,
}

/// A parameter's type.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ParamKind {
    /// A real number in `range`, in `unit`.
    Scalar {
        /// The unit.
        unit: Unit,
        /// The allowed values, inclusive.
        range: [f32; 2],
    },
    /// A linear Rec. 709 color, each component in `[0, 1]`.
    Color,
    /// A count in `range`, inclusive.
    Integer {
        /// The allowed values.
        range: [u32; 2],
    },
    /// A seed, mixed with the instance path.
    Seed,
    /// A switch.
    Flag,
}

/// A parameter value.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ParamValue {
    /// For [`ParamKind::Scalar`].
    Scalar(f32),
    /// For [`ParamKind::Color`].
    Color(Vec3),
    /// For [`ParamKind::Integer`].
    Integer(u32),
    /// For [`ParamKind::Seed`].
    Seed(u64),
    /// For [`ParamKind::Flag`].
    Flag(bool),
}

impl ParamValue {
    /// Checks the value against `kind`: its type, and its range.
    ///
    /// # Errors
    ///
    /// What is wrong: `"wrong kind"` or `"out of range"`.
    pub fn fits(self, kind: ParamKind) -> Result<(), &'static str> {
        match (self, kind) {
            (Self::Scalar(v), ParamKind::Scalar { range, .. }) => {
                if v.is_finite() && v >= range[0] && v <= range[1] {
                    Ok(())
                } else {
                    Err("out of range")
                }
            }
            (Self::Color(c), ParamKind::Color) => {
                if c.is_finite() && c.min_element() >= 0.0 && c.max_element() <= 1.0 {
                    Ok(())
                } else {
                    Err("out of range")
                }
            }
            (Self::Integer(v), ParamKind::Integer { range }) => {
                if v >= range[0] && v <= range[1] {
                    Ok(())
                } else {
                    Err("out of range")
                }
            }
            (Self::Seed(_), ParamKind::Seed) | (Self::Flag(_), ParamKind::Flag) => Ok(()),
            _ => Err("wrong kind"),
        }
    }

    fn words(self, w: &mut Vec<u64>) {
        match self {
            Self::Scalar(v) => w.extend([1, u64::from(v.to_bits())]),
            Self::Color(c) => w.extend([
                2,
                u64::from(c.x.to_bits()),
                u64::from(c.y.to_bits()),
                u64::from(c.z.to_bits()),
            ]),
            Self::Integer(v) => w.extend([3, u64::from(v)]),
            Self::Seed(v) => w.extend([4, v]),
            Self::Flag(v) => w.extend([5, u64::from(v)]),
        }
    }
}

/// A declared parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamDecl {
    /// Its name, unique in the interface.
    pub name: Cow<'static, str>,
    /// Its type, unit and range.
    pub kind: ParamKind,
    /// Its value when an instance does not bind it.
    pub default: ParamValue,
    /// What it means.
    pub doc: Cow<'static, str>,
}

/// What an input holds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InputKind {
    /// A material on the context's grid.
    Material,
    /// A typed map on the context's grid.
    Map(PortType),
    /// A host-resolved resource.
    Resource(ResourceRequest),
}

/// A declared input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDecl {
    /// Its name, unique in the interface.
    pub name: Cow<'static, str>,
    /// What it holds.
    pub kind: InputKind,
    /// Whether an instance must bind it.
    pub required: bool,
    /// What it means.
    pub doc: Cow<'static, str>,
}

impl InputDecl {
    /// Checks whether `input` matches this declaration's kind and `grid`
    /// without resolving resources through a host.
    ///
    /// Useful when staging bindings before execution (for example in an
    /// incremental session); full boundary validation including required
    /// presence and host resource resolution is [`Self::validate`].
    ///
    /// # Errors
    ///
    /// [`ModuleErrorKind::InvalidInput`] if `input` has the wrong kind,
    /// wrong map port, or does not lie on `grid`.
    pub fn check_shape(&self, input: &Input, grid: Grid) -> Result<(), ModuleErrorKind> {
        let valid = match (input, self.kind) {
            (Input::Material(m), InputKind::Material) => m.grid() == grid,
            (Input::Map(r), InputKind::Map(port)) => r.port() == port && grid.holds(r),
            (Input::Resource(_), InputKind::Resource(_)) => true,
            _ => false,
        };
        if valid {
            Ok(())
        } else {
            Err(ModuleErrorKind::InvalidInput(self.name.to_string()))
        }
    }

    /// Validates a possibly-absent binding for this declaration against
    /// `grid` and `host`, resolving and checking any bound resource against
    /// its [`ResourceRequest`].
    ///
    /// Returns `Ok(Some(resolved))` when a resource input was bound and
    /// validated, or `Ok(None)` for a valid material, map, or absent optional
    /// input. Shared by [`Context::instantiate`] and incremental package
    /// sessions so boundary checks agree identically on missing inputs,
    /// grid/port mismatches, and bound resources (even when only read by
    /// inactive branches).
    ///
    /// # Errors
    ///
    /// [`ModuleErrorKind::MissingInput`], [`ModuleErrorKind::InvalidInput`],
    /// or [`ModuleErrorKind::Resource`].
    pub fn validate(
        &self,
        input: Option<&Input>,
        grid: Grid,
        host: &dyn ResourceHost,
    ) -> Result<Option<Resolved>, ModuleErrorKind> {
        match (input, self.kind) {
            (None, _) if self.required => Err(ModuleErrorKind::MissingInput(self.name.to_string())),
            (None, _) => Ok(None),
            (Some(Input::Material(m)), InputKind::Material) => {
                if m.grid() != grid {
                    return Err(ModuleErrorKind::InvalidInput(self.name.to_string()));
                }
                Ok(None)
            }
            (Some(Input::Map(r)), InputKind::Map(port)) => {
                if r.port() != port || !grid.holds(r) {
                    return Err(ModuleErrorKind::InvalidInput(self.name.to_string()));
                }
                Ok(None)
            }
            (Some(Input::Resource(reference)), InputKind::Resource(request)) => {
                let resolved = host.resolve(reference).map_err(ModuleErrorKind::Resource)?;
                resource::check(reference, request, &resolved)
                    .map_err(ModuleErrorKind::Resource)?;
                Ok(Some(resolved))
            }
            _ => Err(ModuleErrorKind::InvalidInput(self.name.to_string())),
        }
    }
}

/// What an output holds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OutputKind {
    /// A material.
    Material,
    /// A typed map.
    Map(PortType),
}

/// A declared output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputDecl {
    /// Its name, unique in the interface.
    pub name: Cow<'static, str>,
    /// What it holds.
    pub kind: OutputKind,
    /// What it means.
    pub doc: Cow<'static, str>,
}

/// A module's public interface.
#[derive(Clone, Debug, PartialEq)]
pub struct Interface {
    /// The module's identity.
    pub id: ModuleId,
    /// What the module makes.
    pub doc: Cow<'static, str>,
    /// Parameters.
    pub params: Vec<ParamDecl>,
    /// Inputs.
    pub inputs: Vec<InputDecl>,
    /// Outputs.
    pub outputs: Vec<OutputDecl>,
}

/// A value bound to an input.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// A material.
    Material(Material),
    /// A typed map.
    Map(TypedRaster),
    /// A logical resource, for the host to resolve.
    Resource(ResourceRef),
}

/// A value a module produced.
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// A material.
    Material(Material),
    /// A typed map.
    Map(TypedRaster),
}

/// A module's outputs, by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outputs {
    entries: Vec<(Cow<'static, str>, Output)>,
}

impl Outputs {
    /// No outputs yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Adds output `name`.
    #[must_use]
    pub fn with(mut self, name: impl Into<Cow<'static, str>>, output: Output) -> Self {
        self.entries.push((name.into(), output));
        self
    }

    /// Output `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Output> {
        self.entries.iter().find(|(n, _)| n == name).map(|(_, o)| o)
    }

    /// Material output `name`.
    #[must_use]
    pub fn material(&self, name: &str) -> Option<&Material> {
        match self.get(name) {
            Some(Output::Material(m)) => Some(m),
            _ => None,
        }
    }

    /// Takes material output `name`.
    #[must_use]
    pub fn take_material(&mut self, name: &str) -> Option<Material> {
        let i = self
            .entries
            .iter()
            .position(|(n, o)| n == name && matches!(o, Output::Material(_)))?;
        match self.entries.remove(i).1 {
            Output::Material(m) => Some(m),
            Output::Map(_) => unreachable!("matched above"),
        }
    }

    /// Map output `name`.
    #[must_use]
    pub fn map(&self, name: &str) -> Option<&TypedRaster> {
        match self.get(name) {
            Some(Output::Map(m)) => Some(m),
            _ => None,
        }
    }

    /// Every output, by name, in the order they were added.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Output)> + '_ {
        self.entries.iter().map(|(n, o)| (n.as_ref(), o))
    }
}

/// An instance's explicit bindings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bind {
    params: Vec<(String, ParamValue)>,
    inputs: Vec<(String, Input)>,
}

impl Bind {
    /// No bindings: every parameter at its default.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds parameter `name`.
    #[must_use]
    pub fn param(mut self, name: &str, value: ParamValue) -> Self {
        self.params.push((name.into(), value));
        self
    }

    /// Binds scalar parameter `name`.
    #[must_use]
    pub fn scalar(self, name: &str, value: f32) -> Self {
        self.param(name, ParamValue::Scalar(value))
    }

    /// Binds color parameter `name`.
    #[must_use]
    pub fn color(self, name: &str, value: Vec3) -> Self {
        self.param(name, ParamValue::Color(value))
    }

    /// Binds integer parameter `name`.
    #[must_use]
    pub fn integer(self, name: &str, value: u32) -> Self {
        self.param(name, ParamValue::Integer(value))
    }

    /// Binds the `seed` parameter.
    #[must_use]
    pub fn seed(self, value: u64) -> Self {
        self.param("seed", ParamValue::Seed(value))
    }

    /// Binds flag parameter `name`.
    #[must_use]
    pub fn flag(self, name: &str, value: bool) -> Self {
        self.param(name, ParamValue::Flag(value))
    }

    /// Binds input `name`.
    #[must_use]
    pub fn input(mut self, name: &str, input: Input) -> Self {
        self.inputs.push((name.into(), input));
        self
    }

    /// Binds material input `name`.
    #[must_use]
    pub fn material(self, name: &str, material: Material) -> Self {
        self.input(name, Input::Material(material))
    }

    /// Parameter bindings in the order added.
    pub fn params(&self) -> impl Iterator<Item = (&str, ParamValue)> + '_ {
        self.params.iter().map(|(n, v)| (n.as_str(), *v))
    }

    /// Input bindings in the order added.
    pub fn inputs(&self) -> impl Iterator<Item = (&str, &Input)> + '_ {
        self.inputs.iter().map(|(n, i)| (n.as_str(), i))
    }
}

/// A resolved input.
#[derive(Clone, Debug, PartialEq)]
enum Bound {
    Material(Material),
    Map(TypedRaster),
    Resource(ResourceRef, Resolved),
}

/// An instance's checked arguments, as its body sees them.
#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    params: Vec<(Cow<'static, str>, ParamValue)>,
    inputs: Vec<(Cow<'static, str>, Option<Bound>)>,
    seed: u64,
    fingerprint: u64,
}

impl Args {
    /// Parameter `name`, of whatever kind.
    ///
    /// # Panics
    ///
    /// When the interface declares no parameter `name`: a bug in the
    /// module, not in the instance.
    #[must_use]
    pub fn param(&self, name: &str) -> ParamValue {
        self.params
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
            .unwrap_or_else(|| panic!("the interface declares no parameter {name:?}"))
    }

    /// Scalar parameter `name`.
    ///
    /// # Panics
    ///
    /// When the interface declares no scalar parameter `name`: a bug in the
    /// module, not in the instance.
    #[must_use]
    pub fn scalar(&self, name: &str) -> f32 {
        match self.param(name) {
            ParamValue::Scalar(v) => v,
            other => panic!("{name:?} is {other:?}, not a scalar"),
        }
    }

    /// Color parameter `name`.
    ///
    /// # Panics
    ///
    /// As [`Self::scalar`].
    #[must_use]
    pub fn color(&self, name: &str) -> Vec3 {
        match self.param(name) {
            ParamValue::Color(v) => v,
            other => panic!("{name:?} is {other:?}, not a color"),
        }
    }

    /// Integer parameter `name`.
    ///
    /// # Panics
    ///
    /// As [`Self::scalar`].
    #[must_use]
    pub fn integer(&self, name: &str) -> u32 {
        match self.param(name) {
            ParamValue::Integer(v) => v,
            other => panic!("{name:?} is {other:?}, not an integer"),
        }
    }

    /// Flag parameter `name`.
    ///
    /// # Panics
    ///
    /// As [`Self::scalar`].
    #[must_use]
    pub fn flag(&self, name: &str) -> bool {
        match self.param(name) {
            ParamValue::Flag(v) => v,
            other => panic!("{name:?} is {other:?}, not a flag"),
        }
    }

    /// A seed for `purpose`, derived from the instance path and the
    /// instance's `seed` parameter.
    #[must_use]
    pub fn seed(&self, purpose: &str) -> u64 {
        hash(self.seed, &[name_word(0x7365_6564, purpose)]) // "seed"
    }

    /// The same seed reduced to 32 bits, for field ops that take one.
    #[must_use]
    pub fn seed32(&self, purpose: &str) -> u64 {
        self.seed(purpose) & 0xffff_ffff
    }

    fn bound(&self, name: &str) -> Option<&Bound> {
        self.inputs
            .iter()
            .find(|(n, _)| n == name)
            .and_then(|(_, b)| b.as_ref())
    }

    /// Input `name` as it was bound, when bound, to pass on to a nested
    /// instance: a resource as its logical name, which the nested
    /// instance resolves again.
    #[must_use]
    pub fn input(&self, name: &str) -> Option<Input> {
        self.bound(name).map(|b| match b {
            Bound::Material(m) => Input::Material(m.clone()),
            Bound::Map(m) => Input::Map(m.clone()),
            Bound::Resource(r, _) => Input::Resource(r.clone()),
        })
    }

    /// Material input `name`, when bound.
    #[must_use]
    pub fn material(&self, name: &str) -> Option<&Material> {
        match self.bound(name) {
            Some(Bound::Material(m)) => Some(m),
            _ => None,
        }
    }

    /// Map input `name`, when bound.
    #[must_use]
    pub fn map(&self, name: &str) -> Option<&TypedRaster> {
        match self.bound(name) {
            Some(Bound::Map(m)) => Some(m),
            _ => None,
        }
    }

    /// Resource input `name`, resolved, when bound.
    #[must_use]
    pub fn resource(&self, name: &str) -> Option<&Resolved> {
        match self.bound(name) {
            Some(Bound::Resource(_, r)) => Some(r),
            _ => None,
        }
    }

    /// Every resolved parameter `(name, value)` in interface order.
    pub fn params(&self) -> impl Iterator<Item = (&str, ParamValue)> + '_ {
        self.params.iter().map(|(n, v)| (n.as_ref(), *v))
    }

    /// Names of bound inputs in interface order.
    pub fn bound_inputs(&self) -> impl Iterator<Item = &str> + '_ {
        self.inputs
            .iter()
            .filter_map(|(n, b)| b.as_ref().map(|_| n.as_ref()))
    }

    /// A fingerprint of everything that decides the instance's result: the
    /// module identity and [definition](Module::definition_fingerprint),
    /// the context grid, every argument, and the instance seed. The seed comes from the instance path, so equal arguments at
    /// two paths have different fingerprints, as they draw different
    /// randomness, even for a module that never reads it.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}

/// The words of an edge policy; matched exhaustively so that a new policy
/// cannot share a word with an old one.
pub(crate) fn edge_word(edge: Edge) -> u64 {
    match edge {
        Edge::Wrap => 1,
        Edge::Clamp => 2,
    }
}

/// What makes an image sample differently besides its texels: their type,
/// the sampling policy, edge, origin, and every level's size and texel
/// size.
fn image_words(image: &SampleImage, words: &mut Vec<u64>) {
    words.push(image.port().word());
    words.push(match image.policy() {
        SamplePolicy::Linear => 1,
        SamplePolicy::Nearest => 2,
    });
    words.push(edge_word(image.edge()));
    words.extend([
        u64::from(image.origin().x.to_bits()),
        u64::from(image.origin().y.to_bits()),
        image.levels().len() as u64,
    ]);
    for level in image.levels() {
        words.extend([
            u64::from(level.width()),
            u64::from(level.height()),
            u64::from(level.texel().x.to_bits()),
            u64::from(level.texel().y.to_bits()),
        ]);
    }
}

/// Why an instantiation failed.
#[derive(Clone, Debug, PartialEq)]
pub enum ModuleErrorKind {
    /// A binding names no parameter or input of the interface.
    Unknown(String),
    /// A parameter value has the wrong kind or is out of range.
    InvalidParam {
        /// The parameter.
        name: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A required input is not bound.
    MissingInput(String),
    /// An input holds the wrong kind of value or is off the grid.
    InvalidInput(String),
    /// A resource could not be resolved or does not fit.
    Resource(ResourceError),
    /// The body did not produce a declared output, or produced one of the
    /// wrong kind, or one that does not hold what the interface says.
    Output(String),
    /// A material operation in the body failed.
    Material(MaterialError),
    /// A material output breaks its tiling promise: a map has a seam
    /// along an axis the material says it tiles along.
    Seam {
        /// The output.
        output: String,
        /// The channel's name.
        channel: &'static str,
        /// What the seam measurement found.
        seam: dapple_raster::seam::Seam,
    },
    /// Something else in the body failed.
    Body(&'static str),
}

/// An instantiation failure, at an instance path.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleError {
    /// Where: the instance path.
    pub path: String,
    /// What.
    pub kind: Box<ModuleErrorKind>,
}

impl ModuleError {
    /// A failure of kind `kind` in the body, at no path yet; the context
    /// adds the path.
    #[must_use]
    pub fn body(kind: ModuleErrorKind) -> Self {
        Self {
            path: String::new(),
            kind: Box::new(kind),
        }
    }
}

impl From<MaterialError> for ModuleError {
    fn from(e: MaterialError) -> Self {
        Self::body(ModuleErrorKind::Material(e))
    }
}

impl From<dapple_raster::RasterError> for ModuleError {
    fn from(e: dapple_raster::RasterError) -> Self {
        Self::body(ModuleErrorKind::Material(MaterialError::Raster(e)))
    }
}

impl From<dapple_raster::typed::TypedError> for ModuleError {
    fn from(e: dapple_raster::typed::TypedError) -> Self {
        Self::body(ModuleErrorKind::Material(MaterialError::Typed(e)))
    }
}

impl From<dapple_field::scoped::ContractError> for ModuleError {
    fn from(e: dapple_field::scoped::ContractError) -> Self {
        Self::body(ModuleErrorKind::Material(MaterialError::Contract(e)))
    }
}

impl fmt::Display for ModuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.path)?;
        match &*self.kind {
            ModuleErrorKind::Unknown(n) => write!(f, "nothing named {n:?}"),
            ModuleErrorKind::InvalidParam { name, reason } => write!(f, "{name:?}: {reason}"),
            ModuleErrorKind::MissingInput(n) => write!(f, "input {n:?} is required"),
            ModuleErrorKind::InvalidInput(n) => write!(f, "input {n:?} does not fit"),
            ModuleErrorKind::Resource(e) => e.fmt(f),
            ModuleErrorKind::Output(n) => write!(f, "output {n:?} missing or mistyped"),
            ModuleErrorKind::Material(e) => e.fmt(f),
            ModuleErrorKind::Seam {
                output,
                channel,
                seam,
            } => write!(
                f,
                "output {output:?} promises to tile but {channel} has a seam along {:?} (ratio {})",
                seam.axis, seam.ratio
            ),
            ModuleErrorKind::Body(what) => f.write_str(what),
        }
    }
}

impl core::error::Error for ModuleError {}

/// A material module: see the [module docs](self).
///
/// A body's result must be a function of its [`Args`], its context's grid
/// and its instance path, and of nothing else: [`Args::fingerprint`] stands
/// for all of them, and an [`InstanceCache`] hands back kept results by
/// them.
pub trait Module: Send + Sync {
    /// The public interface.
    fn interface(&self) -> Interface;

    /// A fingerprint of whatever decides the body's behavior that its
    /// [`ModuleId`] does not name; part of every instance's
    /// [`Args::fingerprint`].
    ///
    /// A module compiled into the program is its code, which its identity
    /// names, and keeps the default, 0. A module defined by data (a
    /// compiled package) returns a fingerprint of that data, including the
    /// definitions of the modules it instantiates, so that two definitions
    /// under one name and version never share a fingerprint.
    fn definition_fingerprint(&self) -> u64 {
        0
    }

    /// Builds the outputs from checked arguments, in `cx`.
    ///
    /// # Errors
    ///
    /// [`ModuleError`] when a nested instantiation or an operation fails.
    fn build(&self, cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError>;
}

/// What happened in an instance.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The instance was built with arguments of this fingerprint.
    Instantiated {
        /// [`Args::fingerprint`].
        fingerprint: u64,
    },
    /// A material operation ran in the instance's body.
    Operation(Report),
    /// The instance was not made: its parent skipped it, as its own
    /// arguments asked (a package step whose guard does not hold). It has
    /// no arguments, no outputs and no cache entry.
    Skipped,
}

/// One diagnostic, attributed to the instance that made it.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// The instance path, such as `"wall/glaze"`.
    pub path: String,
    /// The module of that instance.
    pub module: ModuleId,
    /// What happened.
    pub event: Event,
}

/// Every diagnostic of a build, in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Diagnostics {
    /// The entries.
    pub entries: Vec<Entry>,
}

impl Diagnostics {
    /// The [`Args::fingerprint`] of the instance built at `path`, if any.
    #[must_use]
    pub fn fingerprint_at(&self, path: &str) -> Option<u64> {
        self.entries.iter().find_map(|e| match e.event {
            Event::Instantiated { fingerprint } if e.path == path => Some(fingerprint),
            _ => None,
        })
    }

    /// The instances built, as `(path, module)`, in order.
    pub fn instances(&self) -> impl Iterator<Item = (&str, &ModuleId)> + '_ {
        self.entries.iter().filter_map(|e| match e.event {
            Event::Instantiated { .. } => Some((e.path.as_str(), &e.module)),
            Event::Operation(_) | Event::Skipped => None,
        })
    }

    /// The instances skipped ([`Context::skip`]), as `(path, module)`, in
    /// order.
    pub fn skipped(&self) -> impl Iterator<Item = (&str, &ModuleId)> + '_ {
        self.entries.iter().filter_map(|e| match e.event {
            Event::Skipped => Some((e.path.as_str(), &e.module)),
            Event::Instantiated { .. } | Event::Operation(_) => None,
        })
    }

    /// The reports of operations run in the instance at `path` itself.
    pub fn reports_at<'a>(&'a self, path: &'a str) -> impl Iterator<Item = &'a Report> + 'a {
        self.entries.iter().filter_map(move |e| match &e.event {
            Event::Operation(r) if e.path == path => Some(r),
            _ => None,
        })
    }
}

impl fmt::Display for Diagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for e in &self.entries {
            match &e.event {
                Event::Instantiated { fingerprint } => {
                    writeln!(f, "{} = {} ({fingerprint:016x})", e.path, e.module)?;
                }
                Event::Operation(r) => writeln!(f, "{}: {r}", e.path)?,
                Event::Skipped => writeln!(f, "{} = {} skipped", e.path, e.module)?,
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Frame {
    path: String,
    module: ModuleId,
}

/// Where modules are instantiated: the grid they build on, the resource
/// host, the instance path, the diagnostics, and an optional
/// [`InstanceCache`].
pub struct Context<'a> {
    grid: Grid,
    host: &'a dyn ResourceHost,
    stack: Vec<Frame>,
    diagnostics: Diagnostics,
    cache: Option<&'a mut InstanceCache>,
    /// With a cache: every resource resolved so far, in order, so a kept
    /// result can record the ones resolved beneath it.
    resolutions: Vec<Resolution>,
}

impl fmt::Debug for Context<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("grid", &self.grid)
            .field("path", &self.path())
            .field("diagnostics", &self.diagnostics.entries.len())
            .field("cache", &self.cache)
            .finish_non_exhaustive()
    }
}

/// What a resource contributes to a fingerprint besides its name: the
/// host's content fingerprint of its texels, how they are sampled and how
/// its levels were reduced.
pub(crate) fn resource_words(resolved: &Resolved) -> Vec<u64> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "splitting the 128-bit fingerprint into its halves"
    )]
    let mut words = alloc::vec![resolved.content.0 as u64, (resolved.content.0 >> 64) as u64];
    // The same texels at another physical scale, sampled another way, or
    // reduced another way, give different results.
    image_words(&resolved.image, &mut words);
    words.extend(resolved.mips.fingerprint());
    words
}

impl<'a> Context<'a> {
    /// A context building on `grid`, resolving resources with `host`.
    #[must_use]
    pub fn new(grid: Grid, host: &'a dyn ResourceHost) -> Self {
        Self {
            grid,
            host,
            stack: Vec::new(),
            diagnostics: Diagnostics::default(),
            cache: None,
            resolutions: Vec::new(),
        }
    }

    /// The same context, reusing and keeping instance results in `cache`:
    /// see [`InstanceCache`]. What it builds is bit for bit what it builds
    /// without one, diagnostics included.
    #[must_use]
    pub fn with_cache(mut self, cache: &'a mut InstanceCache) -> Self {
        self.cache = Some(cache);
        self
    }

    /// The attached cache, if any.
    #[must_use]
    pub fn cache(&self) -> Option<&InstanceCache> {
        self.cache.as_deref()
    }

    /// The grid every material and map is on.
    #[must_use]
    pub const fn grid(&self) -> Grid {
        self.grid
    }

    /// The current instance path; empty at the top.
    #[must_use]
    pub fn path(&self) -> &str {
        self.stack.last().map_or("", |f| f.path.as_str())
    }

    /// The diagnostics so far.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// Number of diagnostic entries recorded so far.
    #[must_use]
    pub fn diagnostics_len(&self) -> usize {
        self.diagnostics.entries.len()
    }

    /// Removes and returns all diagnostic entries recorded since `start`.
    ///
    /// Used by graph executors that instantiate steps in dependency order
    /// and replay their diagnostics in canonical step order.
    pub fn take_diagnostics_since(&mut self, start: usize) -> Vec<Entry> {
        self.diagnostics.entries.split_off(start)
    }

    /// Appends `entries` to the context's diagnostics.
    pub fn push_diagnostics(&mut self, entries: impl IntoIterator<Item = Entry>) {
        self.diagnostics.entries.extend(entries);
    }

    /// Records `report` against the current instance, and returns the
    /// value it came with, so operations chain:
    /// `let m = cx.record(ops::coat(&m, &c)?);`.
    pub fn record<T>(&mut self, (value, report): (T, Report)) -> T {
        let module = self
            .stack
            .last()
            .map_or(ModuleId::new("", 0), |f| f.module.clone());
        self.diagnostics.entries.push(Entry {
            path: self.path().into(),
            module,
            event: Event::Operation(report),
        });
        value
    }

    /// The path of child `name` of the current instance.
    fn child(&self, name: &str) -> String {
        if self.path().is_empty() {
            String::from(name)
        } else {
            format!("{}/{name}", self.path())
        }
    }

    /// Records that the current instance did not make its child `name`, an
    /// instance of `module`, as its arguments asked: a step that runs only
    /// sometimes, skipped. Diagnostics then say what was left out
    /// ([`Diagnostics::skipped`]); nothing else changes.
    pub fn skip(&mut self, name: &str, module: ModuleId) {
        let path = self.child(name);
        self.diagnostics.entries.push(Entry {
            path,
            module,
            event: Event::Skipped,
        });
    }

    /// Instantiates `module` as `name` under the current instance, with
    /// `bind`'s arguments.
    ///
    /// With an [`InstanceCache`] attached, an instance whose arguments are
    /// exactly those of a kept result returns that result without running
    /// the body, and records the diagnostics the body recorded.
    ///
    /// # Errors
    ///
    /// [`ModuleError`] at the instance's path for a binding that does not
    /// fit the interface, a resource that does not resolve, a body that
    /// fails, or outputs that do not match the interface.
    pub fn instantiate(
        &mut self,
        module: &dyn Module,
        name: &str,
        bind: Bind,
    ) -> Result<Outputs, ModuleError> {
        self.instantiate_inspected(module, name, bind)
            .map(|(outputs, _)| outputs)
    }

    /// Like [`Self::instantiate`], also returning the checked [`Args`] that
    /// produced the outputs (whether built or returned from an attached
    /// [`InstanceCache`]).
    ///
    /// # Errors
    ///
    /// As [`Self::instantiate`].
    pub fn instantiate_inspected(
        &mut self,
        module: &dyn Module,
        name: &str,
        bind: Bind,
    ) -> Result<(Outputs, Args), ModuleError> {
        let interface = module.interface();
        let path = self.child(name);
        let fail = |kind| ModuleError {
            path: path.clone(),
            kind: Box::new(kind),
        };
        for (n, _) in &bind.params {
            if !interface.params.iter().any(|p| p.name == *n) {
                return Err(fail(ModuleErrorKind::Unknown(n.clone())));
            }
        }
        for (n, _) in &bind.inputs {
            if !interface.inputs.iter().any(|p| p.name == *n) {
                return Err(fail(ModuleErrorKind::Unknown(n.clone())));
            }
        }
        // The identity, and what the identity does not name: two package
        // definitions under one name and version build different results.
        let mut words = alloc::vec![
            name_word(1, &interface.id.name),
            u64::from(interface.id.version),
            module.definition_fingerprint(),
        ];
        // The context grid: the same arguments on another grid, or with
        // another edge, build another result even with no material input.
        let g = self.grid;
        words.extend([
            u64::from(g.width),
            u64::from(g.height),
            u64::from(g.origin.x.to_bits()),
            u64::from(g.origin.y.to_bits()),
            u64::from(g.texel.x.to_bits()),
            u64::from(g.texel.y.to_bits()),
            edge_word(g.edge),
        ]);
        let mut params = Vec::with_capacity(interface.params.len());
        let mut user_seed = 0;
        for decl in &interface.params {
            let value = bind
                .params
                .iter()
                .rev()
                .find(|(n, _)| *n == decl.name)
                .map_or(decl.default, |(_, v)| *v);
            value.fits(decl.kind).map_err(|reason| {
                fail(ModuleErrorKind::InvalidParam {
                    name: decl.name.to_string(),
                    reason,
                })
            })?;
            if let ParamValue::Seed(s) = value {
                user_seed = s;
            }
            words.push(name_word(2, &decl.name));
            value.words(&mut words);
            params.push((decl.name.clone(), value));
        }
        let mut inputs = Vec::with_capacity(interface.inputs.len());
        let resolved_before = self.resolutions.len();
        for decl in &interface.inputs {
            let given = bind
                .inputs
                .iter()
                .rev()
                .find(|(n, _)| *n == decl.name)
                .map(|(_, i)| i);
            let resolved_resource = decl.validate(given, self.grid, self.host).map_err(&fail)?;
            let bound = match (given, resolved_resource) {
                (None, _) => None,
                (Some(Input::Material(m)), _) => {
                    words.extend([name_word(3, &decl.name), m.digest()]);
                    Some(Bound::Material(m.clone()))
                }
                (Some(Input::Map(r)), _) => {
                    words.extend([name_word(3, &decl.name), r.digest()]);
                    Some(Bound::Map(r.clone()))
                }
                (Some(Input::Resource(reference)), Some(resolved)) => {
                    let resource = resource_words(&resolved);
                    words.push(name_word(3, &decl.name));
                    words.extend_from_slice(&resource);
                    if self.cache.is_some() {
                        self.resolutions.push((reference.clone(), resource));
                    }
                    Some(Bound::Resource(reference.clone(), resolved))
                }
                _ => unreachable!("InputDecl::validate verified input kind"),
            };
            inputs.push((decl.name.clone(), bound));
        }
        let mut seed_words: Vec<u64> = path.split('/').map(|s| name_word(4, s)).collect();
        seed_words.push(user_seed);
        let seed = hash(0x696e_7374, &seed_words); // "inst"
        // The seed comes from the instance path, so the same arguments at two
        // paths draw different randomness and must not share a fingerprint.
        words.push(seed);
        let fingerprint = hash(0x6172_6773, &words); // "args"

        let args = Args {
            params,
            inputs,
            seed,
            fingerprint,
        };

        // The instance's own resources are in its key; those resolved
        // beneath it are checked when it is found.
        let own = self.resolutions.len();
        let key = self
            .cache
            .is_some()
            .then(|| Key::new(path.clone(), interface.id.clone(), words));
        if let (Some(cache), Some(key)) = (self.cache.as_deref_mut(), &key) {
            let host = self.host;
            let hit = cache.lookup(key, |reference| {
                host.resolve(reference).ok().map(|r| resource_words(&r))
            });
            if let Some(hit) = hit {
                self.diagnostics.entries.extend(hit.entries);
                self.resolutions.extend(hit.resources);
                return Ok((hit.outputs, args));
            }
        }
        let first_entry = self.diagnostics.entries.len();
        self.diagnostics.entries.push(Entry {
            path: path.clone(),
            module: interface.id.clone(),
            event: Event::Instantiated {
                fingerprint: args.fingerprint,
            },
        });
        self.stack.push(Frame {
            path: path.clone(),
            module: interface.id.clone(),
        });
        let built = module.build(self, &args);
        self.stack.pop();
        let outputs = built.map_err(|mut e| {
            if e.path.is_empty() {
                e.path.clone_from(&path);
            }
            e
        })?;
        for decl in &interface.outputs {
            let ok = match (outputs.get(&decl.name), decl.kind) {
                (Some(Output::Material(m)), OutputKind::Material) => m.grid() == self.grid,
                (Some(Output::Map(r)), OutputKind::Map(port)) => {
                    r.port() == port && self.grid.holds(r)
                }
                _ => false,
            };
            if !ok {
                return Err(fail(ModuleErrorKind::Output(decl.name.to_string())));
            }
            if let Some(Output::Material(m)) = outputs.get(&decl.name)
                && let Err(e) = m.check_tiling()
            {
                return Err(fail(ModuleErrorKind::Seam {
                    output: decl.name.to_string(),
                    channel: e.channel.name(),
                    seam: e.seam,
                }));
            }
        }
        if let (Some(cache), Some(key)) = (self.cache.as_deref_mut(), key) {
            let mine = &self.resolutions[resolved_before..own];
            let mut beneath: Vec<Resolution> = Vec::new();
            for r in &self.resolutions[own..] {
                if !mine.contains(r) && !beneath.contains(r) {
                    beneath.push(r.clone());
                }
            }
            cache.store(
                key,
                outputs.clone(),
                self.diagnostics.entries[first_entry..].to_vec(),
                beneath,
            );
        }
        Ok((outputs, args))
    }

    /// The diagnostics, ending the context.
    #[must_use]
    pub fn into_diagnostics(self) -> Diagnostics {
        self.diagnostics
    }
}
