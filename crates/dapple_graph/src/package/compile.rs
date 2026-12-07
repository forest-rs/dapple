// Copyright 2026 the Dapple Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The execution artifact: a package checked against an engine and
//! resolved into a [`Module`].
//!
//! # Guarded steps
//!
//! A step with a `when` runs only where that flag expression holds; one
//! with an `unless`, only where it does not ([`super::source::Step`]). Each
//! is a **guard**: a condition's parsed expression and the value it must
//! have. Two guards with structurally identical typed expressions (ignoring
//! whitespace and redundant parentheses) are the same condition (compiled
//! once, and computed once per instance before its steps), so a `when` and
//! an `unless` of the same condition are its two sides.
//!
//! Compiling proves that nothing reads an output that might not exist. A
//! binding is read under the guards known to hold where it is read:
//!
//! - a step's inputs under the step's own guard, if it has one;
//! - a select's `then` under its condition, and its `else` under the
//!   condition's other side, besides what holds where the select is read;
//! - a step's `otherwise` under the other side of its guard (it is read
//!   exactly where the step does not run);
//! - the package's outputs under nothing.
//!
//! A guarded step's output can be read where its guard is among those, or
//! anywhere if the step's `otherwise` gives that output; anything else is
//! [`PackageError::MaybeSkipped`]. That is the whole rule: it compares
//! parsed syntax trees, never algebraic equivalence, so `moss > 0.0` and
//! `0.0 < moss` are two conditions, whereas `moss > 0.0` and `(moss>0.0)`
//! are one. It is sound because a condition is a pure function of the
//! package's arguments, computed once per instance.
//!
//! Conditions themselves always run. A guarded step's parameter
//! expressions run only where it does
//! ([`crate::logic::Builder::expression_when`]), so a value that would not
//! fit, or would stop the program, is no error where the step is skipped.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use crate::logic::{Builder as LogicBuilder, Program, Scratch, Type, Value};
use dapple_field::hash::hash;
use dapple_field::scoped::name_word;
use dapple_material::module::{
    Args, Bind, Context, InputKind, Interface, Module, ModuleError, ModuleErrorKind, ModuleId,
    OutputDecl, OutputKind, Outputs, ParamKind, ParamValue,
};
use dapple_material::resource::{NoResources, ResourceHost};
use dapple_material::{ChannelId, Grid, Tiling};

use super::PackageError;
use super::session::PackageSession;
use super::source::{
    BodyOutput, Capability, InputBinding, ModuleRef, OutputRef, Package, ParamBinding, Preset,
    Select, Step, unique,
};

/// Module-graph bodies ([`super::source::Body`]).
pub const GRAPH: &str = "dapple.graph";
/// Host-resolved resource inputs.
pub const RESOURCES: &str = "dapple.resources";
/// Output semantics checked on every instance.
pub const SEMANTICS: &str = "dapple.semantics";
/// Expression bindings ([`ParamBinding::Expr`]), in the language of
/// [`crate::logic`], at version 1; and, at version 2, guarded steps
/// ([`super::source::Step::when`], [`super::source::Step::unless`],
/// [`super::source::Step::otherwise`]) and selects
/// ([`super::source::Select`]).
pub const LOGIC: &str = "dapple.logic";
/// The version of [`LOGIC`] that guards and selects need.
pub const LOGIC_GUARDS: u32 = 2;

/// What an engine offers packages: modules by identity, and capabilities
/// by name and version.
///
/// [`Registry::new`] offers this crate's own capabilities ([`GRAPH`],
/// [`RESOURCES`] and [`SEMANTICS`] at version 1, [`LOGIC`] at
/// [`LOGIC_GUARDS`]) and no modules; a host registers the modules it links,
/// and may withdraw capabilities it cannot serve (an engine without an
/// image host has no resources).
#[derive(Clone)]
pub struct Registry {
    modules: Vec<Arc<dyn Module>>,
    capabilities: Vec<Capability>,
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry")
            .field(
                "modules",
                &self
                    .modules
                    .iter()
                    .map(|m| m.interface().id)
                    .collect::<Vec<_>>(),
            )
            .field("capabilities", &self.capabilities)
            .finish()
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    /// This crate's capabilities and no modules.
    #[must_use]
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            capabilities: alloc::vec![
                Capability::new(GRAPH, 1),
                Capability::new(RESOURCES, 1),
                Capability::new(SEMANTICS, 1),
                Capability::new(LOGIC, LOGIC_GUARDS),
            ],
        }
    }

    /// Registers `module`, replacing one of the same identity.
    #[must_use]
    pub fn with(mut self, module: Arc<dyn Module>) -> Self {
        let id = module.interface().id;
        self.modules.retain(|m| m.interface().id != id);
        self.modules.push(module);
        self
    }

    /// Offers `capability`, replacing another version of it.
    #[must_use]
    pub fn offer(mut self, capability: Capability) -> Self {
        self.capabilities.retain(|c| c.name != capability.name);
        self.capabilities.push(capability);
        self
    }

    /// Withdraws capability `name`.
    #[must_use]
    pub fn withdraw(mut self, name: &str) -> Self {
        self.capabilities.retain(|c| c.name != name);
        self
    }

    /// Every registered module, in registration order.
    pub fn modules(&self) -> impl Iterator<Item = &Arc<dyn Module>> + '_ {
        self.modules.iter()
    }

    /// The module `id` names, at exactly its version.
    #[must_use]
    pub fn module(&self, id: &ModuleRef) -> Option<&Arc<dyn Module>> {
        self.modules
            .iter()
            .find(|m| ModuleRef::of(&m.interface().id) == *id)
    }

    /// Checks that the engine offers `capability` at its version or later.
    ///
    /// # Errors
    ///
    /// [`PackageError::UnknownCapability`] or
    /// [`PackageError::CapabilityVersion`].
    pub fn supports(&self, capability: &Capability) -> Result<(), PackageError> {
        match self.capabilities.iter().find(|c| c.name == capability.name) {
            None => Err(PackageError::UnknownCapability(capability.clone())),
            Some(c) if c.version < capability.version => Err(PackageError::CapabilityVersion {
                required: capability.clone(),
                offered: c.version,
            }),
            Some(_) => Ok(()),
        }
    }

    /// Compiles `package` against this engine: see [`CompiledPackage`].
    ///
    /// # Errors
    ///
    /// A [`PackageError`] naming the first thing that does not check.
    pub fn compile(&self, package: &Package) -> Result<CompiledPackage, PackageError> {
        compile(self, package)
    }
}

#[derive(Clone, Debug)]
pub(super) enum Arg {
    Value(ParamValue),
    Param(String),
    /// A derived value: the program's deduplicated output `slot` and its
    /// index in `Logic::usages`.
    Derived {
        slot: usize,
        usage: usize,
    },
}

/// The type an expression has where it binds or reads a parameter of
/// `kind`, if expressions handle that kind.
const fn logic_type(kind: ParamKind) -> Option<Type> {
    match kind {
        ParamKind::Scalar { .. } => Some(Type::Scalar),
        ParamKind::Integer { .. } => Some(Type::Integer),
        ParamKind::Flag => Some(Type::Flag),
        ParamKind::Color | ParamKind::Seed => None,
    }
}

/// Failure attribution for one deduplicated output slot in
/// [`crate::logic::Program`].
///
/// Several usage sites (for example, a derived flag parameter and a guard over
/// the same expression) may share one program slot. A VM trap while evaluating
/// that slot attributes to the first usage that introduced it.
#[derive(Clone, Debug)]
pub(super) struct ExpressionSlot {
    /// The step of the first usage that created this slot; empty for a
    /// package output's `select`.
    pub(super) step: String,
    /// Failure label of the first usage that created this slot.
    pub(super) label: String,
}

/// Internal classification of one expression usage site.
#[derive(Clone, Debug)]
pub(super) enum UsageRole {
    /// Derives parameter `param` of `kind` on `step_index`.
    DerivedParam {
        param: String,
        kind: ParamKind,
        step_index: usize,
    },
    /// Guards `step_index` (`when` when `holds` is `true`, `unless` when
    /// `false`).
    StepGuard { holds: bool },
    /// Chooses between branches of a `select` on `target` (a step input, a
    /// step `otherwise`, or a package output when `step` is empty).
    SelectCondition { target: String },
}

impl UsageRole {
    pub(super) fn as_public(&self) -> ExpressionRole<'_> {
        match self {
            Self::DerivedParam { param, .. } => ExpressionRole::DerivedParam { param },
            Self::StepGuard { holds } => ExpressionRole::StepGuard { holds: *holds },
            Self::SelectCondition { target } => ExpressionRole::SelectCondition { target },
        }
    }
}

/// One usage site of a compiled [`crate::logic`] expression slot.
#[derive(Clone, Debug)]
pub(super) struct ExpressionUsage {
    /// Deduplicated output slot in [`Logic::program`].
    pub(super) slot: usize,
    /// The step it belongs to; empty for a package output's `select`.
    pub(super) step: String,
    /// What it is named by in failures and inspection: `"<parameter> = <source>"`,
    /// `"when = <source>"`, `"unless = <source>"`, or
    /// `"<target> = select when <source>"`.
    pub(super) label: String,
    /// Source text as written at this usage site.
    pub(super) source: String,
    /// How this usage consumes [`Self::slot`].
    pub(super) role: UsageRole,
}

/// A package's expressions, compiled into one program.
#[derive(Clone, Debug)]
pub(super) struct Logic {
    pub(super) program: Program,
    /// The package parameters the program reads, in argument order.
    pub(super) inputs: Vec<String>,
    /// One entry per deduplicated output slot in `program`.
    pub(super) slots: Vec<ExpressionSlot>,
    /// Every expression usage site in the package, referencing its `slot`.
    pub(super) usages: Vec<ExpressionUsage>,
}

fn failure_at(root_path: &str, step: &str, label: &str, reason: &'static str) -> ModuleError {
    ModuleError {
        path: match (root_path.is_empty(), step.is_empty()) {
            (_, true) => root_path.into(),
            (true, false) => step.into(),
            (false, false) => format!("{root_path}/{step}"),
        },
        kind: Box::new(ModuleErrorKind::InvalidParam {
            name: label.into(),
            reason,
        }),
    }
}

impl Logic {
    fn slot_failure(&self, root_path: &str, slot: usize, reason: &'static str) -> ModuleError {
        let s = &self.slots[slot];
        failure_at(root_path, &s.step, &s.label, reason)
    }

    /// Runs the logic program on `inputs` using `scratch` and checks that
    /// every derived parameter of an active step fits its declared range.
    pub(super) fn evaluate(
        &self,
        root_path: &str,
        scratch: &mut Scratch,
        inputs: &[Value],
        steps: &[CompiledStep],
    ) -> Result<Vec<Value>, ModuleError> {
        let values = self
            .program
            .run_with(scratch, inputs)
            .map_err(|e| match e.expression {
                Some(i) => self.slot_failure(root_path, i, e.kind.reason()),
                None => ModuleError::body(ModuleErrorKind::Body(e.kind.reason())),
            })?;
        let runs: Vec<bool> = steps
            .iter()
            .map(|s| {
                s.guard
                    .as_ref()
                    .is_none_or(|g| matches!(values[g.result], Value::Flag(v) if v == g.holds))
            })
            .collect();
        for usage in &self.usages {
            if let UsageRole::DerivedParam {
                kind, step_index, ..
            } = usage.role
                && runs[step_index]
            {
                let pv = match values[usage.slot] {
                    Value::Scalar(x) => ParamValue::Scalar(x),
                    Value::Integer(x) => ParamValue::Integer(x),
                    Value::Flag(x) => ParamValue::Flag(x),
                };
                pv.fits(kind)
                    .map_err(|reason| failure_at(root_path, &usage.step, &usage.label, reason))?;
            }
        }
        Ok(values)
    }
}

/// A package's expressions as they are added, compiled into one program at
/// the end. Begun at the first: a package without expressions does no work
/// for them.
struct Draft<'a> {
    interface: &'a Interface,
    builder: Option<(LogicBuilder, Vec<String>)>,
    slots: Vec<ExpressionSlot>,
    usages: Vec<ExpressionUsage>,
}

impl Draft<'_> {
    fn builder(&mut self) -> Result<&mut LogicBuilder, PackageError> {
        if self.builder.is_none() {
            // Expressions read the package's scalars, integers and flags,
            // in the interface's order.
            let mut b = LogicBuilder::new();
            let mut inputs = Vec::new();
            for p in &self.interface.params {
                if let Some(t) = logic_type(p.kind) {
                    b.input(&p.name, t).map_err(PackageError::Logic)?;
                    inputs.push(p.name.to_string());
                }
            }
            self.builder = Some((b, inputs));
        }
        Ok(&mut self.builder.as_mut().expect("begun").0)
    }

    /// Registers a condition usage (`when`, `unless`, or `select`), deduplicating
    /// its compiled [`crate::logic::Program`] slot by parsed and type-checked
    /// syntax tree while always recording a distinct usage entry.
    ///
    /// Returns `(slot, usage_index)`.
    fn condition(
        &mut self,
        step: &str,
        name: &str,
        label: String,
        source: &str,
        role: UsageRole,
    ) -> Result<(usize, usize), PackageError> {
        let (slot, added) = self
            .builder()?
            .expression_unique(source, Type::Flag)
            .map_err(|error| expression_error(step, name, source, error))?;
        if added {
            self.slots.push(ExpressionSlot {
                step: step.into(),
                label: label.clone(),
            });
        }
        let usage = self.usages.len();
        self.usages.push(ExpressionUsage {
            slot,
            step: step.into(),
            label,
            source: source.into(),
            role,
        });
        Ok((slot, usage))
    }

    /// Registers a derived parameter expression usage. Unguarded parameters
    /// share a deduplicated slot with any structurally identical unconditioned
    /// expression of the same type; guarded parameters remain conditioned on
    /// their step's guard so they never evaluate or trap when the step is
    /// skipped.
    ///
    /// Returns `(slot, usage_index)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper recording every field of a derived parameter usage"
    )]
    fn derived_param(
        &mut self,
        step: &str,
        step_index: usize,
        param: &str,
        kind: ParamKind,
        ty: Type,
        source: &str,
        guard: Option<&Guard>,
    ) -> Result<(usize, usize), PackageError> {
        let label = format!("{param} = {source}");
        let (slot, added) = match guard {
            None => self
                .builder()?
                .expression_unique(source, ty)
                .map_err(|error| expression_error(step, param, source, error))?,
            // Computed only where the step runs.
            Some(g) => (
                self.builder()?
                    .expression_when(source, ty, g.result, g.holds)
                    .map_err(|error| expression_error(step, param, source, error))?,
                true,
            ),
        };
        if added {
            self.slots.push(ExpressionSlot {
                step: step.into(),
                label: label.clone(),
            });
        }
        let usage = self.usages.len();
        self.usages.push(ExpressionUsage {
            slot,
            step: step.into(),
            label,
            source: source.into(),
            role: UsageRole::DerivedParam {
                param: param.into(),
                kind,
                step_index,
            },
        });
        Ok((slot, usage))
    }

    fn finish(self) -> Result<Option<Logic>, PackageError> {
        let Some((builder, inputs)) = self.builder else {
            return Ok(None);
        };
        Ok(Some(Logic {
            program: builder.build().map_err(PackageError::Logic)?,
            inputs,
            slots: self.slots,
            usages: self.usages,
        }))
    }
}

fn expression_error(
    step: &str,
    name: &str,
    source: &str,
    error: crate::logic::Error,
) -> PackageError {
    PackageError::Expression {
        step: step.into(),
        name: name.into(),
        source: source.into(),
        error: Box::new(error),
    }
}

/// A step's guard: a condition's result slot, its usage entry, the value it
/// must have, and its text, for messages.
#[derive(Clone, Debug)]
pub(super) struct Guard {
    pub(super) result: usize,
    pub(super) usage: usize,
    pub(super) holds: bool,
    pub(super) source: String,
}

/// Where a value comes from, resolved.
#[derive(Clone, Debug)]
pub(super) enum Source {
    /// An earlier step's output (or, where the step did not run, what its
    /// `otherwise` gives).
    Step(usize, String),
    /// The package's input.
    Input(String),
    /// `then` where the condition result is `true`, `otherwise` where not.
    Select {
        condition: usize,
        usage: usize,
        then: Box<Self>,
        otherwise: Box<Self>,
    },
}

#[derive(Clone)]
pub(super) struct CompiledStep {
    pub(super) name: String,
    pub(super) id: ModuleId,
    pub(super) module: Arc<dyn Module>,
    pub(super) guard: Option<Guard>,
    pub(super) params: Vec<(String, Arg)>,
    pub(super) inputs: Vec<(String, Source)>,
    /// Where the step does not run: its outputs that pass an input through.
    pub(super) otherwise: Vec<(String, Source)>,
}

#[derive(Clone, Debug)]
pub(super) struct CompiledOutput {
    pub(super) name: String,
    pub(super) source: Source,
    pub(super) channels: Vec<ChannelId>,
    pub(super) tiling: Option<Tiling>,
}

/// Read-only description of a step's guard condition, for inspection.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GuardInfo<'a> {
    /// Index of the boolean condition in the compiled [`crate::logic::Program`].
    pub condition: usize,
    /// Whether the step runs when the condition is `true` (`when`) or `false` (`unless`).
    pub holds: bool,
    /// The condition's source text as written on the step.
    pub source: &'a str,
}

/// Read-only description of one compiled step, from [`CompiledPackage::steps`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepInfo<'a> {
    /// Step index in written order.
    pub index: usize,
    /// Step name (one path segment).
    pub name: &'a str,
    /// The resolved module's identity.
    pub module: &'a ModuleId,
    /// The step's guard, if any.
    pub guard: Option<GuardInfo<'a>>,
    /// Output names passed through via `otherwise` when the step is skipped.
    pub otherwise_outputs: Vec<&'a str>,
}

/// How a compiled [`crate::logic`] expression slot is used at one site in a
/// package.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ExpressionRole<'a> {
    /// Derives a step's parameter value.
    DerivedParam {
        /// Target parameter name on the owning step.
        param: &'a str,
    },
    /// Guards whether a step executes (`when` when `holds` is `true`,
    /// `unless` when `false`).
    StepGuard {
        /// Value the boolean condition must have for the step to run.
        holds: bool,
    },
    /// Chooses between branches of a `select` on a step input, step
    /// `otherwise`, or package output.
    SelectCondition {
        /// Bound input, `otherwise` output, or package output name.
        target: &'a str,
    },
}

impl ExpressionRole<'_> {
    /// Whether this usage is a guard or `select` condition rather than a
    /// derived step parameter.
    #[must_use]
    pub const fn is_condition(self) -> bool {
        matches!(self, Self::StepGuard { .. } | Self::SelectCondition { .. })
    }
}

/// Read-only description of one expression usage site in a
/// [`CompiledPackage`], from [`CompiledPackage::expressions`].
///
/// Multiple usages that write structurally identical unconditioned
/// expressions share one deduplicated [`slot`](Self::slot) in
/// [`CompiledPackage::logic`], so the expression evaluates once and cuts off
/// downstream readers together while every usage site stays visible for
/// inspection.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExpressionInfo<'a> {
    /// Deduplicated result slot in [`CompiledPackage::logic`].
    pub slot: usize,
    /// Owning step name, or empty for a package output's `select`.
    pub step: &'a str,
    /// How this site uses [`Self::slot`].
    pub role: ExpressionRole<'a>,
    /// Human-readable label (`"<param> = <expr>"`, `"when = <expr>"`, etc.).
    pub label: &'a str,
    /// Expression source text as written at this usage site.
    pub source: &'a str,
}

/// Where a compiled package wiring edge starts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EdgeSource {
    /// A package parameter.
    PackageParam(String),
    /// A package input.
    PackageInput(String),
    /// A named output of an earlier step.
    StepOutput {
        /// Producer step name.
        step: String,
        /// Producer output name.
        output: String,
    },
    /// A deduplicated result slot of the package's compiled [`crate::logic`]
    /// program.
    LogicExpr {
        /// Result slot in [`CompiledPackage::logic`].
        slot: usize,
        /// Usage-specific expression label.
        label: String,
    },
}

/// Where a compiled package wiring edge terminates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EdgeTarget {
    /// A step's guard condition (`when` / `unless`).
    StepGuard {
        /// Guarded step name.
        step: String,
    },
    /// A step parameter binding.
    StepParam {
        /// Target step name.
        step: String,
        /// Target parameter name.
        param: String,
    },
    /// A step input binding.
    StepInput {
        /// Target step name.
        step: String,
        /// Target input name.
        input: String,
    },
    /// A step's `otherwise` pass-through output.
    StepOtherwise {
        /// Skipped step name.
        step: String,
        /// Output name passed through.
        output: String,
    },
    /// A package output.
    PackageOutput {
        /// Package output name.
        output: String,
    },
}

/// One static wiring edge in a [`CompiledPackage`], from
/// [`CompiledPackage::edges`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepEdge {
    /// Producer end of the edge.
    pub from: EdgeSource,
    /// Consumer end of the edge.
    pub to: EdgeTarget,
    /// `true` if this edge is only active under a guard or `select` branch.
    pub conditional: bool,
}

/// A package compiled against a [`Registry`]: the execution artifact, kept
/// apart from the editable [`Package`] it came from.
///
/// Compiling resolves every name the source uses (steps to registered
/// modules, bindings to parameters, inputs and earlier outputs), checks
/// every binding's kind and range against the module it feeds, checks that
/// nothing reads the output of a guarded step where it might not have run
/// (see the [module docs](self)), and compiles the steps onto
/// `execution_graph`. The result is a [`Module`], instantiated like any
/// other, or run incrementally across parameter/input/resource edits via
/// [`Self::session`] / [`Self::session_with_host`]. A step whose guard does
/// not hold is never instantiated; the instance's diagnostics record it as
/// skipped ([`dapple_material::module::Diagnostics::skipped`]).
#[derive(Clone)]
pub struct CompiledPackage {
    pub(super) interface: Interface,
    pub(super) steps: Vec<CompiledStep>,
    pub(super) outputs: Vec<CompiledOutput>,
    presets: Vec<Preset>,
    pub(super) logic: Option<Logic>,
    fingerprint: u64,
}

impl fmt::Debug for CompiledPackage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledPackage")
            .field("id", &self.interface.id)
            .field(
                "steps",
                &self
                    .steps
                    .iter()
                    .map(|s| (s.name.as_str(), &s.id, s.guard.as_ref()))
                    .collect::<Vec<_>>(),
            )
            .field("outputs", &self.outputs)
            .field(
                "expression_slots",
                &self.logic.as_ref().map_or(0, |l| l.slots.len()),
            )
            .field(
                "expression_usages",
                &self.logic.as_ref().map_or(0, |l| l.usages.len()),
            )
            .field("fingerprint", &self.fingerprint)
            .finish_non_exhaustive()
    }
}

impl CompiledPackage {
    /// A fingerprint of the source and of the identities and
    /// [definitions](Module::definition_fingerprint) of the modules it was
    /// compiled against: the package's own definition fingerprint.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The bindings of preset `name`, checked when compiled.
    #[must_use]
    pub fn preset(&self, name: &str) -> Option<Bind> {
        self.presets
            .iter()
            .find(|p| p.name == name)
            .map(Preset::bind)
    }

    /// The package's expressions (expression bindings, and the conditions
    /// of guards and selects) compiled into one program, if it has any: run
    /// once per instance, before the steps. For inspection: its size, its
    /// bytes, its cost.
    #[must_use]
    pub fn logic(&self) -> Option<&Program> {
        self.logic.as_ref().map(|l| &l.program)
    }

    /// Enumerates the compiled steps in written order.
    pub fn steps(&self) -> impl Iterator<Item = StepInfo<'_>> + '_ {
        self.steps.iter().enumerate().map(|(index, s)| StepInfo {
            index,
            name: &s.name,
            module: &s.id,
            guard: s.guard.as_ref().map(|g| GuardInfo {
                condition: g.result,
                holds: g.holds,
                source: &g.source,
            }),
            otherwise_outputs: s.otherwise.iter().map(|(o, _)| o.as_str()).collect(),
        })
    }

    /// Enumerates every [`crate::logic`] expression usage site in the compiled
    /// package.
    ///
    /// Structurally identical unconditioned expressions share one deduplicated
    /// [`ExpressionInfo::slot`] in [`Self::logic`] while retaining distinct
    /// usage entries here.
    #[must_use]
    pub fn expressions(&self) -> Vec<ExpressionInfo<'_>> {
        let Some(logic) = &self.logic else {
            return Vec::new();
        };
        logic
            .usages
            .iter()
            .map(|u| ExpressionInfo {
                slot: u.slot,
                step: &u.step,
                role: u.role.as_public(),
                label: &u.label,
                source: &u.source,
            })
            .collect()
    }

    /// Enumerates all static wiring edges (parameter, input, guard,
    /// `select`, `otherwise`, and output connections) in the compiled
    /// package.
    #[must_use]
    pub fn edges(&self) -> Vec<StepEdge> {
        let mut out = Vec::new();
        let usage_label = |usage: usize| {
            self.logic
                .as_ref()
                .and_then(|l| l.usages.get(usage))
                .map_or_else(String::new, |u| u.label.clone())
        };
        let push_source =
            |edges: &mut Vec<StepEdge>, source: &Source, target: &EdgeTarget, conditional: bool| {
                fn walk(
                    steps: &[CompiledStep],
                    usage_label: &dyn Fn(usize) -> String,
                    edges: &mut Vec<StepEdge>,
                    source: &Source,
                    target: &EdgeTarget,
                    conditional: bool,
                ) {
                    match source {
                        Source::Step(i, output) => edges.push(StepEdge {
                            from: EdgeSource::StepOutput {
                                step: steps[*i].name.clone(),
                                output: output.clone(),
                            },
                            to: target.clone(),
                            conditional,
                        }),
                        Source::Input(name) => edges.push(StepEdge {
                            from: EdgeSource::PackageInput(name.clone()),
                            to: target.clone(),
                            conditional,
                        }),
                        Source::Select {
                            condition,
                            usage,
                            then,
                            otherwise,
                        } => {
                            edges.push(StepEdge {
                                from: EdgeSource::LogicExpr {
                                    slot: *condition,
                                    label: usage_label(*usage),
                                },
                                to: target.clone(),
                                conditional,
                            });
                            walk(steps, usage_label, edges, then, target, true);
                            walk(steps, usage_label, edges, otherwise, target, true);
                        }
                    }
                }
                walk(
                    &self.steps,
                    &usage_label,
                    edges,
                    source,
                    target,
                    conditional,
                );
            };
        for step in &self.steps {
            let guarded = step.guard.is_some();
            if let Some(g) = &step.guard {
                out.push(StepEdge {
                    from: EdgeSource::LogicExpr {
                        slot: g.result,
                        label: usage_label(g.usage),
                    },
                    to: EdgeTarget::StepGuard {
                        step: step.name.clone(),
                    },
                    conditional: false,
                });
            }
            for (param, arg) in &step.params {
                let from = match arg {
                    Arg::Value(_) => continue,
                    Arg::Param(p) => EdgeSource::PackageParam(p.clone()),
                    Arg::Derived { slot, usage } => EdgeSource::LogicExpr {
                        slot: *slot,
                        label: usage_label(*usage),
                    },
                };
                out.push(StepEdge {
                    from,
                    to: EdgeTarget::StepParam {
                        step: step.name.clone(),
                        param: param.clone(),
                    },
                    conditional: guarded,
                });
            }
            for (input, source) in &step.inputs {
                let target = EdgeTarget::StepInput {
                    step: step.name.clone(),
                    input: input.clone(),
                };
                push_source(&mut out, source, &target, guarded);
            }
            for (output, source) in &step.otherwise {
                let target = EdgeTarget::StepOtherwise {
                    step: step.name.clone(),
                    output: output.clone(),
                };
                push_source(&mut out, source, &target, true);
            }
        }
        for output in &self.outputs {
            let target = EdgeTarget::PackageOutput {
                output: output.name.clone(),
            };
            push_source(&mut out, &output.source, &target, false);
        }
        out
    }

    /// Starts an incremental `execution_graph`-backed session on `grid` with
    /// no external resources.
    #[must_use]
    pub fn session(&self, grid: Grid) -> PackageSession<NoResources> {
        PackageSession::new(self.clone(), grid, NoResources)
    }

    /// Starts an incremental `execution_graph`-backed session on `grid`,
    /// resolving resources through `host`.
    #[must_use]
    pub fn session_with_host<H: ResourceHost>(&self, grid: Grid, host: H) -> PackageSession<H> {
        PackageSession::new(self.clone(), grid, host)
    }
}

fn binding_error(step: &str, name: &str, reason: &'static str) -> PackageError {
    PackageError::Binding {
        step: step.into(),
        name: name.into(),
        reason,
    }
}

/// Whether a package parameter of `outer` kind can feed one of `inner`
/// kind: the same kind, unit and a range inside the inner one.
fn feeds(outer: ParamKind, inner: ParamKind) -> bool {
    match (outer, inner) {
        (ParamKind::Scalar { unit: a, range: r }, ParamKind::Scalar { unit: b, range: s }) => {
            a == b && r[0] >= s[0] && r[1] <= s[1]
        }
        (ParamKind::Integer { range: r }, ParamKind::Integer { range: s }) => {
            r[0] >= s[0] && r[1] <= s[1]
        }
        (ParamKind::Color, ParamKind::Color)
        | (ParamKind::Seed, ParamKind::Seed)
        | (ParamKind::Flag, ParamKind::Flag) => true,
        _ => false,
    }
}

fn input_fits(outer: InputKind, inner: InputKind) -> bool {
    outer == inner
}

fn output_fits(outer: OutputKind, inner: InputKind) -> bool {
    matches!((outer, inner), (OutputKind::Material, InputKind::Material))
        || matches!((outer, inner), (OutputKind::Map(a), InputKind::Map(b)) if a == b)
}

/// Who reads a binding, for errors: a step's input (or `otherwise`
/// output), or a package output (`step` empty).
struct Reader<'a> {
    step: &'a str,
    name: &'a str,
}

impl Reader<'_> {
    fn fail(&self, reason: &'static str) -> PackageError {
        if self.step.is_empty() {
            PackageError::Output {
                name: self.name.into(),
                reason,
            }
        } else {
            binding_error(self.step, self.name, reason)
        }
    }
}

/// What compiling the steps so far knows.
struct Compiler<'a> {
    package: &'a Package,
    interface: &'a Interface,
    steps: Vec<CompiledStep>,
    step_interfaces: Vec<Interface>,
    logic: Draft<'a>,
    /// Whether the package may use guards and selects.
    guards: bool,
}

impl Compiler<'_> {
    fn require_guards(&self) -> Result<(), PackageError> {
        if self.guards {
            Ok(())
        } else {
            Err(PackageError::UndeclaredCapability(Capability::new(
                LOGIC,
                LOGIC_GUARDS,
            )))
        }
    }

    /// Output `r` of an earlier step, read where `holds` hold: its step's
    /// index and declaration.
    fn step_output(
        &self,
        reader: &Reader<'_>,
        r: &OutputRef,
        holds: &[(usize, bool)],
    ) -> Result<(usize, OutputDecl), PackageError> {
        let i = self
            .steps
            .iter()
            .position(|s| s.name == r.step)
            .ok_or_else(|| {
                reader.fail(if reader.step.is_empty() {
                    "no such step"
                } else {
                    "not an earlier step"
                })
            })?;
        let decl = self.step_interfaces[i]
            .outputs
            .iter()
            .find(|o| o.name == r.output.as_str())
            .ok_or_else(|| reader.fail("no such step output"))?;
        let step = &self.steps[i];
        if let Some(g) = &step.guard
            && !step.otherwise.iter().any(|(o, _)| *o == r.output)
            && !holds.contains(&(g.result, g.holds))
        {
            return Err(PackageError::MaybeSkipped {
                step: reader.step.into(),
                name: reader.name.into(),
                reads: step.name.clone(),
                condition: g.source.clone(),
                holds: g.holds,
            });
        }
        Ok((i, decl.clone()))
    }

    /// `binding`, read for an input of `kind` where `holds` hold: its
    /// source, and whether it is always there (an optional package input
    /// may not be).
    fn input(
        &mut self,
        reader: &Reader<'_>,
        binding: &InputBinding,
        kind: InputKind,
        holds: &mut Vec<(usize, bool)>,
    ) -> Result<(Source, bool), PackageError> {
        Ok(match binding {
            InputBinding::Output(r) => {
                let (i, out) = self.step_output(reader, r, holds)?;
                if !output_fits(out.kind, kind) {
                    return Err(reader.fail("the output's kind does not fit"));
                }
                (Source::Step(i, r.output.clone()), true)
            }
            InputBinding::Input(n) => {
                let outer = self
                    .interface
                    .inputs
                    .iter()
                    .find(|d| d.name == n.as_str())
                    .ok_or_else(|| reader.fail("no such package input"))?;
                if !input_fits(outer.kind, kind) {
                    return Err(reader.fail("the package input's kind does not fit"));
                }
                (Source::Input(n.clone()), outer.required)
            }
            InputBinding::Select(select) => {
                let label = format!("{} = select when {}", reader.name, select.when);
                self.select(reader, select, label, holds, |c, b, holds| {
                    c.input(reader, b, kind, holds)
                })?
            }
        })
    }

    /// A select: its condition, compiled, and each branch read under its
    /// side of it.
    fn select<T>(
        &mut self,
        reader: &Reader<'_>,
        select: &Select<T>,
        label: String,
        holds: &mut Vec<(usize, bool)>,
        mut branch: impl FnMut(
            &mut Self,
            &T,
            &mut Vec<(usize, bool)>,
        ) -> Result<(Source, bool), PackageError>,
    ) -> Result<(Source, bool), PackageError> {
        self.require_guards()?;
        let (condition, usage) = self.logic.condition(
            reader.step,
            reader.name,
            label,
            &select.when,
            UsageRole::SelectCondition {
                target: reader.name.into(),
            },
        )?;
        holds.push((condition, true));
        let then = branch(self, &select.then, holds);
        holds.pop();
        let (then, a) = then?;
        holds.push((condition, false));
        let otherwise = branch(self, &select.otherwise, holds);
        holds.pop();
        let (otherwise, b) = otherwise?;
        Ok((
            Source::Select {
                condition,
                usage,
                then: Box::new(then),
                otherwise: Box::new(otherwise),
            },
            a && b,
        ))
    }

    /// A package output of `kind`, read where `holds` hold (at the top,
    /// nothing).
    fn output(
        &mut self,
        reader: &Reader<'_>,
        binding: &BodyOutput,
        kind: OutputKind,
        holds: &mut Vec<(usize, bool)>,
    ) -> Result<(Source, bool), PackageError> {
        match binding {
            BodyOutput::Output(r) => {
                let (i, out) = self.step_output(reader, r, holds)?;
                if out.kind != kind {
                    return Err(reader.fail("the step output's kind does not fit"));
                }
                Ok((Source::Step(i, r.output.clone()), true))
            }
            BodyOutput::Select { select } => {
                let label = format!("{} = select when {}", reader.name, select.when);
                self.select(reader, select, label, holds, |c, b, holds| {
                    c.output(reader, b, kind, holds)
                })
            }
        }
    }

    fn step(&mut self, registry: &Registry, step: &Step) -> Result<(), PackageError> {
        let package = self.package;
        let requires = &package.requires;
        if step.name.is_empty() || step.name.contains('/') {
            return Err(binding_error(
                &step.name,
                "",
                "a step name is one path segment",
            ));
        }
        if !requires.modules.contains(&step.module) {
            return Err(PackageError::UndeclaredDependency(step.module.clone()));
        }
        let module = registry
            .module(&step.module)
            .ok_or_else(|| PackageError::UnknownModule(step.module.clone()))?;
        let inner = module.interface();
        let index = self.steps.len();

        // The guard first: the step's parameters are computed under it.
        let guard = match (&step.when, &step.unless) {
            (None, None) => None,
            (Some(_), Some(_)) => {
                return Err(binding_error(
                    &step.name,
                    "when",
                    "a step has `when` or `unless`, not both",
                ));
            }
            (Some(source), None) | (None, Some(source)) => {
                self.require_guards()?;
                let (name, holds) = if step.when.is_some() {
                    ("when", true)
                } else {
                    ("unless", false)
                };
                let (result, usage) = self.logic.condition(
                    &step.name,
                    name,
                    format!("{name} = {source}"),
                    source,
                    UsageRole::StepGuard { holds },
                )?;
                Some(Guard {
                    result,
                    usage,
                    holds,
                    source: source.clone(),
                })
            }
        };
        let declares_logic = requires.capabilities.iter().any(|c| c.name == LOGIC);
        let mut params = Vec::with_capacity(step.params.len());
        for (name, binding) in &step.params {
            let decl = inner
                .params
                .iter()
                .find(|p| p.name == name.as_str())
                .ok_or_else(|| binding_error(&step.name, name, "no such parameter"))?;
            let arg = match binding {
                ParamBinding::Value(v) => {
                    let v = ParamValue::from(*v);
                    v.fits(decl.kind)
                        .map_err(|reason| binding_error(&step.name, name, reason))?;
                    Arg::Value(v)
                }
                ParamBinding::Param(p) => {
                    let outer = self
                        .interface
                        .params
                        .iter()
                        .find(|d| d.name == p.as_str())
                        .ok_or_else(|| {
                            binding_error(&step.name, name, "no such package parameter")
                        })?;
                    if !feeds(outer.kind, decl.kind) {
                        return Err(binding_error(
                            &step.name,
                            name,
                            "the package parameter's kind or range does not fit",
                        ));
                    }
                    Arg::Param(p.clone())
                }
                ParamBinding::Expr(source) => {
                    if !declares_logic {
                        return Err(PackageError::UndeclaredCapability(Capability::new(
                            LOGIC, 1,
                        )));
                    }
                    let ty = logic_type(decl.kind).ok_or_else(|| {
                        binding_error(
                            &step.name,
                            name,
                            "an expression makes only scalars, integers and flags",
                        )
                    })?;
                    let (slot, usage) = self.logic.derived_param(
                        &step.name,
                        index,
                        name,
                        decl.kind,
                        ty,
                        source,
                        guard.as_ref(),
                    )?;
                    Arg::Derived { slot, usage }
                }
            };
            params.push((name.clone(), arg));
        }

        // The inputs, read where the step runs.
        let own: Vec<(usize, bool)> = guard.iter().map(|g| (g.result, g.holds)).collect();
        let mut inputs = Vec::with_capacity(step.inputs.len());
        for decl in &inner.inputs {
            let Some(binding) = step.inputs.get(decl.name.as_ref()) else {
                if decl.required {
                    return Err(binding_error(&step.name, &decl.name, "a required input"));
                }
                continue;
            };
            let reader = Reader {
                step: &step.name,
                name: &decl.name,
            };
            let (source, always) = self.input(&reader, binding, decl.kind, &mut own.clone())?;
            if decl.required && !always {
                return Err(reader.fail("a required input bound to an optional one"));
            }
            inputs.push((decl.name.to_string(), source));
        }
        if let Some(extra) = step
            .inputs
            .keys()
            .find(|k| !inner.inputs.iter().any(|d| d.name == k.as_str()))
        {
            return Err(binding_error(&step.name, extra, "no such input"));
        }

        // What its outputs are where it does not run: inputs passed
        // through, read under the other side of its guard.
        let mut otherwise = Vec::with_capacity(step.otherwise.len());
        if !step.otherwise.is_empty() {
            let Some(g) = &guard else {
                return Err(binding_error(
                    &step.name,
                    "otherwise",
                    "only a step with `when` or `unless` has an `otherwise`",
                ));
            };
            for (output, input) in &step.otherwise {
                let reader = Reader {
                    step: &step.name,
                    name: output,
                };
                let out = inner
                    .outputs
                    .iter()
                    .find(|o| o.name == output.as_str())
                    .ok_or_else(|| reader.fail("no such step output"))?;
                let decl = inner
                    .inputs
                    .iter()
                    .find(|d| d.name == input.as_str())
                    .ok_or_else(|| reader.fail("`otherwise` names no input of the step"))?;
                let binding = step
                    .inputs
                    .get(input)
                    .ok_or_else(|| reader.fail("`otherwise` passes through an unbound input"))?;
                if !output_fits(out.kind, decl.kind) {
                    return Err(reader.fail("`otherwise` passes through an input of another kind"));
                }
                let (source, always) = self.input(
                    &reader,
                    binding,
                    decl.kind,
                    &mut alloc::vec![(g.result, !g.holds)],
                )?;
                if !always {
                    return Err(
                        reader.fail("`otherwise` passes through an input that may be absent")
                    );
                }
                otherwise.push((output.clone(), source));
            }
        }

        self.steps.push(CompiledStep {
            name: step.name.clone(),
            id: inner.id.clone(),
            module: Arc::clone(module),
            guard,
            params,
            inputs,
            otherwise,
        });
        self.step_interfaces.push(inner);
        Ok(())
    }
}

fn compile(registry: &Registry, package: &Package) -> Result<CompiledPackage, PackageError> {
    let interface = package.interface.to_interface()?;
    let requires = &package.requires;
    // The engine must offer what the package expects, and the package must
    // expect what it uses.
    for c in &requires.capabilities {
        registry.supports(c)?;
    }
    let declares = |name: &str| requires.capabilities.iter().any(|c| c.name == name);
    if !declares(GRAPH) {
        return Err(PackageError::UndeclaredCapability(Capability::new(
            GRAPH, 1,
        )));
    }
    if interface
        .inputs
        .iter()
        .any(|i| matches!(i.kind, InputKind::Resource(_)))
        && !declares(RESOURCES)
    {
        return Err(PackageError::UndeclaredCapability(Capability::new(
            RESOURCES, 1,
        )));
    }
    if package
        .interface
        .outputs
        .iter()
        .any(|o| !o.semantics.channels.is_empty() || o.semantics.tiling.is_some())
        && !declares(SEMANTICS)
    {
        return Err(PackageError::UndeclaredCapability(Capability::new(
            SEMANTICS, 1,
        )));
    }
    unique(requires.modules.iter().map(|m| m.name.as_str()))?;
    unique(package.body.steps.iter().map(|s| s.name.as_str()))?;
    unique(package.presets.iter().map(|p| p.name.as_str()))?;
    for p in &package.presets {
        p.check(&interface)?;
    }

    let mut compiler = Compiler {
        package,
        interface: &interface,
        steps: Vec::with_capacity(package.body.steps.len()),
        step_interfaces: Vec::with_capacity(package.body.steps.len()),
        logic: Draft {
            interface: &interface,
            builder: None,
            slots: Vec::new(),
            usages: Vec::new(),
        },
        guards: requires
            .capabilities
            .iter()
            .any(|c| c.name == LOGIC && c.version >= LOGIC_GUARDS),
    };
    for step in &package.body.steps {
        compiler.step(registry, step)?;
    }

    let mut outputs = Vec::with_capacity(interface.outputs.len());
    for (decl, source) in interface.outputs.iter().zip(&package.interface.outputs) {
        let reader = Reader {
            step: "",
            name: &decl.name,
        };
        let binding = package
            .body
            .outputs
            .get(decl.name.as_ref())
            .ok_or_else(|| reader.fail("the body does not produce it"))?;
        let (from, _) = compiler.output(&reader, binding, decl.kind, &mut Vec::new())?;
        let channels = source.semantics.channel_ids()?;
        if decl.kind != OutputKind::Material
            && (!channels.is_empty() || source.semantics.tiling.is_some())
        {
            return Err(reader.fail("only material outputs have channels and tiling"));
        }
        outputs.push(CompiledOutput {
            name: decl.name.to_string(),
            source: from,
            channels,
            tiling: source.semantics.tiling.map(Tiling::from),
        });
    }
    if let Some(extra) = package
        .body
        .outputs
        .keys()
        .find(|k| !interface.outputs.iter().any(|o| o.name == k.as_str()))
    {
        return Err(PackageError::Output {
            name: extra.clone(),
            reason: "the interface does not declare it",
        });
    }
    let Compiler { steps, logic, .. } = compiler;
    let logic = logic.finish()?;

    // The source's canonical bytes cover its guards, `otherwise`s and
    // selects as they cover everything else in it.
    let mut words = alloc::vec![package.fingerprint()];
    for m in &requires.modules {
        words.extend([name_word(1, &m.name), u64::from(m.version)]);
    }
    // What the steps' identities do not name: a step that is itself a
    // compiled package can be redefined under its name and version.
    words.extend(steps.iter().map(|s| s.module.definition_fingerprint()));
    // What the expressions' text does not pin down: the program they
    // compiled to and the contract it runs under (tape format, `libm`).
    // Only a package with expressions adds these words, so every other
    // package keeps its fingerprint.
    if let Some(l) = &logic {
        words.extend(l.program.content_words());
    }
    Ok(CompiledPackage {
        interface,
        steps,
        outputs,
        presets: package.presets.clone(),
        logic,
        fingerprint: hash(0x636f_6d70, &words), // "comp"
    })
}

impl Module for CompiledPackage {
    fn interface(&self) -> Interface {
        self.interface.clone()
    }

    /// [`CompiledPackage::fingerprint`]: the package is its data, which its
    /// name and version do not pin down while it is being written.
    fn definition_fingerprint(&self) -> u64 {
        self.fingerprint
    }

    fn build(&self, cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError> {
        super::session::run_in_context(self, cx, args)
    }
}
