// Copyright 2026 the Dapple Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Incremental `execution_graph`-backed execution and inspection for
//! [`CompiledPackage`]s.
//!
//! A [`PackageSession`] compiles a [`CompiledPackage`] onto an
//! [`execution_graph::ExecutionGraph`]:
//!
//! - one **slot** node each for the context (`Grid` and instance path),
//!   every package parameter, and every package input, so editing one
//!   binding never even schedules consumers of unrelated bindings;
//! - a **logic** node (when the package has expressions, guards or selects)
//!   runs the verified [`crate::logic::Program`] on a reusable
//!   [`crate::logic::Scratch`] and publishes one output per expression, so
//!   an expression whose derived value does not change cuts off every
//!   downstream step that reads it;
//! - one **step** node per step reads its guard, parameters and inputs
//!   dynamically via [`NodeAccess::read_node_output`], so skipped steps
//!   never execute their module bodies and inactive `select` branches never
//!   demand inactive producers;
//! - an **outputs** node collects active steps and package outputs, checks
//!   output semantics, and assembles written-order [`Diagnostics`].
//!
//! [`CompiledPackage`]'s [`Module::build`] implementation runs through the
//! same executor, so one-shot module instantiation and long-lived
//! [`PackageSession`]s share one execution model and produce bit-identical
//! outputs and diagnostics.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt;

use crate::logic::{Scratch, Value as LogicValue};
use dapple_field::scoped::name_word;
use dapple_material::module::{
    Args, Bind, Context, Diagnostics, Entry, Event, Input, InstanceCache, Module, ModuleError,
    ModuleErrorKind, Output, Outputs, ParamValue,
};
use dapple_material::resource::{
    NoResources, Resolved, ResourceError, ResourceHost, ResourceRef, fingerprint_words,
};
use dapple_material::{ChannelId, Grid, Tiling};
use execution_graph::{
    ExecutionGraph, Executor, GraphError, HostOpId, NodeAccess, NodeId, NodeOutcome, NodeStatus,
    OutputId, ReportDetailMask, ResourceKey,
};

use super::compile::{Arg, CompiledPackage, ExpressionRole, Source, UsageRole};
use crate::observe;

/// Host-state operation tag for resolved [`ResourceRef`] dependencies.
const RESOURCE_OP: HostOpId = HostOpId::new(1);

fn resource_key(reference: &ResourceRef) -> u64 {
    name_word(0x7265_7372, &reference.0) // "resr"
}

fn child_path(root: &str, name: &str) -> String {
    if root.is_empty() {
        String::from(name)
    } else {
        format!("{root}/{name}")
    }
}

fn output_error(name: &str) -> ModuleError {
    ModuleError::body(ModuleErrorKind::Output(name.into()))
}

fn param_value_eq(a: ParamValue, b: ParamValue) -> bool {
    match (a, b) {
        (ParamValue::Scalar(x), ParamValue::Scalar(y)) => x.to_bits() == y.to_bits(),
        (ParamValue::Color(x), ParamValue::Color(y)) => {
            x.x.to_bits() == y.x.to_bits()
                && x.y.to_bits() == y.y.to_bits()
                && x.z.to_bits() == y.z.to_bits()
        }
        (ParamValue::Integer(x), ParamValue::Integer(y)) => x == y,
        (ParamValue::Seed(x), ParamValue::Seed(y)) => x == y,
        (ParamValue::Flag(x), ParamValue::Flag(y)) => x == y,
        _ => false,
    }
}

fn logic_value_eq(a: LogicValue, b: LogicValue) -> bool {
    match (a, b) {
        (LogicValue::Scalar(x), LogicValue::Scalar(y)) => x.to_bits() == y.to_bits(),
        (LogicValue::Integer(x), LogicValue::Integer(y)) => x == y,
        (LogicValue::Flag(x), LogicValue::Flag(y)) => x == y,
        _ => false,
    }
}

fn input_eq(a: &Option<Input>, b: &Option<Input>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(Input::Material(x)), Some(Input::Material(y))) => x.digest() == y.digest(),
        (Some(Input::Map(x)), Some(Input::Map(y))) => {
            x.port() == y.port()
                && Grid::of_typed(x) == Grid::of_typed(y)
                && x.digest() == y.digest()
        }
        (Some(Input::Resource(x)), Some(Input::Resource(y))) => x == y,
        _ => false,
    }
}

fn outputs_eq(a: &Outputs, b: &Outputs) -> bool {
    let mut ai = a.iter();
    let mut bi = b.iter();
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => return true,
            (Some((an, ao)), Some((bn, bo))) if an == bn => match (ao, bo) {
                (Output::Material(x), Output::Material(y)) => {
                    if x.digest() != y.digest() {
                        return false;
                    }
                }
                (Output::Map(x), Output::Map(y)) => {
                    if x.port() != y.port()
                        || Grid::of_typed(x) != Grid::of_typed(y)
                        || x.digest() != y.digest()
                    {
                        return false;
                    }
                }
                _ => return false,
            },
            _ => return false,
        }
    }
}

fn pass_output(name: &str, input: Option<Input>) -> Result<Output, ModuleError> {
    match input {
        Some(Input::Material(m)) => Ok(Output::Material(m)),
        Some(Input::Map(m)) => Ok(Output::Map(m)),
        _ => Err(output_error(name)),
    }
}

fn logic_to_param(value: LogicValue) -> ParamValue {
    match value {
        LogicValue::Scalar(v) => ParamValue::Scalar(v),
        LogicValue::Integer(v) => ParamValue::Integer(v),
        LogicValue::Flag(v) => ParamValue::Flag(v),
    }
}

/// Grid and root instance path carried by the inputs node.
#[derive(Clone, Debug, PartialEq)]
struct RunContext {
    grid: Grid,
    path: String,
}

/// Retained output of one step node in the package execution graph.
#[derive(Clone, Debug)]
struct StepResult {
    outputs: Outputs,
    args: Option<Args>,
    diagnostics: Vec<Entry>,
    resources: Vec<(ResourceRef, Vec<u64>)>,
    skipped: bool,
}

/// Retained output of the package's sink node.
#[derive(Clone, Debug)]
struct FinalResult {
    outputs: Outputs,
    diagnostics: Diagnostics,
    runs: Vec<bool>,
}

/// Values carried on edges of a package's [`ExecutionGraph`].
#[derive(Clone, Debug)]
enum PackageValue {
    Context(Arc<RunContext>),
    Param(ParamValue),
    Input(Option<Input>),
    Logic(LogicValue),
    Step(Arc<StepResult>),
    Final(Arc<FinalResult>),
}

/// Node bodies in a package's [`ExecutionGraph`].
#[derive(Clone, Debug)]
enum PackageNode {
    /// Holds one external input slot (`ctx`, a package parameter, or a
    /// package input) so invalidating one binding never schedules consumers
    /// of unrelated bindings.
    Slot,
    /// Runs the package's compiled [`crate::logic::Program`] and checks active
    /// derived parameter ranges.
    Logic,
    /// Evaluates one step (or its `otherwise` pass-through when guarded off).
    Step(usize),
    /// Collects active steps and package outputs, checks semantics and
    /// assembles written-order diagnostics.
    Outputs,
}

/// Static wiring handles inside a package's [`ExecutionGraph`].
#[derive(Clone, Debug)]
struct Layout {
    ctx_node: NodeId,
    /// Slot node for each package parameter name.
    param_nodes: Vec<(String, NodeId)>,
    /// Slot node for each package input name.
    input_nodes: Vec<(String, NodeId)>,
    logic_node: Option<NodeId>,
    step_nodes: Vec<NodeId>,
    output_node: NodeId,
}

impl Layout {
    fn param_node(&self, name: &str) -> NodeId {
        self.param_nodes
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, id)| *id)
            .expect("compiled package parameter is declared in interface")
    }

    fn input_node(&self, name: &str) -> NodeId {
        self.input_nodes
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, id)| *id)
            .expect("compiled package input is declared in interface")
    }
}

/// Outputs, checked arguments, diagnostics and resolved resources produced
/// by one step instantiation.
struct StepBuilt {
    outputs: Outputs,
    args: Args,
    diagnostics: Vec<Entry>,
    resources: Vec<(ResourceRef, Vec<u64>)>,
}

/// Abstraction over how a step instantiates its module: through a session's
/// owned host/cache or through a caller's borrowed [`Context`].
trait StepRunner: fmt::Debug {
    fn instantiate(
        &mut self,
        ctx: &RunContext,
        module: &dyn Module,
        step_name: &str,
        bind: Bind,
    ) -> Result<StepBuilt, ModuleError>;
}

/// Intercepts resource resolutions during one step build so the graph can
/// record `ResourceKey::HostState` dependencies without altering `Context`.
struct TrackingHost<'a, H: ResourceHost> {
    inner: &'a H,
    resolved: RefCell<Vec<(ResourceRef, Vec<u64>)>>,
}

impl<'a, H: ResourceHost> TrackingHost<'a, H> {
    const fn new(inner: &'a H) -> Self {
        Self {
            inner,
            resolved: RefCell::new(Vec::new()),
        }
    }

    fn into_resolved(self) -> Vec<(ResourceRef, Vec<u64>)> {
        self.resolved.into_inner()
    }
}

impl<H: ResourceHost> ResourceHost for TrackingHost<'_, H> {
    fn resolve(&self, reference: &ResourceRef) -> Result<Resolved, ResourceError> {
        let resolved = self.inner.resolve(reference)?;
        let words = fingerprint_words(&resolved);
        let mut list = self.resolved.borrow_mut();
        if !list.iter().any(|(r, _)| r == reference) {
            list.push((reference.clone(), words));
        }
        Ok(resolved)
    }
}

/// Step runner for a persistent [`PackageSession`].
struct SessionRunner<H: ResourceHost> {
    host: H,
    cache: Option<InstanceCache>,
}

impl<H: ResourceHost> fmt::Debug for SessionRunner<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionRunner")
            .field("cache", &self.cache)
            .finish_non_exhaustive()
    }
}

impl<H: ResourceHost> StepRunner for SessionRunner<H> {
    fn instantiate(
        &mut self,
        ctx: &RunContext,
        module: &dyn Module,
        step_name: &str,
        bind: Bind,
    ) -> Result<StepBuilt, ModuleError> {
        let tracking = TrackingHost::new(&self.host);
        let step_path = child_path(&ctx.path, step_name);
        let (outputs, args, diagnostics) = {
            let mut cx = Context::new(ctx.grid, &tracking);
            if let Some(cache) = self.cache.as_mut() {
                cx = cx.with_cache(cache);
            }
            let (outputs, args) = cx.instantiate_inspected(module, &step_path, bind)?;
            (outputs, args, cx.into_diagnostics().entries)
        };
        Ok(StepBuilt {
            outputs,
            args,
            diagnostics,
            resources: tracking.into_resolved(),
        })
    }
}

/// Step runner for one-shot [`Module::build`] inside a caller's [`Context`].
struct ContextRunner<'a, 'b> {
    cx: &'b mut Context<'a>,
}

impl fmt::Debug for ContextRunner<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextRunner").finish_non_exhaustive()
    }
}

impl StepRunner for ContextRunner<'_, '_> {
    fn instantiate(
        &mut self,
        _ctx: &RunContext,
        module: &dyn Module,
        step_name: &str,
        bind: Bind,
    ) -> Result<StepBuilt, ModuleError> {
        let mark = self.cx.diagnostics_len();
        let (outputs, args) = self.cx.instantiate_inspected(module, step_name, bind)?;
        let diagnostics = self.cx.take_diagnostics_since(mark);
        Ok(StepBuilt {
            outputs,
            args,
            diagnostics,
            resources: Vec::new(),
        })
    }
}

/// `execution_graph::Executor` for a compiled package.
struct PackageExecutor<R: StepRunner> {
    package: CompiledPackage,
    layout: Layout,
    scratch: Scratch,
    runner: R,
}

impl<R: StepRunner> fmt::Debug for PackageExecutor<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackageExecutor")
            .field("package", &self.package)
            .field("runner", &self.runner)
            .finish_non_exhaustive()
    }
}

/// Result of resolving a [`Source`] via dynamic graph reads.
enum ResolvedSource {
    /// At least one upstream node still needs to run or verify.
    Pending,
    /// Resolved to an optional input value.
    Ready(Option<Input>),
}

impl<R: StepRunner> PackageExecutor<R> {
    fn read_context(
        &self,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<Option<Arc<RunContext>>, ModuleError> {
        let Some(value) = access
            .read_node_output(self.layout.ctx_node, OutputId::new(0))
            .map_err(|_| ModuleError::body(ModuleErrorKind::Body("context node missing")))?
        else {
            return Ok(None);
        };
        match value {
            PackageValue::Context(c) => Ok(Some(c)),
            _ => Err(ModuleError::body(ModuleErrorKind::Body("expected context"))),
        }
    }

    fn read_param(
        &self,
        name: &str,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<Option<ParamValue>, ModuleError> {
        let node = self.layout.param_node(name);
        let Some(value) = access
            .read_node_output(node, OutputId::new(0))
            .map_err(|_| ModuleError::body(ModuleErrorKind::Body("parameter node missing")))?
        else {
            return Ok(None);
        };
        match value {
            PackageValue::Param(v) => Ok(Some(v)),
            _ => Err(ModuleError::body(ModuleErrorKind::Body(
                "expected parameter",
            ))),
        }
    }

    fn read_logic(
        &self,
        index: usize,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<Option<LogicValue>, ModuleError> {
        let logic_node = self
            .layout
            .logic_node
            .ok_or_else(|| ModuleError::body(ModuleErrorKind::Body("logic node missing")))?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "expression counts fit in u32"
        )]
        let id = OutputId::new(index as u32);
        let Some(value) = access
            .read_node_output(logic_node, id)
            .map_err(|_| ModuleError::body(ModuleErrorKind::Body("logic output missing")))?
        else {
            return Ok(None);
        };
        match value {
            PackageValue::Logic(v) => Ok(Some(v)),
            _ => Err(ModuleError::body(ModuleErrorKind::Body(
                "expected logic value",
            ))),
        }
    }

    fn read_step(
        &self,
        index: usize,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<Option<Arc<StepResult>>, ModuleError> {
        let Some(value) = access
            .read_node_output(self.layout.step_nodes[index], OutputId::new(0))
            .map_err(|_| ModuleError::body(ModuleErrorKind::Body("step node missing")))?
        else {
            return Ok(None);
        };
        match value {
            PackageValue::Step(s) => Ok(Some(s)),
            _ => Err(ModuleError::body(ModuleErrorKind::Body(
                "expected step result",
            ))),
        }
    }

    fn resolve_source(
        &self,
        source: &Source,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<ResolvedSource, ModuleError> {
        match source {
            Source::Step(i, output) => {
                let Some(step) = self.read_step(*i, access)? else {
                    return Ok(ResolvedSource::Pending);
                };
                match step.outputs.get(output) {
                    Some(Output::Material(m)) => {
                        Ok(ResolvedSource::Ready(Some(Input::Material(m.clone()))))
                    }
                    Some(Output::Map(m)) => Ok(ResolvedSource::Ready(Some(Input::Map(m.clone())))),
                    None => Err(output_error(output)),
                }
            }
            Source::Input(name) => {
                let node = self.layout.input_node(name);
                let Some(value) = access
                    .read_node_output(node, OutputId::new(0))
                    .map_err(|_| ModuleError::body(ModuleErrorKind::Body("input node missing")))?
                else {
                    return Ok(ResolvedSource::Pending);
                };
                match value {
                    PackageValue::Input(v) => Ok(ResolvedSource::Ready(v)),
                    _ => Err(ModuleError::body(ModuleErrorKind::Body("expected input"))),
                }
            }
            Source::Select {
                condition,
                then,
                otherwise,
                ..
            } => {
                let Some(flag) = self.read_logic(*condition, access)? else {
                    return Ok(ResolvedSource::Pending);
                };
                let branch = if matches!(flag, LogicValue::Flag(true)) {
                    then
                } else {
                    otherwise
                };
                self.resolve_source(branch, access)
            }
        }
    }

    fn execute_logic(
        &mut self,
        inputs: &[PackageValue],
        outputs: &mut Vec<PackageValue>,
    ) -> Result<NodeOutcome<PackageValue, ModuleError>, ModuleError> {
        let Some(logic) = &self.package.logic else {
            return Err(ModuleError::body(ModuleErrorKind::Body("no logic program")));
        };
        let PackageValue::Context(ctx) = &inputs[0] else {
            return Err(ModuleError::body(ModuleErrorKind::Body("expected context")));
        };
        let mut logic_inputs = Vec::with_capacity(logic.inputs.len());
        for value in &inputs[1..] {
            let PackageValue::Param(pv) = value else {
                return Err(ModuleError::body(ModuleErrorKind::Body(
                    "expected parameter",
                )));
            };
            match *pv {
                ParamValue::Scalar(v) => logic_inputs.push(LogicValue::Scalar(v)),
                ParamValue::Integer(v) => logic_inputs.push(LogicValue::Integer(v)),
                ParamValue::Flag(v) => logic_inputs.push(LogicValue::Flag(v)),
                ParamValue::Color(_) | ParamValue::Seed(_) => {}
            }
        }
        let _scope = observe::package_logic(logic.slots.len());
        let values = logic.evaluate(
            &ctx.path,
            &mut self.scratch,
            &logic_inputs,
            &self.package.steps,
        )?;
        outputs.extend(values.into_iter().map(PackageValue::Logic));
        Ok(NodeOutcome::Complete)
    }

    fn execute_step(
        &mut self,
        index: usize,
        outputs: &mut Vec<PackageValue>,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<NodeOutcome<PackageValue, ModuleError>, ModuleError> {
        let step = &self.package.steps[index];
        // Check the guard first: a skipped step never instantiates its module
        // and never reads inputs its `otherwise` does not need.
        let runs = match &step.guard {
            None => true,
            Some(g) => {
                let Some(val) = self.read_logic(g.result, access)? else {
                    return Ok(NodeOutcome::Pending);
                };
                matches!(val, LogicValue::Flag(v) if v == g.holds)
            }
        };
        if !runs {
            let mut pending = false;
            let mut resolved = Vec::with_capacity(step.otherwise.len());
            for (name, source) in &step.otherwise {
                match self.resolve_source(source, access)? {
                    ResolvedSource::Pending => pending = true,
                    ResolvedSource::Ready(input) => resolved.push((name.clone(), input)),
                }
            }
            if pending {
                return Ok(NodeOutcome::Pending);
            }
            let mut pass = Outputs::new();
            for (name, input) in resolved {
                let output = pass_output(&name, input)?;
                pass = pass.with(name, output);
            }
            outputs.push(PackageValue::Step(Arc::new(StepResult {
                outputs: pass,
                args: None,
                diagnostics: Vec::new(),
                resources: Vec::new(),
                skipped: true,
            })));
            return Ok(NodeOutcome::Complete);
        }

        // Resolve every dynamic read before running the module body, so a
        // `Pending` return never performs side effects or duplicates work.
        let mut pending = false;
        let ctx = match self.read_context(access)? {
            Some(c) => Some(c),
            None => {
                pending = true;
                None
            }
        };
        let mut bound_params = Vec::with_capacity(step.params.len());
        for (name, arg) in &step.params {
            let val = match arg {
                Arg::Value(v) => Some(*v),
                Arg::Param(p) => self.read_param(p, access)?,
                Arg::Derived { slot, .. } => self.read_logic(*slot, access)?.map(logic_to_param),
            };
            match val {
                Some(v) => bound_params.push((name.as_str(), v)),
                None => pending = true,
            }
        }
        let mut bound_inputs = Vec::with_capacity(step.inputs.len());
        for (name, source) in &step.inputs {
            match self.resolve_source(source, access)? {
                ResolvedSource::Pending => pending = true,
                ResolvedSource::Ready(input) => bound_inputs.push((name.as_str(), input)),
            }
        }
        if pending {
            return Ok(NodeOutcome::Pending);
        }
        let ctx = ctx.expect("resolved when not pending");
        let mut bind = Bind::new();
        for (name, value) in bound_params {
            bind = bind.param(name, value);
        }
        for (name, input) in bound_inputs {
            if let Some(input) = input {
                bind = bind.input(name, input);
            }
        }
        let _scope = observe::package_step(index, &step.name);
        let built = self
            .runner
            .instantiate(&ctx, &*step.module, &step.name, bind)?;
        for (res_ref, _) in &built.resources {
            access.read_host_state(RESOURCE_OP, resource_key(res_ref));
        }
        outputs.push(PackageValue::Step(Arc::new(StepResult {
            outputs: built.outputs,
            args: Some(built.args),
            diagnostics: built.diagnostics,
            resources: built.resources,
            skipped: false,
        })));
        Ok(NodeOutcome::Complete)
    }

    fn execute_outputs(
        &self,
        outputs: &mut Vec<PackageValue>,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<NodeOutcome<PackageValue, ModuleError>, ModuleError> {
        let mut pending = false;
        let ctx = match self.read_context(access)? {
            Some(c) => Some(c),
            None => {
                pending = true;
                None
            }
        };
        let mut runs = Vec::with_capacity(self.package.steps.len());
        for step in &self.package.steps {
            match &step.guard {
                None => runs.push(true),
                Some(g) => match self.read_logic(g.result, access)? {
                    Some(v) => runs.push(matches!(v, LogicValue::Flag(b) if b == g.holds)),
                    None => {
                        pending = true;
                        runs.push(false);
                    }
                },
            }
        }
        if pending {
            return Ok(NodeOutcome::Pending);
        }
        // Demand every active step so its diagnostics are collected and
        // unreferenced active steps still run, while skipped steps without
        // `otherwise` are never demanded.
        let mut step_results: Vec<Option<Arc<StepResult>>> =
            Vec::with_capacity(self.package.steps.len());
        for (i, &active) in runs.iter().enumerate() {
            if active {
                match self.read_step(i, access)? {
                    Some(res) => step_results.push(Some(res)),
                    None => {
                        pending = true;
                        step_results.push(None);
                    }
                }
            } else {
                step_results.push(None);
            }
        }
        let mut resolved_outputs = Vec::with_capacity(self.package.outputs.len());
        for o in &self.package.outputs {
            match self.resolve_source(&o.source, access)? {
                ResolvedSource::Pending => pending = true,
                ResolvedSource::Ready(input) => resolved_outputs.push((o, input)),
            }
        }
        if pending {
            return Ok(NodeOutcome::Pending);
        }
        let ctx = ctx.expect("resolved when not pending");
        let mut final_outputs = Outputs::new();
        for (o, input) in resolved_outputs {
            let value = pass_output(&o.name, input)?;
            if let Output::Material(m) = &value {
                let bound = |c: ChannelId| match c {
                    ChannelId::Param(p) => m.param(p).is_some(),
                    ChannelId::Aux(a) => m.aux(a).is_some(),
                };
                if !o.channels.iter().all(|c| bound(*c)) {
                    return Err(output_error(&o.name));
                }
                if let Some(t) = o.tiling {
                    let allowed = t.and(Tiling::of(ctx.grid));
                    if m.tiling().and(allowed) != allowed {
                        return Err(output_error(&o.name));
                    }
                }
            }
            final_outputs = final_outputs.with(o.name.clone(), value);
        }
        let mut diagnostics = Diagnostics::default();
        for (i, step) in self.package.steps.iter().enumerate() {
            if runs[i] {
                if let Some(res) = &step_results[i] {
                    diagnostics.entries.extend(res.diagnostics.iter().cloned());
                }
            } else {
                diagnostics.entries.push(Entry {
                    path: child_path(&ctx.path, &step.name),
                    module: step.id.clone(),
                    event: Event::Skipped,
                });
            }
        }
        outputs.push(PackageValue::Final(Arc::new(FinalResult {
            outputs: final_outputs,
            diagnostics,
            runs,
        })));
        Ok(NodeOutcome::Complete)
    }
}

impl<R: StepRunner> Executor for PackageExecutor<R> {
    type Value = PackageValue;
    type Node = PackageNode;
    type Error = ModuleError;

    fn execute(
        &mut self,
        node: &mut PackageNode,
        inputs: &[PackageValue],
        outputs: &mut Vec<PackageValue>,
        access: &mut NodeAccess<'_, PackageValue>,
    ) -> Result<NodeOutcome<PackageValue, ModuleError>, ModuleError> {
        match node {
            PackageNode::Slot => {
                outputs.extend_from_slice(inputs);
                Ok(NodeOutcome::Complete)
            }
            PackageNode::Logic => self.execute_logic(inputs, outputs),
            PackageNode::Step(i) => self.execute_step(*i, outputs, access),
            PackageNode::Outputs => self.execute_outputs(outputs, access),
        }
    }

    fn values_equal(&self, previous: &PackageValue, next: &PackageValue) -> bool {
        match (previous, next) {
            (PackageValue::Context(a), PackageValue::Context(b)) => a == b,
            (PackageValue::Param(a), PackageValue::Param(b)) => param_value_eq(*a, *b),
            (PackageValue::Input(a), PackageValue::Input(b)) => input_eq(a, b),
            (PackageValue::Logic(a), PackageValue::Logic(b)) => logic_value_eq(*a, *b),
            (PackageValue::Step(a), PackageValue::Step(b)) => {
                a.skipped == b.skipped
                    && outputs_eq(&a.outputs, &b.outputs)
                    && a.diagnostics == b.diagnostics
            }
            (PackageValue::Final(a), PackageValue::Final(b)) => {
                a.runs == b.runs
                    && outputs_eq(&a.outputs, &b.outputs)
                    && a.diagnostics == b.diagnostics
            }
            _ => false,
        }
    }

    fn describe(&self, node: &PackageNode) -> Option<String> {
        Some(match node {
            PackageNode::Slot => String::from("input slot"),
            PackageNode::Logic => {
                let n = self.package.logic.as_ref().map_or(0, |l| l.slots.len());
                format!("logic ({n} exprs)")
            }
            PackageNode::Step(i) => {
                let s = &self.package.steps[*i];
                format!("step {} ({})", s.name, s.id)
            }
            PackageNode::Outputs => format!("outputs ({})", self.package.interface.id),
        })
    }
}

/// Builds the [`ExecutionGraph`] and its [`Layout`] for `package`.
fn build_graph<R: StepRunner>(
    package: CompiledPackage,
    runner: R,
) -> (ExecutionGraph<PackageExecutor<R>>, Layout) {
    // Create with a placeholder layout, then populate real NodeIds before any
    // node runs.
    let placeholder = Layout {
        ctx_node: NodeId::new(0),
        param_nodes: Vec::new(),
        input_nodes: Vec::new(),
        logic_node: None,
        step_nodes: Vec::new(),
        output_node: NodeId::new(0),
    };
    let executor = PackageExecutor {
        package: package.clone(),
        layout: placeholder,
        scratch: Scratch::new(),
        runner,
    };
    let mut graph = ExecutionGraph::new(executor);

    let ctx_node = graph
        .add_node(PackageNode::Slot, vec!["ctx".into()], vec!["out".into()])
        .expect("ctx slot has one output");
    let _ = graph.set_node_label(ctx_node, "ctx");

    let mut param_nodes = Vec::with_capacity(package.interface.params.len());
    for decl in &package.interface.params {
        let key: Box<str> = format!("param:{}", decl.name).into_boxed_str();
        let node = graph
            .add_node(PackageNode::Slot, vec![key.clone()], vec!["out".into()])
            .expect("param slot has one output");
        let _ = graph.set_node_label(node, key);
        param_nodes.push((decl.name.to_string(), node));
    }

    let mut input_nodes = Vec::with_capacity(package.interface.inputs.len());
    for decl in &package.interface.inputs {
        let key: Box<str> = format!("input:{}", decl.name).into_boxed_str();
        let node = graph
            .add_node(PackageNode::Slot, vec![key.clone()], vec!["out".into()])
            .expect("input slot has one output");
        let _ = graph.set_node_label(node, key);
        input_nodes.push((decl.name.to_string(), node));
    }

    let logic_node = if let Some(logic) = &package.logic {
        let mut in_names: Vec<Box<str>> = Vec::with_capacity(1 + logic.inputs.len());
        in_names.push("ctx".into());
        for p in &logic.inputs {
            in_names.push(format!("param:{p}").into_boxed_str());
        }
        let out_names: Vec<Box<str>> = (0..logic.slots.len())
            .map(|i| format!("expr:{i}").into_boxed_str())
            .collect();
        let node = graph
            .add_node(PackageNode::Logic, in_names, out_names)
            .expect("logic node has at least one expression");
        let _ = graph.set_node_label(node, "logic");
        graph
            .connect(ctx_node, "out", node, "ctx")
            .expect("ctx wired");
        for p in &logic.inputs {
            let param_node = param_nodes
                .iter()
                .find(|(n, _)| n == p)
                .map(|(_, id)| *id)
                .expect("logic input is a declared param");
            let key = format!("param:{p}");
            graph
                .connect(param_node, "out", node, key.as_str())
                .expect("logic param wired");
        }
        Some(node)
    } else {
        None
    };

    let mut step_nodes = Vec::with_capacity(package.steps.len());
    for (i, step) in package.steps.iter().enumerate() {
        let node = graph
            .add_node(PackageNode::Step(i), Vec::new(), vec!["out".into()])
            .expect("step node has one output");
        let _ = graph.set_node_label(node, format!("step:{}", step.name));
        step_nodes.push(node);
    }

    let output_node = graph
        .add_node(PackageNode::Outputs, Vec::new(), vec!["out".into()])
        .expect("outputs node has one output");
    let _ = graph.set_node_label(output_node, "outputs");

    let layout = Layout {
        ctx_node,
        param_nodes,
        input_nodes,
        logic_node,
        step_nodes,
        output_node,
    };
    graph.executor_mut().layout = layout.clone();
    (graph, layout)
}

fn unwrap_graph_error(error: GraphError<ModuleError>) -> ModuleError {
    match error {
        GraphError::Node { source, .. } | GraphError::InvalidNode(source) => source,
        GraphError::RunReportFailed { source, .. } => unwrap_graph_error(*source),
        _ => ModuleError::body(ModuleErrorKind::Body("package execution graph failed")),
    }
}

/// Runs `package` once inside a caller's [`Context`] using `execution_graph`,
/// backing [`CompiledPackage`]'s [`Module::build`] implementation.
pub(super) fn run_in_context(
    package: &CompiledPackage,
    cx: &mut Context<'_>,
    args: &Args,
) -> Result<Outputs, ModuleError> {
    let _scope = observe::package_run(package.steps.len());
    let ctx = Arc::new(RunContext {
        grid: cx.grid(),
        path: cx.path().into(),
    });
    let (mut graph, layout) = build_graph(package.clone(), ContextRunner { cx });
    graph
        .set_input_value(layout.ctx_node, "ctx", PackageValue::Context(ctx))
        .expect("ctx input exists");
    for (name, node) in &layout.param_nodes {
        let key = format!("param:{name}");
        graph
            .set_input_value(*node, key.as_str(), PackageValue::Param(args.param(name)))
            .expect("param input exists");
    }
    for (name, node) in &layout.input_nodes {
        let key = format!("input:{name}");
        graph
            .set_input_value(*node, key.as_str(), PackageValue::Input(args.input(name)))
            .expect("package input exists");
    }
    graph
        .run_node(layout.output_node)
        .map_err(unwrap_graph_error)?;
    let final_val = match graph
        .node_outputs(layout.output_node)
        .and_then(|o| o.get("out"))
    {
        Some(PackageValue::Final(f)) => Arc::clone(f),
        _ => {
            return Err(ModuleError::body(ModuleErrorKind::Body(
                "no package output",
            )));
        }
    };
    graph
        .executor_mut()
        .runner
        .cx
        .push_diagnostics(final_val.diagnostics.entries.clone());
    Ok(final_val.outputs.clone())
}

/// Whether a step's guard held in a committed [`PackageSession::run`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StepApplicability {
    /// The step had no guard, or its guard held.
    Active,
    /// The step's guard did not hold; its module body did not run.
    Skipped,
}

/// Freshness of a step node's retained value according to `execution_graph`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StepFreshness {
    /// The step node's retained value is verified current for the graph's
    /// inputs.
    Current,
    /// The step node has an older value whose upstream inputs changed, and
    /// has not been re-evaluated (for example a skipped step or an
    /// undemanded `otherwise` pass-through after an upstream edit).
    Pending,
    /// The step node has never been demanded or evaluated.
    NeverRun,
}

impl StepFreshness {
    const fn from_node_status(status: NodeStatus) -> Self {
        match status {
            NodeStatus::Current => Self::Current,
            NodeStatus::Pending | NodeStatus::Waiting | NodeStatus::Blocked => Self::Pending,
            NodeStatus::NeverRun => Self::NeverRun,
        }
    }
}

/// Scheduler activity for a step node during a committed
/// [`PackageSession::run`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StepActivity {
    /// The step node executed and published a result in this run (building
    /// its module when active, or evaluating its `otherwise` pass-through
    /// when skipped and demanded).
    Executed,
    /// The step node was checked because an upstream re-ran, but every input
    /// it read compared equal so early cutoff reused its previous output.
    CutOff,
    /// Nothing the step node depended on was dirtied, so its previously
    /// verified output stayed current without scheduling the node.
    Cached,
    /// The step node was not demanded during this run (for example a skipped
    /// step with no consumer reading its `otherwise` output).
    NotDemanded,
}

/// What kind of committed value is available for a step via
/// [`PackageSession::step_outputs`] and [`PackageSession::step_args`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StepValue {
    /// Current outputs and checked [`Args`] built by the step's module.
    Built,
    /// Current pass-through outputs produced by the step's `otherwise`
    /// bindings while skipped (no [`Args`] because the module did not run).
    Otherwise,
    /// No current outputs are available (for example a skipped step without
    /// `otherwise`, or an undemanded `otherwise` that has never run or is
    /// pending).
    None,
}

/// Orthogonal inspection summary for one step from the last committed
/// [`PackageSession::run`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct StepInspection {
    /// Whether the step's guard held in the committed run.
    pub applicability: StepApplicability,
    /// Freshness of the step node's retained value, delegated from
    /// `execution_graph`.
    pub freshness: StepFreshness,
    /// What the scheduler did to the step node during the committed run.
    pub activity: StepActivity,
    /// What kind of committed value (if any) is available via
    /// [`PackageSession::step_outputs`] and [`PackageSession::step_args`].
    pub value: StepValue,
    /// Logical graph revision at which the step node was last published or
    /// verified by early cutoff (`0` if never evaluated).
    pub verified_at: u64,
    /// Logical graph revision at which the step node's output last changed
    /// (`0` if never published).
    pub changed_at: u64,
}

impl StepInspection {
    /// Whether the step was active in the committed run.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self.applicability, StepApplicability::Active)
    }

    /// Whether the step node's retained value is verified current.
    #[must_use]
    pub const fn is_current(self) -> bool {
        matches!(self.freshness, StepFreshness::Current)
    }

    /// Whether the step reused its previous result without re-executing in
    /// the committed run ([`StepActivity::CutOff`] or [`StepActivity::Cached`]).
    #[must_use]
    pub const fn reused(self) -> bool {
        matches!(self.activity, StepActivity::CutOff | StepActivity::Cached)
    }
}

/// Live `execution_graph` freshness and revision stamps for one step node,
/// independent of the last committed [`PackageSession::run`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct LiveStepState {
    /// Current `execution_graph` freshness of the step node.
    pub freshness: StepFreshness,
    /// Logical graph revision at which the step node was last published or
    /// verified by early cutoff (`0` if never evaluated).
    pub verified_at: u64,
    /// Logical graph revision at which the step node's output last changed
    /// (`0` if never published).
    pub changed_at: u64,
}

/// Summary of one committed [`PackageSession::run`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SessionRun {
    /// Logical graph revision committed by this run.
    pub revision: u64,
    /// Total `execution_graph` nodes published in this run (inputs, logic,
    /// steps, outputs).
    pub executed_nodes: usize,
    /// Total `execution_graph` nodes skipped by early cutoff in this run.
    pub cut_off_nodes: usize,
    /// Total executor attempts (including dynamic-read restarts).
    pub execution_attempts: usize,
    /// Dynamic-read restarts waiting for pending upstream nodes.
    pub suspended_attempts: usize,
    /// Active steps whose module body executed in this run.
    pub executed_steps: usize,
    /// Active steps skipped by early cutoff in this run.
    pub cut_off_steps: usize,
    /// Active steps untouched because nothing they depended on changed.
    pub cached_steps: usize,
    /// Guarded steps skipped because their guard did not hold.
    pub skipped_steps: usize,
}

/// One evaluated [`crate::logic`] expression usage from the last committed
/// [`PackageSession::run`], from [`PackageSession::expressions`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EvaluatedExpression<'a> {
    /// Deduplicated result slot in [`CompiledPackage::logic`].
    pub slot: usize,
    /// Owning step name, or empty for a package output's `select`.
    pub step: &'a str,
    /// How this usage site consumes [`Self::slot`].
    pub role: ExpressionRole<'a>,
    /// Expression label (`"<param> = <expr>"`, `"when = <expr>"`, etc.).
    pub label: &'a str,
    /// Expression source text as written at this usage site.
    pub source: &'a str,
    /// Value produced by the [`crate::logic`] program for [`Self::slot`]
    /// (placeholder zero for a derived parameter of a skipped step).
    pub value: LogicValue,
    /// Whether this usage was active in the committed run (always `true` for
    /// conditions; `true` for derived parameters whose owning step ran).
    pub active: bool,
}

/// Per-step state captured atomically into [`CommittedSnapshot`].
#[derive(Clone, Debug)]
struct CommittedStep {
    inspection: StepInspection,
    /// Retained step outputs/args when `inspection.value != StepValue::None`.
    result: Option<Arc<StepResult>>,
}

/// Coherent inspection snapshot of the last successful [`PackageSession::run`].
///
/// Kept apart from the live `ExecutionGraph` cache so a failed run or staged
/// edit never mixes generations across [`PackageSession::outputs`],
/// [`PackageSession::step_outputs`], [`PackageSession::step_args`],
/// [`PackageSession::step_inspection`], and [`PackageSession::expressions`],
/// while preserving `ExecutionGraph`'s internal caches for incremental
/// recovery.
#[derive(Clone, Debug)]
struct CommittedSnapshot {
    revision: u64,
    final_val: Arc<FinalResult>,
    steps: Vec<CommittedStep>,
    logic_values: Vec<LogicValue>,
}

/// An incremental, `execution_graph`-backed session over a
/// [`CompiledPackage`].
///
/// Edit parameters, inputs, grid or host resources between [`Self::run`]
/// calls to re-run only the affected logic expressions and steps, with early
/// cutoff on unchanged derived values and unchanged [`Material::digest`](dapple_material::Material::digest)s.
///
/// All snapshot inspection methods ([`Self::outputs`], [`Self::diagnostics`],
/// [`Self::step_inspection`], [`Self::step_outputs`], [`Self::step_args`],
/// [`Self::logic_values`], [`Self::expressions`], [`Self::guards`]) read a
/// coherent committed snapshot from the last successful [`Self::run`], so a
/// staged edit or a partially-failed run never mixes generations. Live
/// `execution_graph` state is exposed explicitly via
/// [`Self::graph_revision`], [`Self::committed_revision`], and
/// [`Self::live_step_state`].
pub struct PackageSession<H: ResourceHost = NoResources> {
    package: CompiledPackage,
    graph: ExecutionGraph<PackageExecutor<SessionRunner<H>>>,
    layout: Layout,
    grid: Grid,
    path: String,
    params: Vec<(String, ParamValue)>,
    inputs: Vec<(String, Option<Input>)>,
    committed: Option<CommittedSnapshot>,
}

impl<H: ResourceHost> fmt::Debug for PackageSession<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackageSession")
            .field("package", &self.package)
            .field("grid", &self.grid)
            .field("path", &self.path)
            .field("committed_revision", &self.committed_revision())
            .field("graph_revision", &self.graph_revision())
            .finish_non_exhaustive()
    }
}

impl<H: ResourceHost> PackageSession<H> {
    /// Creates a new session on `grid` with every parameter at its interface
    /// default and no inputs bound.
    #[must_use]
    pub fn new(package: CompiledPackage, grid: Grid, host: H) -> Self {
        let params: Vec<(String, ParamValue)> = package
            .interface
            .params
            .iter()
            .map(|p| (p.name.to_string(), p.default))
            .collect();
        let inputs: Vec<(String, Option<Input>)> = package
            .interface
            .inputs
            .iter()
            .map(|i| (i.name.to_string(), None))
            .collect();
        let (mut graph, layout) = build_graph(package.clone(), SessionRunner { host, cache: None });
        let ctx = Arc::new(RunContext {
            grid,
            path: String::new(),
        });
        graph
            .set_input_value(layout.ctx_node, "ctx", PackageValue::Context(ctx))
            .expect("ctx input exists");
        for ((name, value), (_, node)) in params.iter().zip(&layout.param_nodes) {
            let key = format!("param:{name}");
            graph
                .set_input_value(*node, key.as_str(), PackageValue::Param(*value))
                .expect("param input exists");
        }
        for ((name, value), (_, node)) in inputs.iter().zip(&layout.input_nodes) {
            let key = format!("input:{name}");
            graph
                .set_input_value(*node, key.as_str(), PackageValue::Input(value.clone()))
                .expect("package input exists");
        }
        Self {
            package,
            graph,
            layout,
            grid,
            path: String::new(),
            params,
            inputs,
            committed: None,
        }
    }

    /// The compiled package this session runs.
    #[must_use]
    pub const fn package(&self) -> &CompiledPackage {
        &self.package
    }

    /// The current realization grid.
    #[must_use]
    pub const fn grid(&self) -> Grid {
        self.grid
    }

    /// Changes the realization grid; unchanged grids invalidate nothing.
    pub fn set_grid(&mut self, grid: Grid) {
        if self.grid != grid {
            self.grid = grid;
            self.update_context();
        }
    }

    /// The root instance path (affecting step seeds and diagnostics).
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Sets the root instance path (empty by default); unchanged paths
    /// invalidate nothing.
    pub fn set_path(&mut self, path: impl Into<String>) {
        let path = path.into();
        if self.path != path {
            self.path = path;
            self.update_context();
        }
    }

    fn update_context(&mut self) {
        let ctx = Arc::new(RunContext {
            grid: self.grid,
            path: self.path.clone(),
        });
        self.graph
            .set_input_value(self.layout.ctx_node, "ctx", PackageValue::Context(ctx))
            .expect("ctx input exists");
        self.graph.invalidate_input("ctx");
    }

    /// The session's resource host.
    #[must_use]
    pub fn host(&self) -> &H {
        &self.graph.executor().runner.host
    }

    /// Mutable access to the session's resource host. Any resource whose
    /// resolved content changes is detected and invalidated on the next
    /// [`Self::run`].
    pub fn host_mut(&mut self) -> &mut H {
        &mut self.graph.executor_mut().runner.host
    }

    /// Attaches or detaches an [`InstanceCache`] used inside step modules.
    pub fn set_cache(&mut self, cache: Option<InstanceCache>) {
        self.graph.executor_mut().runner.cache = cache;
    }

    /// The attached [`InstanceCache`], if any.
    #[must_use]
    pub fn cache(&self) -> Option<&InstanceCache> {
        self.graph.executor().runner.cache.as_ref()
    }

    fn fail(&self, kind: ModuleErrorKind) -> ModuleError {
        ModuleError {
            path: self.path.clone(),
            kind: Box::new(kind),
        }
    }

    /// Sets package parameter `name` to `value`, invalidating only that
    /// parameter's dependents when its bits change.
    ///
    /// # Errors
    ///
    /// [`ModuleErrorKind::Unknown`] or [`ModuleErrorKind::InvalidParam`].
    pub fn set_param(&mut self, name: &str, value: ParamValue) -> Result<(), ModuleError> {
        let Some(index) = self
            .package
            .interface
            .params
            .iter()
            .position(|p| p.name == name)
        else {
            return Err(self.fail(ModuleErrorKind::Unknown(name.into())));
        };
        let decl = &self.package.interface.params[index];
        value.fits(decl.kind).map_err(|reason| {
            self.fail(ModuleErrorKind::InvalidParam {
                name: name.into(),
                reason,
            })
        })?;
        if !param_value_eq(self.params[index].1, value) {
            self.params[index].1 = value;
            let key = format!("param:{name}");
            let node = self.layout.param_nodes[index].1;
            self.graph
                .set_input_value(node, key.as_str(), PackageValue::Param(value))
                .expect("param input exists");
            self.graph.invalidate_input(key.as_str());
        }
        Ok(())
    }

    /// Binds package input `name` to `input`, invalidating only that input's
    /// dependents when it changes.
    ///
    /// # Errors
    ///
    /// [`ModuleErrorKind::Unknown`] or [`ModuleErrorKind::InvalidInput`].
    pub fn set_input(&mut self, name: &str, input: Input) -> Result<(), ModuleError> {
        let Some(index) = self
            .package
            .interface
            .inputs
            .iter()
            .position(|i| i.name == name)
        else {
            return Err(self.fail(ModuleErrorKind::Unknown(name.into())));
        };
        let decl = &self.package.interface.inputs[index];
        decl.check_shape(&input, self.grid)
            .map_err(|kind| self.fail(kind))?;
        let next = Some(input);
        if !input_eq(&self.inputs[index].1, &next) {
            self.inputs[index].1.clone_from(&next);
            let key = format!("input:{name}");
            let node = self.layout.input_nodes[index].1;
            self.graph
                .set_input_value(node, key.as_str(), PackageValue::Input(next))
                .expect("package input exists");
            self.graph.invalidate_input(key.as_str());
        }
        Ok(())
    }

    /// Unbinds package input `name`.
    ///
    /// # Errors
    ///
    /// [`ModuleErrorKind::Unknown`] if the interface declares no such input.
    pub fn clear_input(&mut self, name: &str) -> Result<(), ModuleError> {
        let Some(index) = self
            .package
            .interface
            .inputs
            .iter()
            .position(|i| i.name == name)
        else {
            return Err(self.fail(ModuleErrorKind::Unknown(name.into())));
        };
        if self.inputs[index].1.is_some() {
            self.inputs[index].1 = None;
            let key = format!("input:{name}");
            let node = self.layout.input_nodes[index].1;
            self.graph
                .set_input_value(node, key.as_str(), PackageValue::Input(None))
                .expect("package input exists");
            self.graph.invalidate_input(key.as_str());
        }
        Ok(())
    }

    /// Applies `bind` cleanly: every declared parameter takes its bound
    /// value (or interface default when absent), and every input takes its
    /// bound value (or unbound when absent), invalidating only bindings
    /// whose values changed.
    ///
    /// # Errors
    ///
    /// [`ModuleErrorKind::Unknown`], [`ModuleErrorKind::InvalidParam`], or
    /// [`ModuleErrorKind::InvalidInput`].
    pub fn apply_bind(&mut self, bind: &Bind) -> Result<(), ModuleError> {
        for (name, _) in bind.params() {
            if !self.package.interface.params.iter().any(|p| p.name == name) {
                return Err(self.fail(ModuleErrorKind::Unknown(name.into())));
            }
        }
        for (name, _) in bind.inputs() {
            if !self.package.interface.inputs.iter().any(|i| i.name == name) {
                return Err(self.fail(ModuleErrorKind::Unknown(name.into())));
            }
        }
        let next_params: Vec<(String, ParamValue)> = self
            .package
            .interface
            .params
            .iter()
            .map(|decl| {
                let v = bind
                    .params()
                    .filter(|(n, _)| *n == decl.name.as_ref())
                    .map(|(_, v)| v)
                    .last()
                    .unwrap_or(decl.default);
                v.fits(decl.kind).map_err(|reason| {
                    self.fail(ModuleErrorKind::InvalidParam {
                        name: decl.name.to_string(),
                        reason,
                    })
                })?;
                Ok((decl.name.to_string(), v))
            })
            .collect::<Result<_, ModuleError>>()?;
        let next_inputs: Vec<(String, Option<Input>)> = self
            .package
            .interface
            .inputs
            .iter()
            .map(|decl| {
                let bound = bind
                    .inputs()
                    .filter(|(n, _)| *n == decl.name.as_ref())
                    .map(|(_, i)| i.clone())
                    .last();
                if let Some(ref input) = bound {
                    decl.check_shape(input, self.grid)
                        .map_err(|kind| self.fail(kind))?;
                }
                Ok((decl.name.to_string(), bound))
            })
            .collect::<Result<_, ModuleError>>()?;

        for (i, (name, value)) in next_params.into_iter().enumerate() {
            if !param_value_eq(self.params[i].1, value) {
                self.params[i].1 = value;
                let key = format!("param:{name}");
                let node = self.layout.param_nodes[i].1;
                self.graph
                    .set_input_value(node, key.as_str(), PackageValue::Param(value))
                    .expect("param input exists");
                self.graph.invalidate_input(key.as_str());
            }
        }
        for (i, (name, value)) in next_inputs.into_iter().enumerate() {
            if !input_eq(&self.inputs[i].1, &value) {
                self.inputs[i].1.clone_from(&value);
                let key = format!("input:{name}");
                let node = self.layout.input_nodes[i].1;
                self.graph
                    .set_input_value(node, key.as_str(), PackageValue::Input(value))
                    .expect("package input exists");
                self.graph.invalidate_input(key.as_str());
            }
        }
        Ok(())
    }

    /// Applies the compiled preset `name` via [`Self::apply_bind`].
    ///
    /// # Errors
    ///
    /// [`ModuleErrorKind::Unknown`] if no preset named `name` exists.
    pub fn apply_preset(&mut self, name: &str) -> Result<(), ModuleError> {
        let bind = self
            .package
            .preset(name)
            .ok_or_else(|| self.fail(ModuleErrorKind::Unknown(name.into())))?;
        self.apply_bind(&bind)
    }

    /// Checks every resource previously resolved by any step against the
    /// current host, invalidating changed resource keys in `execution_graph`.
    fn refresh_resources(&mut self) {
        let mut stale_keys = Vec::new();
        {
            let host = &self.graph.executor().runner.host;
            for &node in &self.layout.step_nodes {
                let Some(PackageValue::Step(step)) =
                    self.graph.node_outputs(node).and_then(|o| o.get("out"))
                else {
                    continue;
                };
                for (res_ref, old_words) in &step.resources {
                    let current = host.resolve(res_ref).ok().map(|r| fingerprint_words(&r));
                    if current.as_ref() != Some(old_words) {
                        let key = ResourceKey::HostState {
                            op: RESOURCE_OP,
                            key: resource_key(res_ref),
                        };
                        if !stale_keys.contains(&key) {
                            stale_keys.push(key);
                        }
                    }
                }
            }
        }
        if !stale_keys.is_empty() {
            self.graph.invalidate_many(stale_keys);
        }
    }

    /// Walks `execution_graph`'s committed dependency edges backwards from
    /// `output_node` to identify which step nodes were demanded during the
    /// current run (active steps plus any skipped steps whose `otherwise`
    /// output was consumed directly or transitively).
    fn collect_demanded_steps(&self) -> Vec<bool> {
        let mut demanded = vec![false; self.layout.step_nodes.len()];
        let mut visited: Vec<NodeId> = Vec::with_capacity(self.layout.step_nodes.len() + 1);
        let mut stack = vec![self.layout.output_node];
        while let Some(node) = stack.pop() {
            if visited.contains(&node) {
                continue;
            }
            visited.push(node);
            if let Some(i) = self.layout.step_nodes.iter().position(|&n| n == node) {
                demanded[i] = true;
            }
            if let Some(deps) = self.graph.node_dependencies(node) {
                for dep in deps {
                    if let ResourceKey::NodeOutput { node: producer, .. } = dep
                        && self.layout.step_nodes.contains(producer)
                        && !visited.contains(producer)
                    {
                        stack.push(*producer);
                    }
                }
            }
        }
        demanded
    }

    /// Executes the dirty portion of the package graph and, on success,
    /// commits a coherent inspection snapshot.
    ///
    /// Package-boundary input and resource validation runs up front using the
    /// same rules as [`Context::instantiate`], so missing required inputs,
    /// grid/port mismatches, and invalid or missing bound resources (even in
    /// inactive branches) fail identically. On any error, the previously
    /// committed snapshot stays intact and coherent while `execution_graph`
    /// keeps its internal incremental caches for recovery.
    ///
    /// # Errors
    ///
    /// [`ModuleError`] when a required package input is missing, an input or
    /// bound resource fails validation, an expression traps or goes out of
    /// range, a step fails, or a package output breaks its declared semantics
    /// or tiling promise.
    pub fn run(&mut self) -> Result<SessionRun, ModuleError> {
        // Shared package-boundary validation (matches `Context::instantiate`
        // identically, including bound resources used only in inactive branches).
        {
            let host = &self.graph.executor().runner.host;
            for (i, decl) in self.package.interface.inputs.iter().enumerate() {
                decl.validate(self.inputs[i].1.as_ref(), self.grid, host)
                    .map_err(|kind| self.fail(kind))?;
            }
        }
        self.refresh_resources();
        let _scope = observe::package_run(self.package.steps.len());
        let report = self
            .graph
            .run_node_with_report(self.layout.output_node, ReportDetailMask::NONE)
            .map_err(unwrap_graph_error)?;

        let final_val = match self
            .graph
            .node_outputs(self.layout.output_node)
            .and_then(|o| o.get("out"))
        {
            Some(PackageValue::Final(f)) => Arc::clone(f),
            _ => return Err(self.fail(ModuleErrorKind::Body("no package output"))),
        };

        let demanded = self.collect_demanded_steps();
        let mut executed_steps = 0;
        let mut cut_off_steps = 0;
        let mut cached_steps = 0;
        let mut skipped_steps = 0;
        let mut steps = Vec::with_capacity(self.package.steps.len());

        for (i, &node) in self.layout.step_nodes.iter().enumerate() {
            let active = final_val.runs[i];
            let applicability = if active {
                StepApplicability::Active
            } else {
                StepApplicability::Skipped
            };
            let freshness = self
                .graph
                .node_status(node)
                .map_or(StepFreshness::NeverRun, StepFreshness::from_node_status);
            let verified_at = self.graph.node_verified_at(node).unwrap_or(0);
            let changed_at = self
                .graph
                .output_changed_at(node, OutputId::new(0))
                .unwrap_or(0);

            let executed = report.executed.iter().any(|d| d.node == node);
            let cut_off = !executed && report.cut_off.iter().any(|d| d.node == node);
            let activity = if executed {
                StepActivity::Executed
            } else if cut_off {
                StepActivity::CutOff
            } else if demanded[i] {
                StepActivity::Cached
            } else {
                StepActivity::NotDemanded
            };

            if !active {
                skipped_steps += 1;
            } else if executed {
                executed_steps += 1;
            } else if cut_off {
                cut_off_steps += 1;
            } else {
                cached_steps += 1;
            }

            let (value, result) = if freshness == StepFreshness::Current {
                match self.graph.node_outputs(node).and_then(|o| o.get("out")) {
                    Some(PackageValue::Step(res)) if active && !res.skipped => {
                        (StepValue::Built, Some(Arc::clone(res)))
                    }
                    Some(PackageValue::Step(res))
                        if !active
                            && res.skipped
                            && !self.package.steps[i].otherwise.is_empty() =>
                    {
                        (StepValue::Otherwise, Some(Arc::clone(res)))
                    }
                    _ => (StepValue::None, None),
                }
            } else {
                (StepValue::None, None)
            };

            steps.push(CommittedStep {
                inspection: StepInspection {
                    applicability,
                    freshness,
                    activity,
                    value,
                    verified_at,
                    changed_at,
                },
                result,
            });
        }

        let mut logic_values = Vec::new();
        if let Some(logic_node) = self.layout.logic_node
            && let Some(outs) = self.graph.node_outputs(logic_node)
        {
            let count = self.package.logic.as_ref().map_or(0, |l| l.slots.len());
            logic_values.reserve(count);
            for i in 0..count {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "expression counts fit in u32"
                )]
                if let Some(PackageValue::Logic(v)) = outs.get_by_id(OutputId::new(i as u32)) {
                    logic_values.push(*v);
                }
            }
        }

        let revision = self.graph.revision();
        let executed_nodes = report.executed.len();
        let cut_off_nodes = report.cut_off.len();
        let execution_attempts = report.execution_attempts;
        let suspended_attempts = report.suspended_attempts;

        self.committed = Some(CommittedSnapshot {
            revision,
            final_val,
            steps,
            logic_values,
        });

        Ok(SessionRun {
            revision,
            executed_nodes,
            cut_off_nodes,
            execution_attempts,
            suspended_attempts,
            executed_steps,
            cut_off_steps,
            cached_steps,
            skipped_steps,
        })
    }

    fn step_index(&self, step: &str) -> Option<usize> {
        self.package.steps.iter().position(|s| s.name == step)
    }

    /// Logical `execution_graph` revision committed by the last successful
    /// [`Self::run`], or `None` before any successful run.
    #[must_use]
    pub fn committed_revision(&self) -> Option<u64> {
        self.committed.as_ref().map(|c| c.revision)
    }

    /// Current live logical revision of the underlying `execution_graph`.
    ///
    /// Differs from [`Self::committed_revision`] whenever edits have been
    /// staged or a run failed partway after publishing upstream nodes.
    #[must_use]
    pub fn graph_revision(&self) -> u64 {
        self.graph.revision()
    }

    /// Live `execution_graph` freshness and revision stamps for `step`'s node,
    /// reflecting staged edits and partial progress even after a failed
    /// [`Self::run`].
    #[must_use]
    pub fn live_step_state(&self, step: &str) -> Option<LiveStepState> {
        let i = self.step_index(step)?;
        let node = self.layout.step_nodes[i];
        let freshness = self
            .graph
            .node_status(node)
            .map_or(StepFreshness::NeverRun, StepFreshness::from_node_status);
        let verified_at = self.graph.node_verified_at(node).unwrap_or(0);
        let changed_at = self
            .graph
            .output_changed_at(node, OutputId::new(0))
            .unwrap_or(0);
        Some(LiveStepState {
            freshness,
            verified_at,
            changed_at,
        })
    }

    /// Final package outputs from the last successful [`Self::run`].
    #[must_use]
    pub fn outputs(&self) -> Option<&Outputs> {
        self.committed.as_ref().map(|c| &c.final_val.outputs)
    }

    /// Written-order diagnostics from the last successful [`Self::run`].
    #[must_use]
    pub fn diagnostics(&self) -> Option<&Diagnostics> {
        self.committed.as_ref().map(|c| &c.final_val.diagnostics)
    }

    /// Orthogonal inspection summary for `step` from the last successful
    /// [`Self::run`].
    #[must_use]
    pub fn step_inspection(&self, step: &str) -> Option<StepInspection> {
        let i = self.step_index(step)?;
        self.committed.as_ref()?.steps.get(i).map(|s| s.inspection)
    }

    /// Orthogonal inspection summaries for every step in written order from
    /// the last successful [`Self::run`].
    pub fn step_inspections(&self) -> impl Iterator<Item = (&str, StepInspection)> + '_ {
        let steps = self.committed.as_ref().map_or(&[][..], |c| &c.steps[..]);
        self.package
            .steps
            .iter()
            .zip(steps)
            .map(|(s, st)| (s.name.as_str(), st.inspection))
    }

    /// Committed intermediate [`Outputs`] of `step` from the last successful
    /// [`Self::run`].
    ///
    /// Returns `Some` only when `step` has a verified current value in the
    /// committed snapshot ([`StepValue::Built`] for an active step, or
    /// [`StepValue::Otherwise`] for a skipped step whose `otherwise` output
    /// is current). Returns `None` before any successful run, when `step` was
    /// skipped without `otherwise`, or when an undemanded `otherwise` output
    /// has never run or is pending.
    #[must_use]
    pub fn step_outputs(&self, step: &str) -> Option<&Outputs> {
        let i = self.step_index(step)?;
        self.committed
            .as_ref()?
            .steps
            .get(i)?
            .result
            .as_deref()
            .map(|r| &r.outputs)
    }

    /// Committed resolved [`Args`] of `step` from the last successful
    /// [`Self::run`], or `None` when `step` has not run or was skipped.
    #[must_use]
    pub fn step_args(&self, step: &str) -> Option<&Args> {
        let i = self.step_index(step)?;
        let committed_step = self.committed.as_ref()?.steps.get(i)?;
        if committed_step.inspection.value != StepValue::Built {
            return None;
        }
        committed_step.result.as_deref()?.args.as_ref()
    }

    /// Raw deduplicated [`crate::logic`] slot values from the last successful
    /// [`Self::run`], in [`CompiledPackage::logic`] output slot order.
    #[must_use]
    pub fn logic_values(&self) -> &[LogicValue] {
        self.committed
            .as_ref()
            .map_or(&[], |c| c.logic_values.as_slice())
    }

    /// Every evaluated [`crate::logic`] expression usage (guards, `select`
    /// conditions, and derived parameters) from the last successful
    /// [`Self::run`].
    #[must_use]
    pub fn expressions(&self) -> Vec<EvaluatedExpression<'_>> {
        let (Some(logic), Some(committed)) = (&self.package.logic, &self.committed) else {
            return Vec::new();
        };
        logic
            .usages
            .iter()
            .filter_map(|u| {
                let &value = committed.logic_values.get(u.slot)?;
                let active = match u.role {
                    UsageRole::DerivedParam { step_index, .. } => {
                        committed.final_val.runs[step_index]
                    }
                    UsageRole::StepGuard { .. } | UsageRole::SelectCondition { .. } => true,
                };
                Some(EvaluatedExpression {
                    slot: u.slot,
                    step: &u.step,
                    role: u.role.as_public(),
                    label: &u.label,
                    source: &u.source,
                    value,
                    active,
                })
            })
            .collect()
    }

    /// For every guarded step in written order, `(step_name, held)` from the
    /// last successful [`Self::run`].
    #[must_use]
    pub fn guards(&self) -> Vec<(&str, bool)> {
        let Some(committed) = &self.committed else {
            return Vec::new();
        };
        self.package
            .steps
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                s.guard
                    .as_ref()
                    .map(|_| (s.name.as_str(), committed.final_val.runs[i]))
            })
            .collect()
    }

    /// Graphviz DOT representation of the underlying `execution_graph`,
    /// showing live dynamic dependencies.
    #[must_use]
    pub fn to_dot(&self) -> String {
        self.graph.to_dot()
    }
}
