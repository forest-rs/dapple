// Copyright 2026 the Dapple Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Building a program from expressions, and running it.

use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use execution_tape::host::{Host, HostContext, HostError, SigHash, ValueRef};
use execution_tape::math::LIBM_VERSION;
use execution_tape::program::{VERSION_MAJOR, VERSION_MINOR};
use execution_tape::trace::TraceMask;
use execution_tape::value::{FuncId, FuncRef, UnitId, Value as TapeValue};
use execution_tape::verifier::VerifiedProgram;
use execution_tape::vm::{Limits, Trap, Vm};

use super::check::{Scope, Typed};
use super::emit::{TRAP_CLAMP, TRAP_OVERFLOW, emit, span_location};
use super::error::{Error, ErrorKind, RunError, RunErrorKind};
use super::syntax::parse;
use super::{Span, Type, Value};

/// The evaluation contract: what a program's results depend on besides
/// its encoded bytes.
///
/// From the high bits down: `execution_tape`'s wire format version (major,
/// minor; 16 bits each), the `libm` release its math is defined as
/// ([`LIBM_VERSION`], 8 bits per part) and this crate's version of what the
/// language means (8 bits). A fingerprint of a program's behavior is this
/// word and the bytes ([`Program::content_words`]).
pub const CONTRACT: u64 =
    ((VERSION_MAJOR as u64) << 48) | ((VERSION_MINOR as u64) << 32) | (LIBM << 8) | LANGUAGE;

/// [`LIBM_VERSION`], a byte per part: 0.2.16 is `0x00_02_10`.
const LIBM: u64 = version_word(LIBM_VERSION);

/// `major.minor.patch`, each part a decimal below 256, as one byte per
/// part. Anything else fails to compile where it is used in a constant.
pub(super) const fn version_word(version: &str) -> u64 {
    let bytes = version.as_bytes();
    let (mut word, mut part, mut parts, mut digits) = (0_u64, 0_u64, 0, 0);
    let mut i = 0;
    while i <= bytes.len() {
        if i == bytes.len() || bytes[i] == b'.' {
            assert!(digits > 0 && part < 256, "a version part is a byte");
            word = (word << 8) | part;
            (part, parts, digits) = (0, parts + 1, 0);
        } else {
            assert!(bytes[i].is_ascii_digit(), "a version is decimal");
            part = part * 10 + (bytes[i] - b'0') as u64;
            digits += 1;
            assert!(digits <= 3, "a version part is a byte");
        }
        i += 1;
    }
    assert!(parts == 3, "a version has three parts");
    word
}

/// The meaning of the language, versioned: bump when the same source
/// should compute something else.
const LANGUAGE: u64 = 1;

/// Inputs, then expressions, checked as they are added: see the
/// [module docs](super).
#[derive(Clone, Debug, Default)]
pub struct Builder {
    inputs: Vec<(String, Type)>,
    expressions: Vec<Typed>,
    /// Each expression's condition, if it has one: an earlier flag
    /// result, and the value it must have for the expression to run.
    conditions: Vec<Option<(usize, bool)>>,
}

impl Builder {
    /// No inputs and no expressions.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares input `name` of type `ty`: the program's next argument.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::DuplicateInput`] for a name already declared.
    pub fn input(&mut self, name: &str, ty: Type) -> Result<usize, Error> {
        if self.inputs.iter().any(|(n, _)| n == name) {
            return Err(Error::new(
                Span::default(),
                ErrorKind::DuplicateInput(name.to_string()),
            ));
        }
        self.inputs.push((name.to_string(), ty));
        Ok(self.inputs.len() - 1)
    }

    /// Adds `source`, an expression over the inputs declared so far whose
    /// result is a `ty`: the program's next result. Returns its index.
    ///
    /// # Errors
    ///
    /// The first thing wrong with it, with where it is in `source`.
    pub fn expression(&mut self, source: &str, ty: Type) -> Result<usize, Error> {
        self.add(source, ty, None)
    }

    /// Like [`Self::expression`], but reuses an earlier unconditioned
    /// expression of type `ty` if its parsed and type-checked tree is
    /// structurally identical (ignoring whitespace and redundant parentheses).
    ///
    /// Returns `(index, added)` where `added` is `true` if a new expression
    /// was appended and `false` if an existing one was reused.
    ///
    /// # Errors
    ///
    /// As [`Self::expression`].
    pub fn expression_unique(&mut self, source: &str, ty: Type) -> Result<(usize, bool), Error> {
        let tree = parse(source)?;
        let typed = Scope {
            inputs: &self.inputs,
        }
        .elaborate(&tree, Some(ty))?;
        if let Some(i) = self
            .expressions
            .iter()
            .zip(&self.conditions)
            .position(|(existing, cond)| cond.is_none() && existing.same_tree(&typed))
        {
            return Ok((i, false));
        }
        self.expressions.push(typed);
        self.conditions.push(None);
        Ok((self.expressions.len() - 1, true))
    }

    /// Adds `source` as [`Self::expression`] does, to run only where result
    /// `condition` (an earlier flag expression) is `holds`. Where it is not,
    /// none of `source` runs, so nothing in it can stop the run, and its
    /// result is its type's zero: `0.0`, `0` or `false`, a placeholder for a
    /// value nothing needs.
    ///
    /// This is how a value that is needed only sometimes (a parameter of a
    /// step that runs only when a flag holds) costs nothing, and cannot
    /// fail, when it is not needed.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Condition`] if `condition` is no earlier flag
    /// expression; otherwise as [`Self::expression`].
    pub fn expression_when(
        &mut self,
        source: &str,
        ty: Type,
        condition: usize,
        holds: bool,
    ) -> Result<usize, Error> {
        if self.expressions.get(condition).map(|e| e.ty) != Some(Type::Flag) {
            return Err(Error::new(Span::default(), ErrorKind::Condition(condition)));
        }
        self.add(source, ty, Some((condition, holds)))
    }

    fn add(
        &mut self,
        source: &str,
        ty: Type,
        condition: Option<(usize, bool)>,
    ) -> Result<usize, Error> {
        let tree = parse(source)?;
        let typed = Scope {
            inputs: &self.inputs,
        }
        .elaborate(&tree, Some(ty))?;
        self.expressions.push(typed);
        self.conditions.push(condition);
        Ok(self.expressions.len() - 1)
    }

    /// Compiles every expression into one verified tape program.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Tape`] if the tape does not build or verify, which is a
    /// bug in this crate.
    pub fn build(self) -> Result<Program, Error> {
        let emitted = emit(&self.inputs, &self.expressions, &self.conditions)?;
        Ok(Program {
            program: Arc::new(emitted.program),
            bytes: Arc::from(emitted.bytes),
            spans: Arc::from(emitted.spans),
            inputs: self.inputs.iter().map(|(_, t)| *t).collect(),
            outputs: self.expressions.iter().map(|e| e.ty).collect(),
            instructions: emitted.instructions,
            fuel: emitted.instructions,
        })
    }
}

/// A host for a program that calls none: the VM needs one.
#[derive(Debug)]
struct NoHost;

impl Host for NoHost {
    fn call(
        &mut self,
        _symbol: &str,
        _sig_hash: SigHash,
        _args: &[ValueRef<'_>],
        _rets: &mut [TapeValue],
        _ctx: HostContext<'_, '_>,
    ) -> Result<u64, HostError> {
        Err(HostError::UnknownSymbol)
    }
}

/// A VM with one installed program, kept inside a [`Scratch`].
struct Installed {
    program: Arc<VerifiedProgram>,
    vm: Vm<NoHost>,
    unit: UnitId,
}

/// Reusable caller-owned execution state for running [`Program`]s.
///
/// Keeps an installed VM and argument/result buffers across runs so repeated
/// evaluations of a [`Program`] avoid re-allocating or re-installing it,
/// while keeping [`Program`] itself immutable and `Send + Sync`. One
/// `Scratch` can run different programs sequentially; switching programs or
/// recovering from a trap installs a fresh VM and reuses the buffers.
#[derive(Default)]
pub struct Scratch {
    installed: Option<Installed>,
    args: Vec<TapeValue>,
    results: Vec<TapeValue>,
}

impl Scratch {
    /// Empty scratch space; the first [`Program::run_with`] installs the
    /// program on demand.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            installed: None,
            args: Vec::new(),
            results: Vec::new(),
        }
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scratch")
            .field("installed", &self.installed.is_some())
            .finish_non_exhaustive()
    }
}

/// Compiled expressions: one verified tape function from the inputs to
/// one result per expression. Built by a [`Builder`].
///
/// Immutable and `Send + Sync`: share freely across threads and run with
/// [`Self::run_with`] on a worker-owned [`Scratch`], or [`Self::run`] for
/// one-off calls.
#[derive(Clone)]
pub struct Program {
    program: Arc<VerifiedProgram>,
    bytes: Arc<[u8]>,
    spans: Arc<[(usize, Span)]>,
    inputs: Vec<Type>,
    outputs: Vec<Type>,
    instructions: u64,
    fuel: u64,
}

impl fmt::Debug for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Program")
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("bytes", &self.bytes.len())
            .field("instructions", &self.instructions)
            .field("fuel", &self.fuel)
            .finish_non_exhaustive()
    }
}

impl Program {
    /// The inputs' types, in argument order.
    #[must_use]
    pub fn inputs(&self) -> &[Type] {
        &self.inputs
    }

    /// The results' types, one per expression in the order added.
    #[must_use]
    pub fn outputs(&self) -> &[Type] {
        &self.outputs
    }

    /// The encoded tape program. The same expressions over the same inputs
    /// always encode to the same bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The verified tape program.
    #[must_use]
    pub fn tape(&self) -> &VerifiedProgram {
        &self.program
    }

    /// What a fingerprint of the program's behavior takes: [`CONTRACT`],
    /// the bytes' length, then the bytes as little-endian words, the last
    /// padded with zeros.
    pub fn content_words(&self) -> impl Iterator<Item = u64> + '_ {
        let words = self.bytes.chunks(8).map(|c| {
            let mut w = [0_u8; 8];
            w[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(w)
        });
        [CONTRACT, self.bytes.len() as u64].into_iter().chain(words)
    }

    /// Instructions in the program. Nothing branches backward, so no run
    /// executes more; a run executes fewer where `?:`, `&&` or `||` skip
    /// code, or a condition skips an expression.
    #[must_use]
    pub const fn instructions(&self) -> u64 {
        self.instructions
    }

    /// The fuel a run may spend, one per instruction executed. At first
    /// [`Self::instructions`], which every run fits in.
    #[must_use]
    pub const fn fuel(&self) -> u64 {
        self.fuel
    }

    /// Sets the fuel a run may spend.
    pub const fn set_fuel(&mut self, fuel: u64) {
        self.fuel = fuel;
    }

    fn limits(&self) -> Limits {
        Limits {
            fuel: self.fuel,
            max_call_depth: 1,
            max_host_calls: 0,
            ..Limits::default()
        }
    }

    fn install(&self) -> Result<Installed, RunError> {
        let mut vm = Vm::new(NoHost, self.limits());
        let unit = vm
            .install(Arc::clone(&self.program))
            .map_err(|e| RunError {
                expression: None,
                span: None,
                kind: RunErrorKind::Trap(e.to_string()),
            })?;
        Ok(Installed {
            program: Arc::clone(&self.program),
            vm,
            unit,
        })
    }

    /// Runs the program on `inputs`, one value per input in order, and
    /// returns one value per expression.
    ///
    /// Allocates a fresh [`Scratch`] per call; use [`Self::run_with`] in hot
    /// loops to reuse the VM and buffers.
    ///
    /// # Errors
    ///
    /// [`RunErrorKind::Inputs`] for inputs of the wrong count or types;
    /// otherwise what stopped the run, naming the expression and source span
    /// it was in.
    pub fn run(&self, inputs: &[Value]) -> Result<Vec<Value>, RunError> {
        let mut scratch = Scratch::new();
        self.run_with(&mut scratch, inputs)
    }

    /// Runs the program on `inputs` using `scratch`, reusing its VM when the
    /// same program is already installed and its argument/result buffers.
    ///
    /// # Errors
    ///
    /// [`RunErrorKind::Inputs`] for inputs of the wrong count or types;
    /// otherwise what stopped the run, naming the expression and source span
    /// it was in.
    pub fn run_with(
        &self,
        scratch: &mut Scratch,
        inputs: &[Value],
    ) -> Result<Vec<Value>, RunError> {
        if inputs.len() != self.inputs.len()
            || inputs.iter().zip(&self.inputs).any(|(v, t)| v.ty() != *t)
        {
            return Err(RunError {
                expression: None,
                span: None,
                kind: RunErrorKind::Inputs,
            });
        }
        let limits = self.limits();
        let reuse = scratch
            .installed
            .as_ref()
            .is_some_and(|i| Arc::ptr_eq(&i.program, &self.program));
        if !reuse {
            scratch.installed = Some(self.install()?);
        }
        let installed = scratch.installed.as_mut().expect("installed above");
        installed.vm.set_limits(limits);

        scratch.args.clear();
        scratch.args.extend(inputs.iter().map(|v| match *v {
            Value::Scalar(x) => TapeValue::F32(x),
            Value::Integer(n) => TapeValue::U32(n),
            Value::Flag(b) => TapeValue::Bool(b),
        }));
        scratch.results.clear();
        let ran = installed.vm.run_into(
            FuncRef::new(installed.unit, FuncId(0)),
            &scratch.args,
            &mut scratch.results,
            TraceMask::NONE,
            None,
            None,
        );
        if let Err(trap) = ran {
            // Drop the VM rather than trusting it after a trap.
            scratch.installed = None;
            let (expression, span) = span_location(&self.spans, trap.span_id);
            let kind = match trap.trap {
                Trap::FuelExceeded => RunErrorKind::OutOfFuel,
                Trap::TrapCode(TRAP_OVERFLOW) => RunErrorKind::Overflow,
                Trap::TrapCode(TRAP_CLAMP) | Trap::ClampBoundsInvalid => RunErrorKind::ClampBounds,
                Trap::DivByZero => RunErrorKind::DivisionByZero,
                _ => RunErrorKind::Trap(trap.to_string()),
            };
            return Err(RunError {
                expression,
                span,
                kind,
            });
        }
        if scratch.results.len() != self.outputs.len() {
            scratch.installed = None;
            return Err(RunError {
                expression: None,
                span: None,
                kind: RunErrorKind::Trap(alloc::format!(
                    "returned {} values",
                    scratch.results.len()
                )),
            });
        }
        let mut out = Vec::with_capacity(scratch.results.len());
        for (v, t) in scratch.results.iter().zip(&self.outputs) {
            out.push(match (v, t) {
                (TapeValue::F32(x), Type::Scalar) => Value::Scalar(*x),
                (TapeValue::U32(n), Type::Integer) => Value::Integer(*n),
                (TapeValue::Bool(b), Type::Flag) => Value::Flag(*b),
                (other, _) => {
                    scratch.installed = None;
                    return Err(RunError {
                        expression: None,
                        span: None,
                        kind: RunErrorKind::Trap(alloc::format!("returned {other:?}")),
                    });
                }
            });
        }
        Ok(out)
    }
}
