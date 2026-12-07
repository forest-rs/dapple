// Copyright 2026 the Dapple Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for [`PackageSession`]: incremental re-execution, early cutoff,
//! dynamic conditional reads, host resource invalidation, coherent snapshots
//! across failures, orthogonal freshness/applicability/activity inspection,
//! separated expression identity vs usage, and differential equivalence
//! against fresh [`Context::instantiate`].

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use dapple_field::program::Fingerprint;
use dapple_field::{Domain, Edge, ImageLevel, PortType, SampleImage, SamplePolicy, Value};
use dapple_material::module::{
    Args, Bind, Context, Input, InputDecl, InputKind, InstanceCache, Interface, Module,
    ModuleError, ModuleErrorKind, ModuleId, Output, OutputDecl, OutputKind, Outputs, ParamDecl,
    ParamKind, ParamValue, Unit,
};
use dapple_material::resource::{
    NoResources, Resolved, ResourceError, ResourceHost, ResourceRef, ResourceRequest,
};
use dapple_material::{Channel, Grid, Material, Param};
use dapple_raster::typed::ReductionPolicy;
use glam::{Vec2, Vec3};

use super::compile::{CompiledPackage, EdgeSource, EdgeTarget, ExpressionRole};
use super::guard_tests::LAYERS;
use super::tests::{Dirt, Paint, grid};
use super::{
    Package, PackageSession, Registry, StepActivity, StepApplicability, StepFreshness, StepValue,
};

/// Stain module instrumented with a build counter to prove skipped and
/// cut-off steps never execute.
struct CountingStain {
    builds: Arc<AtomicUsize>,
}

impl Module for CountingStain {
    fn interface(&self) -> Interface {
        Interface {
            id: ModuleId::new("test.stain", 1),
            doc: "stain".into(),
            params: vec![ParamDecl {
                name: "amount".into(),
                kind: ParamKind::Scalar {
                    unit: Unit::Fraction,
                    range: [0.0, 1.0],
                },
                default: ParamValue::Scalar(0.1),
                doc: "".into(),
            }],
            inputs: vec![InputDecl {
                name: "base".into(),
                kind: InputKind::Material,
                required: true,
                doc: "".into(),
            }],
            outputs: vec![OutputDecl {
                name: "material".into(),
                kind: OutputKind::Material,
                doc: "".into(),
            }],
        }
    }

    fn build(&self, _cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError> {
        self.builds.fetch_add(1, Ordering::Relaxed);
        let mut m = args
            .material("base")
            .cloned()
            .ok_or(ModuleError::body(ModuleErrorKind::Body("base")))?;
        let c = match m.param(Param::BaseColor) {
            Some(Channel::Constant(Value::Vector3(c))) => *c,
            _ => Vec3::ONE,
        };
        let t = args.scalar("amount");
        m.set_param(
            Param::BaseColor,
            Channel::Constant(Value::Vector3(c.lerp(Vec3::new(0.2, 0.4, 0.1), t))),
        )?;
        Ok(Outputs::new().with("material", Output::Material(m)))
    }
}

/// Paint module instrumented with a build counter.
struct CountingPaint {
    builds: Arc<AtomicUsize>,
}

impl Module for CountingPaint {
    fn interface(&self) -> Interface {
        Paint.interface()
    }

    fn build(&self, cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError> {
        self.builds.fetch_add(1, Ordering::Relaxed);
        Paint.build(cx, args)
    }
}

/// Dirt module instrumented with a build counter.
struct CountingDirt {
    builds: Arc<AtomicUsize>,
}

impl Module for CountingDirt {
    fn interface(&self) -> Interface {
        Dirt.interface()
    }

    fn build(&self, cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError> {
        self.builds.fetch_add(1, Ordering::Relaxed);
        Dirt.build(cx, args)
    }
}

/// Module that fails with a body error when `fail` is `true`, and otherwise
/// tints its base material by `amount` and embeds its derived instance seed
/// into `Roughness` so path/seed changes are observable in outputs.
struct FallibleTint {
    builds: Arc<AtomicUsize>,
}

impl Module for FallibleTint {
    fn interface(&self) -> Interface {
        Interface {
            id: ModuleId::new("test.fallible", 1),
            doc: "fallible tint".into(),
            params: vec![
                ParamDecl {
                    name: "fail".into(),
                    kind: ParamKind::Flag,
                    default: ParamValue::Flag(false),
                    doc: "".into(),
                },
                ParamDecl {
                    name: "amount".into(),
                    kind: ParamKind::Scalar {
                        unit: Unit::Fraction,
                        range: [0.0, 1.0],
                    },
                    default: ParamValue::Scalar(0.25),
                    doc: "".into(),
                },
            ],
            inputs: vec![InputDecl {
                name: "base".into(),
                kind: InputKind::Material,
                required: true,
                doc: "".into(),
            }],
            outputs: vec![OutputDecl {
                name: "material".into(),
                kind: OutputKind::Material,
                doc: "".into(),
            }],
        }
    }

    fn build(&self, _cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError> {
        self.builds.fetch_add(1, Ordering::Relaxed);
        if args.flag("fail") {
            return Err(ModuleError::body(ModuleErrorKind::Body("forced failure")));
        }
        let mut m = args
            .material("base")
            .cloned()
            .ok_or(ModuleError::body(ModuleErrorKind::Body("base")))?;
        let c = match m.param(Param::BaseColor) {
            Some(Channel::Constant(Value::Vector3(c))) => *c,
            _ => Vec3::ONE,
        };
        let t = args.scalar("amount");
        m.set_param(
            Param::BaseColor,
            Channel::Constant(Value::Vector3(c.lerp(Vec3::new(0.1, 0.2, 0.8), t))),
        )?;
        // Encode low bits of the path-derived seed into Roughness so path
        // edits change the output digest deterministically.
        #[expect(
            clippy::cast_precision_loss,
            reason = "small masked integer fits cleanly in f32"
        )]
        let r = ((args.seed("roughness") & 0xFF) as f32) / 255.0;
        m.set_param(
            Param::SpecularRoughness,
            Channel::Constant(Value::Scalar(r)),
        )?;
        Ok(Outputs::new().with("material", Output::Material(m)))
    }
}

/// Module accepting a flag parameter so tests can share a flag expression
/// between a derived parameter and a guard.
struct FlagPaint;

impl Module for FlagPaint {
    fn interface(&self) -> Interface {
        Interface {
            id: ModuleId::new("test.flag_paint", 1),
            doc: "flag paint".into(),
            params: vec![ParamDecl {
                name: "bright".into(),
                kind: ParamKind::Flag,
                default: ParamValue::Flag(false),
                doc: "".into(),
            }],
            inputs: vec![],
            outputs: vec![OutputDecl {
                name: "material".into(),
                kind: OutputKind::Material,
                doc: "".into(),
            }],
        }
    }

    fn build(&self, cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError> {
        let mut m = Material::new(cx.grid());
        let color = if args.flag("bright") {
            Vec3::new(0.9, 0.9, 0.9)
        } else {
            Vec3::new(0.2, 0.2, 0.2)
        };
        m.set_param(Param::BaseColor, Channel::Constant(Value::Vector3(color)))?;
        Ok(Outputs::new().with("material", Output::Material(m)))
    }
}

/// Mutable host for testing resource invalidation, disappearance/return, and
/// wrong-type / non-periodic validation.
#[derive(Clone)]
struct MutableHost {
    state: ResourceState,
}

#[derive(Clone, Copy, Debug)]
enum ResourceState {
    ScalarPeriodic(f32),
    ScalarClamped(f32),
    MaskPeriodic(f32),
    Missing,
}

impl MutableHost {
    fn scalar(value: f32) -> Self {
        Self {
            state: ResourceState::ScalarPeriodic(value),
        }
    }
}

impl ResourceHost for MutableHost {
    fn resolve(&self, reference: &ResourceRef) -> Result<Resolved, ResourceError> {
        if reference.0 != "albedo_mask" {
            return Err(ResourceError::NotFound(reference.clone()));
        }
        let (port, domain, value, tag) = match self.state {
            ResourceState::Missing => return Err(ResourceError::NotFound(reference.clone())),
            ResourceState::ScalarPeriodic(v) => (
                PortType::Scalar,
                Domain::periodic(1, 1).expect("domain"),
                v,
                0_u128,
            ),
            ResourceState::ScalarClamped(v) => (PortType::Scalar, Domain::Plane, v, 1_u128),
            ResourceState::MaskPeriodic(v) => (
                PortType::Mask,
                Domain::periodic(1, 1).expect("domain"),
                v,
                2_u128,
            ),
        };
        let level = ImageLevel::new(2, 2, Vec2::splat(0.5), vec![value; 4]).expect("level");
        let fp = Fingerprint((tag << 64) | u128::from(value.to_bits()));
        let image = SampleImage::typed(
            port,
            SamplePolicy::Linear,
            domain,
            Vec2::ZERO,
            vec![level],
            fp,
        )
        .expect("image");
        Ok(Resolved {
            content: fp,
            image,
            mips: ReductionPolicy::Average,
        })
    }
}

/// Step reading a host resource and tinting a base material by its texel 0.
struct ResourceTint {
    builds: Arc<AtomicUsize>,
}

impl Module for ResourceTint {
    fn interface(&self) -> Interface {
        Interface {
            id: ModuleId::new("test.res_tint", 1),
            doc: "tint from resource".into(),
            params: vec![],
            inputs: vec![
                InputDecl {
                    name: "base".into(),
                    kind: InputKind::Material,
                    required: true,
                    doc: "".into(),
                },
                InputDecl {
                    name: "tex".into(),
                    kind: InputKind::Resource(ResourceRequest {
                        port: PortType::Scalar,
                        periodic: true,
                    }),
                    required: true,
                    doc: "".into(),
                },
            ],
            outputs: vec![OutputDecl {
                name: "material".into(),
                kind: OutputKind::Material,
                doc: "".into(),
            }],
        }
    }

    fn build(&self, _cx: &mut Context<'_>, args: &Args) -> Result<Outputs, ModuleError> {
        self.builds.fetch_add(1, Ordering::Relaxed);
        let mut m = args.material("base").cloned().expect("base");
        let res = args.resource("tex").expect("tex");
        let factor = res.image.levels()[0].values()[0];
        let c = match m.param(Param::BaseColor) {
            Some(Channel::Constant(Value::Vector3(c))) => *c,
            _ => Vec3::ONE,
        };
        m.set_param(
            Param::BaseColor,
            Channel::Constant(Value::Vector3((c * factor).clamp(Vec3::ZERO, Vec3::ONE))),
        )?;
        Ok(Outputs::new().with("material", Output::Material(m)))
    }
}

#[test]
fn session_runs_incrementally_with_early_cutoff_and_full_inspection() {
    let paint_builds = Arc::new(AtomicUsize::new(0));
    let dirt_builds = Arc::new(AtomicUsize::new(0));
    let stain_builds = Arc::new(AtomicUsize::new(0));
    let reg = Registry::new()
        .with(Arc::new(CountingPaint {
            builds: Arc::clone(&paint_builds),
        }))
        .with(Arc::new(CountingDirt {
            builds: Arc::clone(&dirt_builds),
        }))
        .with(Arc::new(CountingStain {
            builds: Arc::clone(&stain_builds),
        }));
    let package = Package::from_json(LAYERS).expect("reads");
    let compiled = reg.compile(&package).expect("compiles");

    // Static step & wiring inspection.
    let step_names: Vec<&str> = compiled.steps().map(|s| s.name).collect();
    assert_eq!(step_names, ["paint", "bare", "dirt", "moss"]);
    let edges = compiled.edges();
    assert!(edges.iter().any(|e| {
        e.from
            == EdgeSource::StepOutput {
                step: "dirt".into(),
                output: "material".into(),
            }
            && e.to
                == EdgeTarget::StepInput {
                    step: "moss".into(),
                    input: "base".into(),
                }
            && e.conditional
    }));
    assert!(edges.iter().any(|e| {
        matches!(e.from, EdgeSource::LogicExpr { .. })
            && e.to
                == EdgeTarget::StepGuard {
                    step: "moss".into(),
                }
    }));

    // Run 1: painted=true, dirt=0.25 (default), moss=0.0 (default).
    let mut session = compiled.session(grid());
    assert_eq!(session.committed_revision(), None);
    session.set_path("wall");
    let r1 = session.run().expect("run 1");
    assert_eq!(session.committed_revision(), Some(r1.revision));
    assert_eq!(session.graph_revision(), r1.revision);
    assert_eq!(r1.executed_steps, 2, "paint and dirt ran");
    assert_eq!(r1.skipped_steps, 2, "bare and moss skipped");
    assert_eq!(paint_builds.load(Ordering::Relaxed), 1);
    assert_eq!(dirt_builds.load(Ordering::Relaxed), 1);
    assert_eq!(stain_builds.load(Ordering::Relaxed), 0);

    let paint_i = session.step_inspection("paint").unwrap();
    assert_eq!(paint_i.applicability, StepApplicability::Active);
    assert_eq!(paint_i.freshness, StepFreshness::Current);
    assert_eq!(paint_i.activity, StepActivity::Executed);
    assert_eq!(paint_i.value, StepValue::Built);

    let bare_i = session.step_inspection("bare").unwrap();
    assert_eq!(bare_i.applicability, StepApplicability::Skipped);
    assert_eq!(bare_i.freshness, StepFreshness::NeverRun);
    assert_eq!(bare_i.activity, StepActivity::NotDemanded);
    assert_eq!(bare_i.value, StepValue::None);

    let dirt_i = session.step_inspection("dirt").unwrap();
    assert_eq!(dirt_i.applicability, StepApplicability::Active);
    assert_eq!(dirt_i.freshness, StepFreshness::Current);
    assert_eq!(dirt_i.activity, StepActivity::Executed);
    assert_eq!(dirt_i.value, StepValue::Built);

    let moss_i = session.step_inspection("moss").unwrap();
    assert_eq!(moss_i.applicability, StepApplicability::Skipped);
    assert_eq!(moss_i.freshness, StepFreshness::Current);
    assert_eq!(moss_i.activity, StepActivity::Executed);
    assert_eq!(moss_i.value, StepValue::Otherwise);

    // Intermediate outputs and resolved Args inspection.
    let paint_mat = session
        .step_outputs("paint")
        .and_then(|o| o.material("material"))
        .expect("paint output");
    let dirt_mat = session
        .step_outputs("dirt")
        .and_then(|o| o.material("material"))
        .expect("dirt output");
    assert_ne!(paint_mat.digest(), dirt_mat.digest());
    assert!(
        session.step_outputs("bare").is_none(),
        "skipped without otherwise"
    );
    let moss_pass = session
        .step_outputs("moss")
        .and_then(|o| o.material("material"))
        .expect("moss otherwise passes dirt through");
    assert_eq!(moss_pass.digest(), dirt_mat.digest());
    assert_eq!(
        session
            .step_args("dirt")
            .expect("dirt args")
            .scalar("amount"),
        0.25
    );
    assert!(session.step_args("bare").is_none());
    assert!(session.step_args("moss").is_none());

    // Guard booleans and logic expression inspection: 4 deduplicated slots,
    // 6 distinct usage sites.
    assert_eq!(
        session.guards(),
        [
            ("paint", true),
            ("bare", false),
            ("dirt", true),
            ("moss", false),
        ]
    );
    assert_eq!(session.logic_values().len(), 4);
    let exprs = session.expressions();
    // 7 distinct usages across 4 deduplicated slots (`dirt`'s `otherwise`
    // also compiles its `base` select under `unless dirt > 0.0`).
    assert_eq!(exprs.len(), 7);
    let moss_amount = exprs
        .iter()
        .find(|e| {
            e.step == "moss" && matches!(e.role, ExpressionRole::DerivedParam { param: "amount" })
        })
        .expect("moss amount usage");
    assert!(!moss_amount.active, "moss amount expr skipped when moss=0");

    // Matches fresh Context::instantiate bit for bit (materials + diagnostics).
    let mut cx = Context::new(grid(), &NoResources);
    let fresh = cx
        .instantiate(&compiled, "wall", Bind::new())
        .expect("fresh");
    assert_eq!(session.outputs().expect("outputs"), &fresh);
    assert_eq!(
        &session.diagnostics().expect("diag").entries[..],
        &cx.diagnostics().entries[1..]
    );
    assert!(session.to_dot().contains("step:paint"));

    // Reset build counters after the fresh comparison call above.
    paint_builds.store(0, Ordering::Relaxed);
    dirt_builds.store(0, Ordering::Relaxed);
    stain_builds.store(0, Ordering::Relaxed);

    // Run 2: enable moss=0.6 -> ONLY moss executes; paint & dirt read
    // unchanged guard outputs of `logic` so early cutoff skips both!
    session
        .set_param("moss", ParamValue::Scalar(0.6))
        .expect("set moss");
    let r2 = session.run().expect("run 2");
    assert_eq!(r2.executed_steps, 1);
    assert_eq!(r2.cut_off_steps, 2);
    assert_eq!(r2.skipped_steps, 1);
    assert_eq!(paint_builds.load(Ordering::Relaxed), 0);
    assert_eq!(dirt_builds.load(Ordering::Relaxed), 0);
    assert_eq!(stain_builds.load(Ordering::Relaxed), 1);
    assert_eq!(
        session.step_inspection("paint").unwrap().activity,
        StepActivity::CutOff
    );
    assert_eq!(
        session.step_inspection("dirt").unwrap().activity,
        StepActivity::CutOff
    );
    let moss_i2 = session.step_inspection("moss").unwrap();
    assert_eq!(moss_i2.applicability, StepApplicability::Active);
    assert_eq!(moss_i2.activity, StepActivity::Executed);
    assert_eq!(moss_i2.value, StepValue::Built);
    assert_eq!(
        session
            .step_args("moss")
            .expect("moss args")
            .scalar("amount"),
        0.5
    );
    assert!(
        session
            .expressions()
            .iter()
            .find(|e| e.step == "moss" && matches!(e.role, ExpressionRole::DerivedParam { .. }))
            .unwrap()
            .active
    );

    // Run 3: moss=0.8 -> min(moss, 0.5) is still 0.5 -> early cutoff! ZERO builds!
    session
        .set_param("moss", ParamValue::Scalar(0.8))
        .expect("set moss");
    let r3 = session.run().expect("run 3");
    assert_eq!(r3.executed_steps, 0);
    assert_eq!(r3.cut_off_steps, 3, "paint, dirt and moss all cut off");
    assert_eq!(r3.skipped_steps, 1);
    let moss_i3 = session.step_inspection("moss").unwrap();
    assert_eq!(moss_i3.activity, StepActivity::CutOff);
    assert!(moss_i3.reused());
    assert_eq!(stain_builds.load(Ordering::Relaxed), 1);

    // Run 4: flip painted=false -> paint skipped (no otherwise -> Value::None),
    // bare executes, dirt switches dynamically to bare, moss updates!
    session
        .set_param("painted", ParamValue::Flag(false))
        .expect("set painted");
    let r4 = session.run().expect("run 4");
    assert_eq!(r4.executed_steps, 3, "bare, dirt, moss");
    assert_eq!(r4.skipped_steps, 1, "paint");
    let paint_i4 = session.step_inspection("paint").unwrap();
    assert_eq!(paint_i4.applicability, StepApplicability::Skipped);
    assert_eq!(paint_i4.value, StepValue::None);
    assert!(session.step_outputs("paint").is_none());
    assert!(session.step_args("paint").is_none());
    assert_eq!(
        session.step_inspection("bare").unwrap().activity,
        StepActivity::Executed
    );
    assert_eq!(
        session.step_inspection("dirt").unwrap().activity,
        StepActivity::Executed
    );
    assert_eq!(
        session.step_inspection("moss").unwrap().activity,
        StepActivity::Executed
    );

    let mut cx = Context::new(grid(), &NoResources);
    let fresh = cx
        .instantiate(
            &compiled,
            "wall",
            Bind::new().flag("painted", false).scalar("moss", 0.8),
        )
        .expect("fresh");
    assert_eq!(session.outputs().expect("outputs"), &fresh);
    assert_eq!(
        &session.diagnostics().expect("diag").entries[..],
        &cx.diagnostics().entries[1..]
    );
}

const RESOURCE_PKG: &str = r#"{
  "format": "dapple.package",
  "version": 1,
  "interface": {
    "module": { "name": "test.res_pkg", "version": 1 },
    "params": [
      { "name": "apply_tint", "type": { "flag": { "default": true } } }
    ],
    "inputs": [
      { "name": "tex", "type": { "resource": { "port": "scalar", "periodic": true } }, "required": true }
    ],
    "outputs": [{ "name": "material", "type": "material" }]
  },
  "requires": {
    "capabilities": [
      { "name": "dapple.graph", "version": 1 },
      { "name": "dapple.resources", "version": 1 },
      { "name": "dapple.logic", "version": 2 }
    ],
    "modules": [
      { "name": "test.paint", "version": 1 },
      { "name": "test.res_tint", "version": 1 }
    ]
  },
  "body": {
    "steps": [
      { "name": "paint", "module": { "name": "test.paint", "version": 1 } },
      {
        "name": "tint",
        "module": { "name": "test.res_tint", "version": 1 },
        "when": "apply_tint",
        "inputs": {
          "base": { "output": { "step": "paint", "output": "material" } },
          "tex": { "input": "tex" }
        },
        "otherwise": { "material": "base" }
      }
    ],
    "outputs": { "material": { "step": "tint", "output": "material" } }
  }
}"#;

#[test]
fn session_invalidates_only_steps_whose_host_resource_changed() {
    let paint_builds = Arc::new(AtomicUsize::new(0));
    let tint_builds = Arc::new(AtomicUsize::new(0));
    let reg = Registry::new()
        .with(Arc::new(CountingPaint {
            builds: Arc::clone(&paint_builds),
        }))
        .with(Arc::new(ResourceTint {
            builds: Arc::clone(&tint_builds),
        }));
    let compiled = reg
        .compile(&Package::from_json(RESOURCE_PKG).expect("reads"))
        .expect("compiles");

    let mut session = compiled.session_with_host(grid(), MutableHost::scalar(0.5));
    session
        .set_input(
            "tex",
            Input::Resource(ResourceRef(String::from("albedo_mask"))),
        )
        .expect("bind");
    let r1 = session.run().expect("run 1");
    assert_eq!(r1.executed_steps, 2);
    let m1 = session
        .outputs()
        .unwrap()
        .material("material")
        .unwrap()
        .clone();

    // No change -> 0 steps run.
    let r2 = session.run().expect("run 2");
    assert_eq!(r2.executed_steps, 0);
    assert_eq!(paint_builds.load(Ordering::Relaxed), 1);
    assert_eq!(tint_builds.load(Ordering::Relaxed), 1);

    // Mutate the host resource -> ONLY `tint` re-runs, `paint` stays Cached!
    session.host_mut().state = ResourceState::ScalarPeriodic(0.25);
    let r3 = session.run().expect("run 3");
    assert_eq!(r3.executed_steps, 1);
    assert_eq!(r3.cached_steps, 1);
    assert_eq!(
        session.step_inspection("paint").unwrap().activity,
        StepActivity::Cached
    );
    assert_eq!(
        session.step_inspection("tint").unwrap().activity,
        StepActivity::Executed
    );
    assert_eq!(paint_builds.load(Ordering::Relaxed), 1);
    assert_eq!(tint_builds.load(Ordering::Relaxed), 2);
    let m3 = session.outputs().unwrap().material("material").unwrap();
    assert_ne!(m1.digest(), m3.digest());
}

/// P1 #1 regression: successful run -> partial failure (upstream step publishes
/// generation B before downstream fails) -> committed inspection stays
/// coherently at generation A, live graph state reflects partial progress,
/// and recovery advances cleanly to generation C without re-running the
/// already-current upstream step.
#[test]
fn partial_failure_preserves_coherent_snapshot_and_recovers_incrementally() {
    const PKG: &str = r#"{
      "format": "dapple.package",
      "version": 1,
      "interface": {
        "module": { "name": "test.partial_fail", "version": 1 },
        "params": [
          { "name": "paint_color", "type": { "color": { "default": [0.8, 0.2, 0.1] } } },
          { "name": "fail", "type": { "flag": { "default": false } } },
          { "name": "amount", "type": { "scalar": { "unit": "fraction", "range": [0.0, 1.0], "default": 0.25 } } }
        ],
        "outputs": [{ "name": "material", "type": "material" }]
      },
      "requires": {
        "capabilities": [{ "name": "dapple.graph", "version": 1 }],
        "modules": [
          { "name": "test.paint", "version": 1 },
          { "name": "test.fallible", "version": 1 }
        ]
      },
      "body": {
        "steps": [
          {
            "name": "paint",
            "module": { "name": "test.paint", "version": 1 },
            "params": { "color": { "param": "paint_color" } }
          },
          {
            "name": "tint",
            "module": { "name": "test.fallible", "version": 1 },
            "params": {
              "fail": { "param": "fail" },
              "amount": { "param": "amount" }
            },
            "inputs": { "base": { "output": { "step": "paint", "output": "material" } } }
          }
        ],
        "outputs": { "material": { "step": "tint", "output": "material" } }
      }
    }"#;

    let paint_builds = Arc::new(AtomicUsize::new(0));
    let tint_builds = Arc::new(AtomicUsize::new(0));
    let reg = Registry::new()
        .with(Arc::new(CountingPaint {
            builds: Arc::clone(&paint_builds),
        }))
        .with(Arc::new(FallibleTint {
            builds: Arc::clone(&tint_builds),
        }));
    let compiled = reg
        .compile(&Package::from_json(PKG).expect("reads"))
        .expect("compiles");

    let mut session = compiled.session(grid());
    session.set_path("wall");

    // Generation A: succeeds.
    let r1 = session.run().expect("gen A succeeds");
    let gen_a_final = session.outputs().unwrap().clone();
    let gen_a_diag = session.diagnostics().unwrap().clone();
    let gen_a_paint_out = session.step_outputs("paint").unwrap().clone();
    let gen_a_paint_color = session.step_args("paint").unwrap().color("color");
    let gen_a_paint_insp = session.step_inspection("paint").unwrap();
    let gen_a_tint_out = session.step_outputs("tint").unwrap().clone();
    assert_eq!(paint_builds.load(Ordering::Relaxed), 1);
    assert_eq!(tint_builds.load(Ordering::Relaxed), 1);

    // Generation B: edit `paint_color` AND trigger `fail = true` downstream.
    let gen_b_color = Vec3::new(0.1, 0.9, 0.2);
    session
        .set_param("paint_color", ParamValue::Color(gen_b_color))
        .expect("set color");
    session
        .set_param("fail", ParamValue::Flag(true))
        .expect("set fail");
    let err = session.run().expect_err("gen B fails in tint");
    assert_eq!(err.path, "wall/tint");
    assert_eq!(*err.kind, ModuleErrorKind::Body("forced failure"));
    // Upstream `paint` executed during the failed attempt...
    assert_eq!(paint_builds.load(Ordering::Relaxed), 2);
    assert_eq!(tint_builds.load(Ordering::Relaxed), 2);

    // ...yet EVERY committed inspection API remains coherently at generation A!
    assert_eq!(session.committed_revision(), Some(r1.revision));
    assert!(
        session.graph_revision() > r1.revision,
        "live graph advanced past committed revision"
    );
    assert_eq!(session.outputs().unwrap(), &gen_a_final);
    assert_eq!(session.diagnostics().unwrap(), &gen_a_diag);
    assert_eq!(session.step_outputs("paint").unwrap(), &gen_a_paint_out);
    assert_eq!(
        session.step_args("paint").unwrap().color("color"),
        gen_a_paint_color
    );
    assert_eq!(session.step_inspection("paint").unwrap(), gen_a_paint_insp);
    assert_eq!(session.step_outputs("tint").unwrap(), &gen_a_tint_out);

    // Meanwhile, live graph state explicitly reports that `paint` already
    // verified at a newer revision while `tint` is still pending.
    let live_paint = session.live_step_state("paint").unwrap();
    let live_tint = session.live_step_state("tint").unwrap();
    assert_eq!(live_paint.freshness, StepFreshness::Current);
    assert!(live_paint.verified_at > r1.revision);
    assert_eq!(live_tint.freshness, StepFreshness::Pending);

    // Generation C: clear `fail = false`, keeping `gen_b_color`. `paint` MUST
    // reuse its already-current generation B cache without rebuilding!
    session
        .set_param("fail", ParamValue::Flag(false))
        .expect("clear fail");
    let r3 = session.run().expect("gen C recovers");
    assert_eq!(paint_builds.load(Ordering::Relaxed), 2, "paint reused");
    assert_eq!(tint_builds.load(Ordering::Relaxed), 3, "tint rebuilt");
    assert_eq!(
        session.step_inspection("paint").unwrap().activity,
        StepActivity::Cached
    );
    assert_eq!(
        session.step_inspection("tint").unwrap().activity,
        StepActivity::Executed
    );
    assert_eq!(session.committed_revision(), Some(r3.revision));
    assert_eq!(session.graph_revision(), r3.revision);
    assert_eq!(
        session.step_args("paint").unwrap().color("color"),
        gen_b_color
    );
    assert_ne!(session.step_outputs("paint").unwrap(), &gen_a_paint_out);

    // Matches fresh Context::instantiate bit-for-bit.
    let mut cx = Context::new(grid(), &NoResources);
    let fresh = cx
        .instantiate(
            &compiled,
            "wall",
            Bind::new().color("paint_color", gen_b_color),
        )
        .expect("fresh");
    assert_eq!(session.outputs().unwrap(), &fresh);
    assert_eq!(
        &session.diagnostics().unwrap().entries[..],
        &cx.diagnostics().entries[1..]
    );
}

/// P1 #2 regression: an invalid or nonexistent bound resource used ONLY by an
/// inactive branch must fail in `PackageSession::run` identically to
/// `Context::instantiate`.
#[test]
fn invalid_resource_in_inactive_branch_matches_context_instantiate() {
    let reg = Registry::new()
        .with(Arc::new(Paint))
        .with(Arc::new(ResourceTint {
            builds: Arc::new(AtomicUsize::new(0)),
        }));
    let compiled = reg
        .compile(&Package::from_json(RESOURCE_PKG).expect("reads"))
        .expect("compiles");

    for (label, host_state, res_name) in [
        (
            "missing_name",
            ResourceState::ScalarPeriodic(0.5),
            "missing",
        ),
        ("host_missing", ResourceState::Missing, "albedo_mask"),
        (
            "wrong_type",
            ResourceState::MaskPeriodic(0.5),
            "albedo_mask",
        ),
        (
            "not_periodic",
            ResourceState::ScalarClamped(0.5),
            "albedo_mask",
        ),
    ] {
        let host = MutableHost { state: host_state };
        let bind = Bind::new()
            .flag("apply_tint", false)
            .input("tex", Input::Resource(ResourceRef(String::from(res_name))));

        let mut cx = Context::new(grid(), &host);
        let ctx_err = cx
            .instantiate(&compiled, "wall", bind.clone())
            .expect_err("Context::instantiate rejects invalid bound resource");

        let mut session = compiled.session_with_host(grid(), host);
        session.set_path("wall");
        session.apply_bind(&bind).expect("staging allows resource");
        let sess_err = session
            .run()
            .expect_err("PackageSession::run rejects invalid bound resource");

        assert_eq!(sess_err.path, ctx_err.path, "{label}");
        assert_eq!(sess_err.kind, ctx_err.kind, "{label}");
    }
}

/// P1 #2 regression: resource disappears -> fails -> returns (both same and
/// modified content) -> cleanly recovers.
#[test]
fn resource_disappears_and_returns_recovers_cleanly() {
    let tint_builds = Arc::new(AtomicUsize::new(0));
    let reg = Registry::new()
        .with(Arc::new(Paint))
        .with(Arc::new(ResourceTint {
            builds: Arc::clone(&tint_builds),
        }));
    let compiled = reg
        .compile(&Package::from_json(RESOURCE_PKG).expect("reads"))
        .expect("compiles");

    let res_ref = ResourceRef(String::from("albedo_mask"));
    let mut session = compiled.session_with_host(grid(), MutableHost::scalar(0.5));
    session.set_path("wall");
    session
        .set_input("tex", Input::Resource(res_ref.clone()))
        .expect("bind");

    let r1 = session.run().expect("run 1");
    let out_05 = session.outputs().unwrap().clone();
    assert_eq!(tint_builds.load(Ordering::Relaxed), 1);

    // Resource disappears: fails at package boundary and preserves committed snapshot.
    session.host_mut().state = ResourceState::Missing;
    let err = session.run().expect_err("missing resource fails");
    assert_eq!(err.path, "wall");
    assert_eq!(
        *err.kind,
        ModuleErrorKind::Resource(ResourceError::NotFound(res_ref.clone()))
    );
    assert_eq!(session.committed_revision(), Some(r1.revision));
    assert_eq!(session.outputs().unwrap(), &out_05);

    // Resource returns with SAME content -> recovers cleanly without rebuilding tint.
    session.host_mut().state = ResourceState::ScalarPeriodic(0.5);
    let r2 = session.run().expect("recovers with same content");
    assert_eq!(r2.executed_steps, 0);
    assert_eq!(tint_builds.load(Ordering::Relaxed), 1);
    assert_eq!(session.outputs().unwrap(), &out_05);

    // Resource disappears again, then returns with NEW content -> rebuilds tint!
    session.host_mut().state = ResourceState::Missing;
    assert!(session.run().is_err());
    session.host_mut().state = ResourceState::ScalarPeriodic(0.25);
    let r3 = session.run().expect("recovers with new content");
    assert_eq!(r3.executed_steps, 1);
    assert_eq!(tint_builds.load(Ordering::Relaxed), 2);

    let fresh_host = MutableHost::scalar(0.25);
    let mut cx = Context::new(grid(), &fresh_host);
    let fresh = cx
        .instantiate(
            &compiled,
            "wall",
            Bind::new().input("tex", Input::Resource(res_ref)),
        )
        .expect("fresh");
    assert_eq!(session.outputs().unwrap(), &fresh);
}

/// P2 #1 regression: active -> skipped -> active transitions never present
/// stale active outputs as current while skipped, and cleanly recover when
/// re-activated.
#[test]
fn active_skipped_active_never_exposes_stale_outputs() {
    let reg = Registry::new()
        .with(Arc::new(Paint))
        .with(Arc::new(Dirt))
        .with(Arc::new(CountingStain {
            builds: Arc::new(AtomicUsize::new(0)),
        }));
    let compiled = reg
        .compile(&Package::from_json(LAYERS).expect("reads"))
        .expect("compiles");

    let mut session = compiled.session(grid());
    session.set_path("wall");

    // 1. Active (`painted = true`).
    session.run().expect("run 1");
    let paint_out_1 = session.step_outputs("paint").expect("paint active").clone();
    assert_eq!(
        session.step_inspection("paint").unwrap().value,
        StepValue::Built
    );

    // 2. Skipped (`painted = false`): `paint` has no `otherwise`, so it must
    //    not expose stale outputs or args.
    session
        .set_param("painted", ParamValue::Flag(false))
        .expect("skip paint");
    session.run().expect("run 2");
    let insp = session.step_inspection("paint").unwrap();
    assert_eq!(insp.applicability, StepApplicability::Skipped);
    assert_eq!(insp.value, StepValue::None);
    assert!(session.step_outputs("paint").is_none());
    assert!(session.step_args("paint").is_none());

    // After `output_node` dropped `paint` in run 2, an unrelated edit leaves
    // `paint` NotDemanded and still exposing no outputs.
    session
        .set_param("dirt", ParamValue::Scalar(0.5))
        .expect("change dirt");
    session.run().expect("run 2b");
    let insp2b = session.step_inspection("paint").unwrap();
    assert_eq!(insp2b.applicability, StepApplicability::Skipped);
    assert_eq!(insp2b.activity, StepActivity::NotDemanded);
    assert_eq!(insp2b.value, StepValue::None);
    assert!(session.step_outputs("paint").is_none());

    // 3. Re-activated (`painted = true`): recovers exact active output!
    session
        .set_param("painted", ParamValue::Flag(true))
        .expect("reactivate paint");
    session.run().expect("run 3");
    let insp = session.step_inspection("paint").unwrap();
    assert_eq!(insp.applicability, StepApplicability::Active);
    assert_eq!(insp.freshness, StepFreshness::Current);
    assert_eq!(insp.value, StepValue::Built);
    assert_eq!(session.step_outputs("paint").unwrap(), &paint_out_1);
    assert!(session.step_args("paint").is_some());
}

/// P2 #1 regression: a skipped step WITH `otherwise` that is NOT consumed
/// (undemanded) accurately reports `NeverRun` / `Pending` freshness without
/// forcing evaluation and never returns stale outputs.
#[test]
fn undemanded_otherwise_reports_freshness_without_forcing_evaluation() {
    const PKG: &str = r#"{
      "format": "dapple.package",
      "version": 1,
      "interface": {
        "module": { "name": "test.undemanded_otherwise", "version": 1 },
        "params": [
          { "name": "use_moss", "type": { "flag": { "default": false } } },
          { "name": "read_moss", "type": { "flag": { "default": false } } },
          { "name": "dirt", "type": { "scalar": { "unit": "fraction", "range": [0.0, 1.0], "default": 0.2 } } }
        ],
        "outputs": [{ "name": "material", "type": "material" }]
      },
      "requires": {
        "capabilities": [
          { "name": "dapple.graph", "version": 1 },
          { "name": "dapple.logic", "version": 2 }
        ],
        "modules": [
          { "name": "test.paint", "version": 1 },
          { "name": "test.dirt", "version": 1 },
          { "name": "test.stain", "version": 1 }
        ]
      },
      "body": {
        "steps": [
          { "name": "paint", "module": { "name": "test.paint", "version": 1 } },
          {
            "name": "dirt",
            "module": { "name": "test.dirt", "version": 1 },
            "params": { "amount": { "param": "dirt" } },
            "inputs": { "base": { "output": { "step": "paint", "output": "material" } } }
          },
          {
            "name": "moss",
            "module": { "name": "test.stain", "version": 1 },
            "when": "use_moss",
            "params": { "amount": { "value": { "scalar": 0.4 } } },
            "inputs": { "base": { "output": { "step": "dirt", "output": "material" } } },
            "otherwise": { "material": "base" }
          }
        ],
        "outputs": {
          "material": {
            "select": {
              "when": "read_moss",
              "then": { "step": "moss", "output": "material" },
              "else": { "step": "dirt", "output": "material" }
            }
          }
        }
      }
    }"#;

    let stain_builds = Arc::new(AtomicUsize::new(0));
    let reg = Registry::new()
        .with(Arc::new(Paint))
        .with(Arc::new(Dirt))
        .with(Arc::new(CountingStain {
            builds: Arc::clone(&stain_builds),
        }));
    let compiled = reg
        .compile(&Package::from_json(PKG).expect("reads"))
        .expect("compiles");

    let mut session = compiled.session(grid());

    // 1. Skipped + undemanded on initial run: moss has never been evaluated.
    session.run().expect("run 1");
    let i1 = session.step_inspection("moss").unwrap();
    assert_eq!(i1.applicability, StepApplicability::Skipped);
    assert_eq!(i1.freshness, StepFreshness::NeverRun);
    assert_eq!(i1.activity, StepActivity::NotDemanded);
    assert_eq!(i1.value, StepValue::None);
    assert_eq!(i1.verified_at, 0);
    assert_eq!(i1.changed_at, 0);
    assert!(session.step_outputs("moss").is_none());
    assert_eq!(stain_builds.load(Ordering::Relaxed), 0);

    // 2. Active (`use_moss = true`), still unconsumed by output -> runs because
    //    active steps always run for diagnostics, producing Built outputs.
    session
        .set_param("use_moss", ParamValue::Flag(true))
        .expect("enable moss");
    session.run().expect("run 2");
    let i2 = session.step_inspection("moss").unwrap();
    assert_eq!(i2.applicability, StepApplicability::Active);
    assert_eq!(i2.freshness, StepFreshness::Current);
    assert_eq!(i2.activity, StepActivity::Executed);
    assert_eq!(i2.value, StepValue::Built);
    assert!(session.step_outputs("moss").is_some());
    assert_eq!(stain_builds.load(Ordering::Relaxed), 1);

    // 3. Back to skipped (`use_moss = false`) while `read_moss = false`:
    //    `output_node` still had `moss` in its Run 2 deps, so `execution_graph`
    //    transitions `moss` to its fresh `otherwise` pass-through (0 module
    //    builds — NEVER stale active output!) and `output_node` drops `moss`.
    session
        .set_param("use_moss", ParamValue::Flag(false))
        .expect("disable moss");
    session.run().expect("run 3");
    let i3 = session.step_inspection("moss").unwrap();
    assert_eq!(i3.applicability, StepApplicability::Skipped);
    assert_eq!(i3.freshness, StepFreshness::Current);
    assert_eq!(i3.value, StepValue::Otherwise);
    assert_eq!(
        session.step_outputs("moss").unwrap(),
        session.step_outputs("dirt").unwrap(),
        "must reflect current otherwise pass-through, never stale active output"
    );
    assert!(session.step_args("moss").is_none());
    assert_eq!(stain_builds.load(Ordering::Relaxed), 1);

    // 4. Now that `output_node` has dropped `moss`, mutate `dirt` while `moss`
    //    remains skipped and undemanded: `moss` is NOT scheduled at all,
    //    `execution_graph` marks it `Pending`, and `step_outputs` returns `None`
    //    without forcing evaluation!
    session
        .set_param("dirt", ParamValue::Scalar(0.8))
        .expect("change dirt");
    session.run().expect("run 4");
    let i4 = session.step_inspection("moss").unwrap();
    assert_eq!(i4.applicability, StepApplicability::Skipped);
    assert_eq!(i4.freshness, StepFreshness::Pending);
    assert_eq!(i4.activity, StepActivity::NotDemanded);
    assert_eq!(i4.value, StepValue::None);
    assert!(
        session.step_outputs("moss").is_none(),
        "stale otherwise pass-through must not be presented as current"
    );
    assert_eq!(stain_builds.load(Ordering::Relaxed), 1);

    // 5. Demand `moss` while skipped (`read_moss = true`): now `otherwise`
    //    updates to the new `dirt = 0.8` without building `stain`!
    session
        .set_param("read_moss", ParamValue::Flag(true))
        .expect("read moss");
    session.run().expect("run 5");
    let i5 = session.step_inspection("moss").unwrap();
    assert_eq!(i5.applicability, StepApplicability::Skipped);
    assert_eq!(i5.freshness, StepFreshness::Current);
    assert_eq!(i5.activity, StepActivity::Executed);
    assert_eq!(i5.value, StepValue::Otherwise);
    assert_eq!(
        session.step_outputs("moss").unwrap(),
        session.step_outputs("dirt").unwrap()
    );
    assert_eq!(stain_builds.load(Ordering::Relaxed), 1);
}

/// P2 #2 regression: when a derived flag parameter and a guard share the same
/// expression (in either order), [`crate::logic::Program`] deduplicates them
/// into one slot while static and session inspection represent BOTH usages.
#[test]
fn shared_flag_param_and_guard_share_slot_with_distinct_usages() {
    let make_pkg = |param_first: bool| {
        let (step_a, step_b) = if param_first {
            (
                r#"{
                  "name": "base",
                  "module": { "name": "test.flag_paint", "version": 1 },
                  "params": { "bright": { "expr": "painted" } }
                }"#,
                r#"{
                  "name": "dirt",
                  "module": { "name": "test.dirt", "version": 1 },
                  "when": "(painted)",
                  "inputs": { "base": { "output": { "step": "base", "output": "material" } } },
                  "otherwise": { "material": "base" }
                }"#,
            )
        } else {
            (
                r#"{
                  "name": "guarded",
                  "module": { "name": "test.flag_paint", "version": 1 },
                  "when": "painted",
                  "params": { "bright": { "value": { "flag": true } } }
                }"#,
                r#"{
                  "name": "base",
                  "module": { "name": "test.flag_paint", "version": 1 },
                  "params": { "bright": { "expr": "(painted)" } }
                }"#,
            )
        };
        let out_step = if param_first { "dirt" } else { "base" };
        format!(
            r#"{{
              "format": "dapple.package",
              "version": 1,
              "interface": {{
                "module": {{ "name": "test.shared_flag", "version": 1 }},
                "params": [
                  {{ "name": "painted", "type": {{ "flag": {{ "default": true }} }} }}
                ],
                "outputs": [{{ "name": "material", "type": "material" }}]
              }},
              "requires": {{
                "capabilities": [
                  {{ "name": "dapple.graph", "version": 1 }},
                  {{ "name": "dapple.logic", "version": 2 }}
                ],
                "modules": [
                  {{ "name": "test.flag_paint", "version": 1 }},
                  {{ "name": "test.dirt", "version": 1 }}
                ]
              }},
              "body": {{
                "steps": [{step_a}, {step_b}],
                "outputs": {{ "material": {{ "step": "{out_step}", "output": "material" }} }}
              }}
            }}"#
        )
    };

    let reg = Registry::new()
        .with(Arc::new(FlagPaint))
        .with(Arc::new(Dirt));

    for param_first in [true, false] {
        let pkg = Package::from_json(&make_pkg(param_first)).expect("reads");
        let compiled = reg.compile(&pkg).expect("compiles");

        // Deduplicated into ONE compiled slot in `crate::logic::Program`!
        assert_eq!(
            compiled.logic().expect("program").outputs().len(),
            1,
            "param_first={param_first}"
        );

        // Static inspection represents BOTH usages sharing slot 0.
        let static_exprs = compiled.expressions();
        assert_eq!(static_exprs.len(), 2, "param_first={param_first}");
        assert!(static_exprs.iter().all(|e| e.slot == 0));
        assert!(static_exprs.iter().any(|e| {
            e.role == ExpressionRole::DerivedParam { param: "bright" } && !e.role.is_condition()
        }));
        assert!(static_exprs.iter().any(|e| {
            e.role == ExpressionRole::StepGuard { holds: true } && e.role.is_condition()
        }));

        // Wiring edges carry usage-specific labels for both usages on slot 0.
        let edges = compiled.edges();
        assert!(edges.iter().any(|e| {
            matches!(&e.from, EdgeSource::LogicExpr { slot: 0, label } if label.starts_with("bright = "))
                && matches!(&e.to, EdgeTarget::StepParam { param, .. } if param == "bright")
        }));
        assert!(edges.iter().any(|e| {
            matches!(&e.from, EdgeSource::LogicExpr { slot: 0, label } if label.starts_with("when = "))
                && matches!(&e.to, EdgeTarget::StepGuard { .. })
        }));

        // Session inspection also exposes both usages and stays bit-exact.
        let mut session = compiled.session(grid());
        for painted in [true, false] {
            session
                .set_param("painted", ParamValue::Flag(painted))
                .expect("set painted");
            session.run().expect("runs");
            assert_eq!(session.logic_values().len(), 1);
            let evaluated = session.expressions();
            assert_eq!(evaluated.len(), 2);
            assert!(evaluated.iter().all(|e| {
                e.slot == 0 && e.value == crate::logic::Value::Flag(painted) && e.active
            }));
            assert!(
                evaluated
                    .iter()
                    .any(|e| matches!(e.role, ExpressionRole::DerivedParam { param: "bright" }))
            );
            assert!(
                evaluated
                    .iter()
                    .any(|e| matches!(e.role, ExpressionRole::StepGuard { holds: true }))
            );

            let mut cx = Context::new(grid(), &NoResources);
            let fresh = cx
                .instantiate(&compiled, "", Bind::new().flag("painted", painted))
                .expect("fresh");
            assert_eq!(session.outputs().unwrap(), &fresh);
        }
    }
}

/// Grid and path changes in a persistent `PackageSession` produce bit-identical
/// outputs, seeds, and diagnostics to fresh `Context::instantiate`.
#[test]
fn grid_and_path_changes_match_fresh_context() {
    const PKG: &str = r#"{
      "format": "dapple.package",
      "version": 1,
      "interface": {
        "module": { "name": "test.grid_path", "version": 1 },
        "inputs": [
          { "name": "overlay", "type": "material", "required": false }
        ],
        "outputs": [{ "name": "material", "type": "material" }]
      },
      "requires": {
        "capabilities": [{ "name": "dapple.graph", "version": 1 }],
        "modules": [
          { "name": "test.paint", "version": 1 },
          { "name": "test.fallible", "version": 1 }
        ]
      },
      "body": {
        "steps": [
          { "name": "paint", "module": { "name": "test.paint", "version": 1 } },
          {
            "name": "tint",
            "module": { "name": "test.fallible", "version": 1 },
            "inputs": { "base": { "output": { "step": "paint", "output": "material" } } }
          }
        ],
        "outputs": { "material": { "step": "tint", "output": "material" } }
      }
    }"#;

    let reg = Registry::new()
        .with(Arc::new(Paint))
        .with(Arc::new(FallibleTint {
            builds: Arc::new(AtomicUsize::new(0)),
        }));
    let compiled = reg
        .compile(&Package::from_json(PKG).expect("reads"))
        .expect("compiles");

    let g1 = Grid {
        width: 4,
        height: 4,
        origin: Vec2::ZERO,
        texel: Vec2::splat(0.1),
        edge: Edge::Wrap,
    };
    let g2 = Grid {
        width: 6,
        height: 4,
        origin: Vec2::new(0.5, 0.25),
        texel: Vec2::splat(0.2),
        edge: Edge::Clamp,
    };

    let mut session = compiled.session(g1);
    let mut prev_digest = None;

    for (g, path) in [(g1, "wall"), (g1, "floor"), (g2, "floor"), (g2, "roof/a")] {
        session.set_grid(g);
        session.set_path(path);
        session.run().expect("runs");

        let mut cx = Context::new(g, &NoResources);
        let fresh = cx.instantiate(&compiled, path, Bind::new()).expect("fresh");
        assert_eq!(session.outputs().unwrap(), &fresh, "grid={g:?} path={path}");
        assert_eq!(
            &session.diagnostics().unwrap().entries[..],
            &cx.diagnostics().entries[1..],
            "grid={g:?} path={path}"
        );
        let digest = session
            .outputs()
            .unwrap()
            .material("material")
            .unwrap()
            .digest();
        if let Some(prev) = prev_digest {
            assert_ne!(digest, prev, "grid/path change alters output");
        }
        prev_digest = Some(digest);
    }

    // Binding a material on g2, then switching back to g1 without rebinding
    // fails at run() identically to Context::instantiate, and recovers once
    // updated to g1.
    let mat_g2 = Material::new(g2);
    session
        .set_input("overlay", Input::Material(mat_g2.clone()))
        .expect("bind on g2");
    session.set_grid(g1);
    let sess_err = session.run().expect_err("grid mismatch fails");
    let mut cx = Context::new(g1, &NoResources);
    let ctx_err = cx
        .instantiate(&compiled, "roof/a", Bind::new().material("overlay", mat_g2))
        .expect_err("fresh rejects grid mismatch");
    assert_eq!(sess_err.path, ctx_err.path);
    assert_eq!(sess_err.kind, ctx_err.kind);

    session
        .set_input("overlay", Input::Material(Material::new(g1)))
        .expect("rebind on g1");
    session.run().expect("recovers on g1");
}

/// Resource changes with an [`InstanceCache`] attached invalidate BOTH
/// `execution_graph` and `InstanceCache`, and preserve host-state tracking
/// across `InstanceCache` hits (including nested sub-packages).
#[test]
fn resource_changes_with_instance_cache_invalidate_both_layers() {
    let tint_builds = Arc::new(AtomicUsize::new(0));
    let reg = Registry::new()
        .with(Arc::new(Paint))
        .with(Arc::new(ResourceTint {
            builds: Arc::clone(&tint_builds),
        }));
    let inner = reg
        .compile(&Package::from_json(RESOURCE_PKG).expect("reads"))
        .expect("compiles");

    // Also wrap `inner` inside an outer package to test transitive child
    // resource validation inside `InstanceCache::lookup`.
    const OUTER_PKG: &str = r#"{
      "format": "dapple.package",
      "version": 1,
      "interface": {
        "module": { "name": "test.outer_res", "version": 1 },
        "inputs": [
          { "name": "tex", "type": { "resource": { "port": "scalar", "periodic": true } }, "required": true }
        ],
        "outputs": [{ "name": "material", "type": "material" }]
      },
      "requires": {
        "capabilities": [
          { "name": "dapple.graph", "version": 1 },
          { "name": "dapple.resources", "version": 1 }
        ],
        "modules": [{ "name": "test.res_pkg", "version": 1 }]
      },
      "body": {
        "steps": [
          {
            "name": "sub",
            "module": { "name": "test.res_pkg", "version": 1 },
            "inputs": { "tex": { "input": "tex" } }
          }
        ],
        "outputs": { "material": { "step": "sub", "output": "material" } }
      }
    }"#;

    let outer_reg = Registry::new().with(Arc::new(inner));
    let outer = outer_reg
        .compile(&Package::from_json(OUTER_PKG).expect("reads"))
        .expect("compiles");

    let res_ref = ResourceRef(String::from("albedo_mask"));
    let mut session = outer.session_with_host(grid(), MutableHost::scalar(0.5));
    session.set_cache(Some(InstanceCache::new(1 << 20)));
    session
        .set_input("tex", Input::Resource(res_ref.clone()))
        .expect("bind");

    // Run 1: 0.5 -> cold build (1 tint build).
    session.run().expect("run 1");
    assert_eq!(tint_builds.load(Ordering::Relaxed), 1);
    let out_05 = session.outputs().unwrap().clone();

    // Run 2: 0.25 -> BOTH execution_graph and InstanceCache miss (2 tint builds).
    session.host_mut().state = ResourceState::ScalarPeriodic(0.25);
    session.run().expect("run 2");
    assert_eq!(tint_builds.load(Ordering::Relaxed), 2);
    let out_025 = session.outputs().unwrap().clone();
    assert_ne!(out_05, out_025);

    // Run 3: back to 0.5 -> execution_graph invalidates, InstanceCache HITS
    // cached 0.5 (still 2 tint builds!), AND TrackingHost keeps the dependency!
    session.host_mut().state = ResourceState::ScalarPeriodic(0.5);
    session.run().expect("run 3");
    assert_eq!(
        tint_builds.load(Ordering::Relaxed),
        2,
        "InstanceCache reused 0.5 result"
    );
    assert_eq!(session.outputs().unwrap(), &out_05);

    // Run 4: 0.75 -> proves TrackingHost recorded the resource across the
    // InstanceCache hit in Run 3!
    session.host_mut().state = ResourceState::ScalarPeriodic(0.75);
    session.run().expect("run 4");
    assert_eq!(tint_builds.load(Ordering::Relaxed), 3);

    let fresh_host = MutableHost::scalar(0.75);
    let mut cx = Context::new(grid(), &fresh_host);
    let fresh = cx
        .instantiate(
            &outer,
            "",
            Bind::new().input("tex", Input::Resource(res_ref)),
        )
        .expect("fresh");
    assert_eq!(session.outputs().unwrap(), &fresh);
}

// ---------------------------------------------------------------------------
// Reusable differential testing harness
// ---------------------------------------------------------------------------

/// Edits that [`DifferentialHarness`] applies to both a persistent
/// [`PackageSession`] and the reference [`Bind`] / [`Grid`] / path / host
/// evaluated with fresh [`Context::instantiate`].
enum Edit<H> {
    Param(&'static str, ParamValue),
    Input(&'static str, Option<Input>),
    Preset(&'static str),
    Grid(Grid),
    Path(&'static str),
    Host(H),
}

/// Reusable differential testing harness comparing a persistent
/// [`PackageSession`] step-by-step against fresh [`Context::instantiate`] on
/// every `Ok` and `Err` outcome, plus committed-snapshot coherence invariants.
struct DifferentialHarness<H: ResourceHost + Clone> {
    compiled: CompiledPackage,
    session: PackageSession<H>,
    grid: Grid,
    path: String,
    params: Vec<(String, ParamValue)>,
    inputs: Vec<(String, Option<Input>)>,
    ok_runs: usize,
    err_runs: usize,
}

impl<H: ResourceHost + Clone> DifferentialHarness<H> {
    fn new(compiled: CompiledPackage, grid: Grid, host: H) -> Self {
        let iface = compiled.interface();
        let params = iface
            .params
            .iter()
            .map(|p| (String::from(p.name.as_ref()), p.default))
            .collect();
        let inputs = iface
            .inputs
            .iter()
            .map(|i| (String::from(i.name.as_ref()), None))
            .collect();
        let session = compiled.session_with_host(grid, host);
        Self {
            compiled,
            session,
            grid,
            path: String::new(),
            params,
            inputs,
            ok_runs: 0,
            err_runs: 0,
        }
    }

    fn with_cache(mut self, cache: InstanceCache) -> Self {
        self.session.set_cache(Some(cache));
        self
    }

    fn current_bind(&self) -> Bind {
        let mut bind = Bind::new();
        for (n, v) in &self.params {
            bind = bind.param(n, *v);
        }
        for (n, i) in &self.inputs {
            if let Some(input) = i {
                bind = bind.input(n, input.clone());
            }
        }
        bind
    }

    fn apply(&mut self, edit: Edit<H>) {
        match edit {
            Edit::Param(name, val) => {
                self.session.set_param(name, val).expect("valid param edit");
                if let Some(slot) = self.params.iter_mut().find(|(n, _)| n == name) {
                    slot.1 = val;
                }
            }
            Edit::Input(name, Some(input)) => {
                self.session
                    .set_input(name, input.clone())
                    .expect("valid input edit");
                if let Some(slot) = self.inputs.iter_mut().find(|(n, _)| n == name) {
                    slot.1 = Some(input);
                }
            }
            Edit::Input(name, None) => {
                self.session.clear_input(name).expect("valid clear_input");
                if let Some(slot) = self.inputs.iter_mut().find(|(n, _)| n == name) {
                    slot.1 = None;
                }
            }
            Edit::Preset(name) => {
                let preset = self.compiled.preset(name).expect("preset exists");
                self.session.apply_preset(name).expect("valid preset");
                let iface = self.compiled.interface();
                for (i, decl) in iface.params.iter().enumerate() {
                    self.params[i].1 = preset
                        .params()
                        .filter(|(n, _)| *n == decl.name.as_ref())
                        .map(|(_, v)| v)
                        .last()
                        .unwrap_or(decl.default);
                }
                for (i, decl) in iface.inputs.iter().enumerate() {
                    self.inputs[i].1 = preset
                        .inputs()
                        .filter(|(n, _)| *n == decl.name.as_ref())
                        .map(|(_, v)| v.clone())
                        .last();
                }
            }
            Edit::Grid(g) => {
                self.session.set_grid(g);
                self.grid = g;
            }
            Edit::Path(p) => {
                self.session.set_path(p);
                self.path = String::from(p);
            }
            Edit::Host(h) => {
                *self.session.host_mut() = h;
            }
        }
    }

    fn check_run(&mut self, step_label: &str) {
        // Capture pre-run committed state to verify coherence if this run fails.
        let before_rev = self.session.committed_revision();
        let before_out = self.session.outputs().cloned();
        let before_diag = self.session.diagnostics().cloned();
        let before_step_outs: Vec<Option<Outputs>> = self
            .compiled
            .steps()
            .map(|s| self.session.step_outputs(s.name).cloned())
            .collect();
        let before_step_args: Vec<Option<Args>> = self
            .compiled
            .steps()
            .map(|s| self.session.step_args(s.name).cloned())
            .collect();
        let before_insp: Vec<_> = self
            .session
            .step_inspections()
            .map(|(n, i)| (String::from(n), i))
            .collect();

        let host_snapshot = self.session.host().clone();
        let bind = self.current_bind();
        let mut cx = Context::new(self.grid, &host_snapshot);
        let expected = cx.instantiate(&self.compiled, &self.path, bind);
        let actual = self.session.run();

        match (actual, expected) {
            (Ok(run), Ok(expected_outputs)) => {
                self.ok_runs += 1;
                assert_eq!(
                    self.session.committed_revision(),
                    Some(run.revision),
                    "{step_label}: committed revision"
                );
                assert_eq!(
                    self.session.graph_revision(),
                    run.revision,
                    "{step_label}: live revision matches committed"
                );
                assert_eq!(
                    self.session.outputs().unwrap(),
                    &expected_outputs,
                    "{step_label}: outputs"
                );
                assert_eq!(
                    &self.session.diagnostics().unwrap().entries[..],
                    &cx.diagnostics().entries[1..],
                    "{step_label}: diagnostics"
                );
                // Verify per-step inspection invariants.
                for step in self.compiled.steps() {
                    let insp = self
                        .session
                        .step_inspection(step.name)
                        .expect("inspection exists");
                    match insp.applicability {
                        StepApplicability::Active => {
                            assert_eq!(insp.freshness, StepFreshness::Current, "{step_label}");
                            assert_eq!(insp.value, StepValue::Built, "{step_label}");
                            assert!(self.session.step_outputs(step.name).is_some());
                            assert!(self.session.step_args(step.name).is_some());
                        }
                        StepApplicability::Skipped => {
                            assert!(self.session.step_args(step.name).is_none());
                            if insp.freshness == StepFreshness::Current
                                && !step.otherwise_outputs.is_empty()
                            {
                                assert_eq!(insp.value, StepValue::Otherwise, "{step_label}");
                                assert!(self.session.step_outputs(step.name).is_some());
                            } else {
                                assert_eq!(insp.value, StepValue::None, "{step_label}");
                                assert!(self.session.step_outputs(step.name).is_none());
                            }
                        }
                    }
                }
            }
            (Err(actual_err), Err(expected_err)) => {
                self.err_runs += 1;
                assert_eq!(
                    actual_err.path, expected_err.path,
                    "{step_label}: error path"
                );
                assert_eq!(
                    actual_err.kind, expected_err.kind,
                    "{step_label}: error kind"
                );
                // Previously committed snapshot must remain completely intact!
                assert_eq!(
                    self.session.committed_revision(),
                    before_rev,
                    "{step_label}"
                );
                assert_eq!(self.session.outputs().cloned(), before_out, "{step_label}");
                assert_eq!(
                    self.session.diagnostics().cloned(),
                    before_diag,
                    "{step_label}"
                );
                let after_step_outs: Vec<Option<Outputs>> = self
                    .compiled
                    .steps()
                    .map(|s| self.session.step_outputs(s.name).cloned())
                    .collect();
                let after_step_args: Vec<Option<Args>> = self
                    .compiled
                    .steps()
                    .map(|s| self.session.step_args(s.name).cloned())
                    .collect();
                let after_insp: Vec<_> = self
                    .session
                    .step_inspections()
                    .map(|(n, i)| (String::from(n), i))
                    .collect();
                assert_eq!(after_step_outs, before_step_outs, "{step_label}");
                assert_eq!(after_step_args, before_step_args, "{step_label}");
                assert_eq!(after_insp, before_insp, "{step_label}");
            }
            (actual, expected) => {
                panic!(
                    "{step_label}: outcome mismatch:\n  session: {actual:?}\n  fresh:   {expected:?}"
                );
            }
        }
    }
}

/// Deterministic xorshift64 PRNG for reproducible differential sequences.
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn differential_harness_matches_fresh_context_across_edit_sequences() {
    const DIFF_PKG: &str = r#"{
      "format": "dapple.package",
      "version": 1,
      "interface": {
        "module": { "name": "test.diff_pkg", "version": 1 },
        "params": [
          { "name": "painted", "type": { "flag": { "default": true } } },
          { "name": "use_tint", "type": { "flag": { "default": true } } },
          { "name": "fail_tail", "type": { "flag": { "default": false } } },
          { "name": "dirt", "type": { "scalar": { "unit": "fraction", "range": [0.0, 1.0], "default": 0.25 } } },
          { "name": "moss", "type": { "scalar": { "unit": "fraction", "range": [0.0, 1.0], "default": 0.0 } } }
        ],
        "inputs": [
          { "name": "tex", "type": { "resource": { "port": "scalar", "periodic": true } }, "required": true }
        ],
        "outputs": [{ "name": "material", "type": "material" }]
      },
      "requires": {
        "capabilities": [
          { "name": "dapple.graph", "version": 1 },
          { "name": "dapple.resources", "version": 1 },
          { "name": "dapple.logic", "version": 2 }
        ],
        "modules": [
          { "name": "test.flag_paint", "version": 1 },
          { "name": "test.dirt", "version": 1 },
          { "name": "test.res_tint", "version": 1 },
          { "name": "test.fallible", "version": 1 }
        ]
      },
      "presets": [
        {
          "name": "clean",
          "values": {
            "painted": { "flag": true },
            "use_tint": { "flag": false },
            "fail_tail": { "flag": false },
            "dirt": { "scalar": 0.0 },
            "moss": { "scalar": 0.0 }
          }
        },
        {
          "name": "weathered",
          "values": {
            "painted": { "flag": false },
            "use_tint": { "flag": false },
            "fail_tail": { "flag": false },
            "dirt": { "scalar": 0.6 },
            "moss": { "scalar": 0.4 }
          }
        }
      ],
      "body": {
        "steps": [
          {
            "name": "base",
            "module": { "name": "test.flag_paint", "version": 1 },
            "params": { "bright": { "expr": "painted" } }
          },
          {
            "name": "dirt",
            "module": { "name": "test.dirt", "version": 1 },
            "when": "dirt > 0.0",
            "params": { "amount": { "expr": "min(dirt, 0.5)" } },
            "inputs": { "base": { "output": { "step": "base", "output": "material" } } },
            "otherwise": { "material": "base" }
          },
          {
            "name": "tint",
            "module": { "name": "test.res_tint", "version": 1 },
            "when": "use_tint",
            "inputs": {
              "base": { "output": { "step": "dirt", "output": "material" } },
              "tex": { "input": "tex" }
            },
            "otherwise": { "material": "base" }
          },
          {
            "name": "tail",
            "module": { "name": "test.fallible", "version": 1 },
            "when": "moss > 0.0",
            "params": {
              "fail": { "param": "fail_tail" },
              "amount": { "expr": "moss * 2.0 - 0.1" }
            },
            "inputs": {
              "base": {
                "select": {
                  "when": "painted",
                  "then": { "output": { "step": "tint", "output": "material" } },
                  "else": { "output": { "step": "dirt", "output": "material" } }
                }
              }
            },
            "otherwise": { "material": "base" }
          }
        ],
        "outputs": { "material": { "step": "tail", "output": "material" } }
      }
    }"#;

    let reg = Registry::new()
        .with(Arc::new(FlagPaint))
        .with(Arc::new(Dirt))
        .with(Arc::new(ResourceTint {
            builds: Arc::new(AtomicUsize::new(0)),
        }))
        .with(Arc::new(FallibleTint {
            builds: Arc::new(AtomicUsize::new(0)),
        }));
    let compiled = reg
        .compile(&Package::from_json(DIFF_PKG).expect("reads"))
        .expect("compiles");

    let g1 = Grid {
        width: 4,
        height: 4,
        origin: Vec2::ZERO,
        texel: Vec2::splat(0.1),
        edge: Edge::Wrap,
    };
    let g2 = Grid {
        width: 6,
        height: 4,
        origin: Vec2::new(0.25, 0.0),
        texel: Vec2::splat(0.2),
        edge: Edge::Clamp,
    };
    let res = ResourceRef(String::from("albedo_mask"));

    let mut harness = DifferentialHarness::new(compiled, g1, MutableHost::scalar(0.5))
        .with_cache(InstanceCache::new(1 << 20));

    // Initial run: required `tex` unbound -> package boundary fails with
    // MissingInput("tex"); session and fresh Context must agree!
    harness.check_run("initial_missing_required_tex");

    // Bind resource and run a 60-step deterministic pseudo-random edit sequence
    // covering params, guards, selects, presets, grids, paths, resource
    // mutations/disappearances, out-of-range derived expressions (moss=0.8 ->
    // 2*0.8 - 0.1 = 1.5 > 1.0), and forced downstream step failures.
    harness.apply(Edit::Input("tex", Some(Input::Resource(res.clone()))));
    harness.check_run("bind_tex");

    let mut rng = 0xDA99_1E00_2026_u64;
    let dirt_vals = [0.0_f32, 0.25, 0.5, 0.75];
    let moss_vals = [0.0_f32, 0.02, 0.3, 0.8]; // 0.02 -> -0.06 (out of range), 0.8 -> 1.5 (out of range)
    let paths = ["", "wall", "floor/tile"];
    let host_states = [
        ResourceState::ScalarPeriodic(0.5),
        ResourceState::ScalarPeriodic(0.25),
        ResourceState::ScalarPeriodic(0.9),
        ResourceState::ScalarPeriodic(0.6),
        ResourceState::ScalarPeriodic(0.1),
        ResourceState::Missing,
        ResourceState::MaskPeriodic(0.5),
        ResourceState::ScalarClamped(0.5),
    ];

    for step in 0..100 {
        let edits = 1 + (next_u64(&mut rng) % 3);
        for _ in 0..edits {
            match next_u64(&mut rng) % 10 {
                0 => {
                    let v = (next_u64(&mut rng) & 1) == 1;
                    harness.apply(Edit::Param("painted", ParamValue::Flag(v)));
                }
                1 => {
                    let v = (next_u64(&mut rng) & 1) == 1;
                    harness.apply(Edit::Param("use_tint", ParamValue::Flag(v)));
                }
                2 => {
                    let v = next_u64(&mut rng).is_multiple_of(4);
                    harness.apply(Edit::Param("fail_tail", ParamValue::Flag(v)));
                }
                3 => {
                    #[expect(clippy::cast_possible_truncation, reason = "small modulo")]
                    let d = dirt_vals[(next_u64(&mut rng) as usize) % dirt_vals.len()];
                    harness.apply(Edit::Param("dirt", ParamValue::Scalar(d)));
                }
                4 => {
                    #[expect(clippy::cast_possible_truncation, reason = "small modulo")]
                    let m = moss_vals[(next_u64(&mut rng) as usize) % moss_vals.len()];
                    harness.apply(Edit::Param("moss", ParamValue::Scalar(m)));
                }
                5 => {
                    let bind_it = !next_u64(&mut rng).is_multiple_of(5);
                    harness.apply(Edit::Input(
                        "tex",
                        bind_it.then(|| Input::Resource(res.clone())),
                    ));
                }
                6 => {
                    #[expect(clippy::cast_possible_truncation, reason = "small modulo")]
                    let state = host_states[(next_u64(&mut rng) as usize) % host_states.len()];
                    harness.apply(Edit::Host(MutableHost { state }));
                }
                7 => {
                    let g = if (next_u64(&mut rng) & 1) == 0 {
                        g1
                    } else {
                        g2
                    };
                    harness.apply(Edit::Grid(g));
                }
                8 => {
                    #[expect(clippy::cast_possible_truncation, reason = "small modulo")]
                    let p = paths[(next_u64(&mut rng) as usize) % paths.len()];
                    harness.apply(Edit::Path(p));
                }
                _ => {
                    let preset = if (next_u64(&mut rng) & 1) == 0 {
                        "clean"
                    } else {
                        "weathered"
                    };
                    harness.apply(Edit::Preset(preset));
                    // Rebind required resource after preset so subsequent runs
                    // exercise both preset params and resource resolution.
                    harness.apply(Edit::Input("tex", Some(Input::Resource(res.clone()))));
                }
            }
        }
        harness.check_run(&format!("seq_{step}"));
    }
    assert!(
        harness.ok_runs >= 25,
        "exercised successes: {}",
        harness.ok_runs
    );
    assert!(
        harness.err_runs >= 25,
        "exercised failures: {}",
        harness.err_runs
    );
}
