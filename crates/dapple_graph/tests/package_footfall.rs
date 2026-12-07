// Copyright 2026 the Dapple Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Verifies that [`dapple_graph::package::PackageSession`] emits nested
//! `footfall` scopes (`dapple_graph.package_run`,
//! `dapple_graph.package_logic`, `dapple_graph.package_step`) only for
//! executed steps (not cut-off or skipped steps) and that capturing changes
//! no outputs.

use std::collections::BTreeMap;
use std::sync::Arc;

use dapple_field::{Edge, Value};
use dapple_graph::package::{Package, Registry};
use dapple_material::module::{
    Args, Context, InputDecl, InputKind, Interface, Module, ModuleError, ModuleErrorKind, ModuleId,
    Output, OutputDecl, OutputKind, Outputs, ParamDecl, ParamKind, ParamValue, Unit,
};
use dapple_material::{Channel, Grid, Material, Param};
use footfall::runtime::{Observation, Runtime};
use glam::{Vec2, Vec3};

struct Paint;

impl Module for Paint {
    fn interface(&self) -> Interface {
        Interface {
            id: ModuleId::new("test.paint", 1),
            doc: "paint".into(),
            params: vec![ParamDecl {
                name: "color".into(),
                kind: ParamKind::Color,
                default: ParamValue::Color(Vec3::splat(0.5)),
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
        m.set_param(
            Param::BaseColor,
            Channel::Constant(Value::Vector3(args.color("color"))),
        )?;
        Ok(Outputs::new().with("material", Output::Material(m)))
    }
}

struct Coat;

impl Module for Coat {
    fn interface(&self) -> Interface {
        Interface {
            id: ModuleId::new("test.coat", 1),
            doc: "coat".into(),
            params: vec![ParamDecl {
                name: "weight".into(),
                kind: ParamKind::Scalar {
                    unit: Unit::Fraction,
                    range: [0.0, 1.0],
                },
                default: ParamValue::Scalar(0.5),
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
        let mut m = args
            .material("base")
            .cloned()
            .ok_or(ModuleError::body(ModuleErrorKind::Body("base")))?;
        m.set_param(
            Param::CoatWeight,
            Channel::Constant(Value::Scalar(args.scalar("weight"))),
        )?;
        Ok(Outputs::new().with("material", Output::Material(m)))
    }
}

const PKG: &str = r#"{
  "format": "dapple.package",
  "version": 1,
  "interface": {
    "module": { "name": "test.coated", "version": 1 },
    "params": [
      { "name": "gloss", "type": { "scalar": { "unit": "fraction", "range": [0.0, 1.0], "default": 0.0 } } }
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
      { "name": "test.coat", "version": 1 }
    ]
  },
  "body": {
    "steps": [
      { "name": "paint", "module": { "name": "test.paint", "version": 1 } },
      {
        "name": "coat",
        "module": { "name": "test.coat", "version": 1 },
        "when": "gloss > 0.0",
        "params": { "weight": { "expr": "min(gloss, 0.5)" } },
        "inputs": { "base": { "output": { "step": "paint", "output": "material" } } },
        "otherwise": { "material": "base" }
      }
    ],
    "outputs": { "material": { "step": "coat", "output": "material" } }
  }
}"#;

fn script() -> Vec<u64> {
    let reg = Registry::new().with(Arc::new(Paint)).with(Arc::new(Coat));
    let compiled = reg
        .compile(&Package::from_json(PKG).expect("reads"))
        .expect("compiles");
    let grid = Grid {
        width: 4,
        height: 4,
        origin: Vec2::ZERO,
        texel: Vec2::splat(0.25),
        edge: Edge::Wrap,
    };
    let mut session = compiled.session(grid);
    let mut digests = Vec::new();
    // Run 1: gloss = 0.0 -> paint executes, coat skipped.
    session.run().expect("run 1");
    digests.push(
        session
            .outputs()
            .unwrap()
            .material("material")
            .unwrap()
            .digest(),
    );
    // Run 2: gloss = 0.6 -> paint cached, coat executes.
    session
        .set_param("gloss", ParamValue::Scalar(0.6))
        .expect("set");
    session.run().expect("run 2");
    digests.push(
        session
            .outputs()
            .unwrap()
            .material("material")
            .unwrap()
            .digest(),
    );
    // Run 3: gloss = 0.8 -> min(gloss, 0.5) unchanged -> coat cut off!
    session
        .set_param("gloss", ParamValue::Scalar(0.8))
        .expect("set");
    session.run().expect("run 3");
    digests.push(
        session
            .outputs()
            .unwrap()
            .material("material")
            .unwrap()
            .digest(),
    );
    digests
}

#[test]
fn package_session_emits_nested_footfall_scopes_without_changing_outputs() {
    let plain = script();
    let runtime = Runtime::builder()
        .process_name("dapple_graph_package_test")
        .install_global()
        .expect("no other backend installed");
    let captured = script();
    assert_eq!(plain, captured, "capture changes no output bits");

    let snapshot = runtime.snapshot();
    let mut open = BTreeMap::new();
    let mut in_run = 0_usize;
    let mut runs = 0_usize;
    let mut logics = 0_usize;
    let mut steps = Vec::new();
    for event in snapshot.events() {
        match event.observation() {
            Observation::ScopeBegin {
                name, token, args, ..
            } => {
                open.insert(token.get(), *name);
                match *name {
                    "dapple_graph.package_run" => {
                        in_run += 1;
                        runs += 1;
                    }
                    "dapple_graph.package_logic" => {
                        assert_eq!(in_run, 1, "logic nests inside package_run");
                        logics += 1;
                    }
                    "dapple_graph.package_step" => {
                        assert_eq!(in_run, 1, "step nests inside package_run");
                        let index = args
                            .get("index")
                            .and_then(|v| v.as_unsigned())
                            .expect("index");
                        steps.push(index);
                    }
                    other => panic!("unexpected scope {other}"),
                }
            }
            Observation::ScopeEnd { token } => {
                let closed = open.remove(&token.get());
                in_run -= usize::from(closed == Some("dapple_graph.package_run"));
            }
            _ => {}
        }
    }
    assert!(open.is_empty(), "every scope closed");
    assert_eq!(runs, 3, "three session runs");
    assert_eq!(logics, 3, "logic ran once per gloss edit");
    assert_eq!(
        steps,
        [0, 1],
        "run 1 executed paint (0), run 2 executed coat (1), run 3 cut off both"
    );
}
