//! StableHLO -> native TOPI/TIR kernels -> Relax destination-passing calls ->
//! VM. All compiler operations use the pinned TVM registry; no Python
//! registrations.
use super::compiler::{array, build, call, placeholder, reduction, vm};
use super::graph::{Attribute, Graph, Node};
use super::{RawAny as Value, TvmModule, TvmTensor};
use crate::portable::tensor_layout::{Result, Tensor, layout};
use std::io::Write;
use std::sync::{Arc, Mutex};

impl Node {
    pub(super) fn integer(&self, key: &str) -> Result<i64> {
        match self.attributes.get(key) {
            Some(Attribute::Integer(n)) => Ok(*n),
            _ => Err(format!("{} requires integer attribute {key}", self.name)),
        }
    }
    pub(super) fn integers(&self, key: &str) -> Result<&[i64]> {
        match self.attributes.get(key) {
            Some(Attribute::Integers(values)) => Ok(values),
            _ => Err(format!("{} requires integer array {key}", self.name)),
        }
    }
    pub(super) fn text(&self, key: &str) -> Result<&str> {
        match self.attributes.get(key) {
            Some(Attribute::Text(value)) => Ok(value),
            _ => Err(format!("{} requires attribute {key}", self.name)),
        }
    }
}

fn import(source: &str, entry: &str, importer: &std::path::Path) -> Result<Graph> {
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(importer);
    cmd.arg(entry)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(compiler_lib) = crate::portable::dl::find_file(
        "BAUX_IREE_COMPILER_LIB",
        &["libIREECompiler.dylib", "libIREECompiler.so"],
        &["iree/compiler/_mlir_libs", "baux/.dylibs"],
    ) && let Some(dir) = compiler_lib.parent()
    {
        for var in ["DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"] {
            let mut paths = vec![dir.to_path_buf()];
            if let Some(existing) = std::env::var_os(var) {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env(var, joined);
            }
        }
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("native MLIR importer: {e}"))?;
    let mut input = child.stdin.take().ok_or("missing importer stdin")?;
    // Drain output concurrently with writing: a large graph or parse diagnostic
    // must not deadlock the bounded OS pipes.
    let source = source.as_bytes().to_vec();
    let writer = std::thread::spawn(move || input.write_all(&source));
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    let written = writer.join().map_err(|_| "import writer panicked")?;
    if !output.status.success() {
        return Err(format!(
            "StableHLO import failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    written.map_err(|e| e.to_string())?;
    deser_json::from_str(std::str::from_utf8(&output.stdout).map_err(|e| e.to_string())?)
        .map_err(|e| format!("invalid native importer graph: {e}"))
}

fn dims(values: &[i64]) -> Result<Value> {
    let values = values
        .iter()
        .map(|&n| {
            call(
                "ir.IntImm",
                &mut [Value::string("int64")?, Value::integer(n), Value::none()],
            )
        })
        .collect::<Result<Vec<_>>>()?;
    array(&values)
}

fn axes(values: &[i64]) -> Result<Value> {
    array(
        &values
            .iter()
            .map(|&v| Value::integer(v))
            .collect::<Vec<_>>(),
    )
}

const BINARY_OPS: &[&str] = &["add", "subtract", "multiply", "divide"];
const COMBINE_OPS: &[&str] = &["maximum", "minimum", "and", "or", "xor"];
const UNARY_TOPI: &[(&str, &str)] = &[
    ("tanh", "topi.tanh"),
    ("exp", "topi.exp"),
    ("exponential", "topi.exp"),
    ("log", "topi.log"),
    ("sqrt", "topi.sqrt"),
    ("rsqrt", "topi.rsqrt"),
    ("negative", "topi.negative"),
    ("negate", "topi.negative"),
    ("cos", "topi.cos"),
    ("cosine", "topi.cos"),
    ("sin", "topi.sin"),
    ("sine", "topi.sin"),
];
const UNARY_INTRIN: &[(&str, &str)] = &[
    ("floor", "tirx.floor"),
    ("ceil", "prim.ceil"),
    ("round_nearest_even", "tirx.nearbyint"),
    ("is_finite", "tirx.isfinite"),
    ("abs", "tirx.abs"),
];

fn lower_sign(node: &Node, arg: &Value) -> Result<Value> {
    super::element::compute(&node.shape, "sign", |indices| {
        use super::compiler::{binary, floating, integer};
        let value = super::element::load(arg, indices)?;
        let number = |n: i64| {
            if node.dtype.starts_with("float") || node.dtype == "bfloat16" {
                floating(&node.dtype, n as f64)
            } else {
                integer(&node.dtype, n)
            }
        };
        let positive = binary("prim._OpGT", value.clone(), number(0)?)?;
        let result = super::element::select(positive, number(1)?, value.clone())?;
        if node.dtype.starts_with("uint") {
            return Ok(result);
        }
        let negative = binary("prim._OpLT", value, number(0)?)?;
        super::element::select(negative, number(-1)?, result)
    })
}

fn lower_rem(node: &Node, args: &[Value]) -> Result<Value> {
    super::element::compute(&node.shape, "remainder", |indices| {
        if node.dtype.starts_with("float") || node.dtype == "bfloat16" {
            // TVM 0.27 registers tirx.fmod but lacks its LLVM intrinsic
            // rule. Use libm directly, preserving NaNs and signed zero.
            let dtype = if node.dtype == "float64" {
                "float64"
            } else {
                "float32"
            };
            let symbol = if dtype == "float64" { "fmod" } else { "fmodf" };
            let name = call("ir.StringImm", &mut [Value::string(symbol)?, Value::none()])?;
            let value = super::element::intrinsic(
                "tirx.call_pure_extern",
                dtype,
                &[
                    name,
                    super::element::cast(super::element::load(&args[0], indices)?, dtype)?,
                    super::element::cast(super::element::load(&args[1], indices)?, dtype)?,
                ],
            )?;
            return super::element::cast(value, &node.dtype);
        }
        super::compiler::binary(
            "prim._OpTruncMod",
            super::element::load(&args[0], indices)?,
            super::element::load(&args[1], indices)?,
        )
    })
}

fn lower_reduce(node: &Node, args: &[Value], shapes: &[Vec<i64>]) -> Result<Value> {
    if node.dimensions.iter().any(|&axis| {
        usize::try_from(axis)
            .ok()
            .and_then(|axis| shapes[node.inputs[0]].get(axis))
            == Some(&0)
    }) {
        return call(
            "topi.broadcast_to",
            &mut [args[1].clone(), dims(&node.shape)?],
        );
    }
    let reducer = if node.dtype == "bool" {
        match node.reducer.as_str() {
            "add" | "maximum" => "or",
            "multiply" | "minimum" => "and",
            reducer => reducer,
        }
    } else {
        &node.reducer
    };
    reduction(
        args[0].clone(),
        args[1].clone(),
        &shapes[node.inputs[0]],
        &node.dimensions,
        &node.dtype,
        reducer,
        "stablehlo_reduce",
    )
}

fn lower_shape(op: &str, node: &Node, args: &[Value], shapes: &[Vec<i64>]) -> Result<Value> {
    match op {
        "dot_general" => super::contraction::lower(node, args, shapes),
        "reshape" => call("topi.reshape", &mut [args[0].clone(), dims(&node.shape)?]),
        "transpose" => call(
            "topi.transpose",
            &mut [args[0].clone(), axes(&node.dimensions)?],
        ),
        "broadcast_in_dim" => {
            let mut shape = vec![1; node.shape.len()];
            for (&axis, &size) in node.dimensions.iter().zip(&shapes[node.inputs[0]]) {
                shape[axis as usize] = size;
            }
            let value = call("topi.reshape", &mut [args[0].clone(), dims(&shape)?])?;
            call("topi.broadcast_to", &mut [value, dims(&node.shape)?])
        }
        _ => super::transform::lower(node, args, shapes),
    }
}

fn lower_elem(op: &str, node: &Node, args: &[Value]) -> Result<Option<Value>> {
    if let Some(&(_, intrin)) = UNARY_INTRIN.iter().find(|&&(k, _)| k == op) {
        return super::element::compute(&node.shape, op, |indices| {
            call(
                intrin,
                &mut [super::element::load(&args[0], indices)?, Value::none()],
            )
        })
        .map(Some);
    }
    if COMBINE_OPS.contains(&op) {
        return super::element::compute(&node.shape, op, |indices| {
            super::compiler::combine(
                &node.dtype,
                op,
                super::element::load(&args[0], indices)?,
                super::element::load(&args[1], indices)?,
            )
        })
        .map(Some);
    }
    match op {
        "log_plus_one" => super::element::compute(&node.shape, op, |indices| {
            super::element::intrinsic(
                "tirx.log1p",
                &node.dtype,
                &[super::element::load(&args[0], indices)?],
            )
        })
        .map(Some),
        "sign" => lower_sign(node, &args[0]).map(Some),
        "remainder" => lower_rem(node, args).map(Some),
        "round_nearest_afz" => super::element::compute(&node.shape, op, |indices| {
            super::element::round(super::element::load(&args[0], indices)?, &node.dtype)
        })
        .map(Some),
        _ => Ok(None),
    }
}

pub(super) fn lower(
    node: &Node,
    values: &[Value],
    shapes: &[Vec<i64>],
    dtypes: &[String],
) -> Result<Value> {
    let mut args = node
        .inputs
        .iter()
        .map(|&i| values[i].clone())
        .collect::<Vec<_>>();
    let op = node
        .name
        .strip_prefix("stablehlo.")
        .ok_or_else(|| format!("unsupported operation {}", node.name))?;
    if BINARY_OPS.contains(&op) {
        let name = if node.dtype == "bool" && op == "add" {
            "topi.logical_or"
        } else if node.dtype == "bool" && op == "multiply" {
            "topi.logical_and"
        } else {
            return call(&format!("topi.{op}"), &mut args);
        };
        return call(name, &mut args);
    }
    if let Some(&(_, topi)) = UNARY_TOPI.iter().find(|&&(k, _)| k == op) {
        return call(topi, &mut args);
    }
    if let Some(value) = lower_elem(op, node, &args)? {
        return Ok(value);
    }
    match op {
        "compare" => super::comparison::lower(node, &args, &dtypes[node.inputs[0]]),
        "reduce" => lower_reduce(node, &args, shapes),
        _ => lower_shape(op, node, &args, shapes),
    }
}

pub(super) fn spec(shape: &[i64], dtype: &str) -> Result<Tensor> {
    Tensor::new(
        shape
            .iter()
            .map(|&n| usize::try_from(n).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>>>()?,
        dtype,
    )
}

struct Program {
    module: Option<TvmModule>,
    _registration: Option<super::callback::Registration>,
    constants: Vec<TvmTensor>,
    aliases: Option<Vec<usize>>,
}
// CPU LLVM modules and VM state can move between threads. All VM access,
// including destruction, is exclusive; TvmExecutable serializes calls.
unsafe impl Send for Program {}

/// A native Relax VM executable. StableHLO compilation produces CPU kernels;
/// native callbacks can also consume retained Metal tensors. Input devices are
/// checked before invoking either kind of kernel.
#[derive(Clone)]
pub struct TvmExecutable {
    program: Arc<Mutex<Program>>,
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    queue: crate::portable::pending::Queue,
    device: i32,
}

fn tensor_specs(shapes: &[Vec<i64>], dtypes: &[String]) -> Result<Vec<Tensor>> {
    shapes
        .iter()
        .zip(dtypes)
        .map(|(shape, dtype)| spec(shape, dtype))
        .collect()
}

impl TvmExecutable {
    /// Compile a static StableHLO function into a native CPU Relax executable.
    ///
    /// `source` contains the module, `entry` names its exported function, and
    /// `importer` points to the bundled `hlo_import` binary. Compilation
    /// blocks; source and path are borrowed only until it returns.
    /// Constants are owned by the executable. Large graphs are partitioned
    /// into bounded TIR kernels connected by Relax bindings with planned
    /// intermediate storage.
    ///
    /// # Returns
    /// A session with inferred [`Self::inputs`] and [`Self::outputs`]
    /// signatures. Upload matching [`TvmTensor`] inputs, then use
    /// [`Self::run`] or [`Self::submit`]. Calls are serialized and retain
    /// their native resources.
    ///
    /// # Errors
    /// Returns an error for invalid source, no tensor outputs, unsupported
    /// lowering, importer I/O failures, or native compilation/linking failures.
    /// CPU code generation does not imply parity with another backend's
    /// floating-point kernels. See `research/fbt-graph-2026-11-11.toml`.
    pub fn compile(source: &str, entry: &str, importer: &std::path::Path) -> Result<Self> {
        let graph = import(source, entry, importer)?;
        if graph.outputs.is_empty() {
            return Err("TVM function must return a tensor".into());
        }
        if graph.nodes.len() > 128 {
            return Self::network(&graph);
        }
        let aliases = graph.nodes.is_empty().then(|| graph.outputs.clone());
        let mut shapes = graph.inputs.clone();
        let mut dtypes = graph.input_dtypes.clone();
        let mut values = graph
            .inputs
            .iter()
            .zip(&graph.input_dtypes)
            .enumerate()
            .map(|(i, (shape, dtype))| placeholder(shape, dtype, &format!("arg{i}")))
            .collect::<Result<Vec<_>>>()?;
        let mut parameters = values.clone();
        let mut parameter_shapes = graph.inputs.clone();
        let mut parameter_dtypes = graph.input_dtypes.clone();
        let mut constants = vec![];
        for (i, node) in graph.nodes.iter().enumerate() {
            let value = if node.name == "stablehlo.constant" {
                let value = placeholder(&node.shape, &node.dtype, &format!("constant{i}"))?;
                parameters.push(value.clone());
                parameter_shapes.push(node.shape.clone());
                parameter_dtypes.push(node.dtype.clone());
                constants.push(TvmTensor::put(
                    spec(&node.shape, &node.dtype)?,
                    &node.constant,
                )?);
                value
            } else {
                lower(node, &values, &shapes, &dtypes)?
            };
            values.push(value);
            shapes.push(node.shape.clone());
            dtypes.push(node.dtype.clone());
        }
        let output_shapes = graph
            .outputs
            .iter()
            .map(|&i| shapes[i].clone())
            .collect::<Vec<_>>();
        let output_dtypes = graph
            .outputs
            .iter()
            .map(|&i| dtypes[i].clone())
            .collect::<Vec<_>>();
        for &i in &graph.outputs {
            // Distinct outputs also handle returning an argument or alias
            // twice.
            parameters.push(call("topi.identity", &mut [values[i].clone()])?);
        }
        let module = if aliases.is_some() {
            None
        } else {
            let kernel = build(&parameters)?;
            Some(vm(
                &kernel,
                &parameter_shapes,
                &parameter_dtypes,
                &output_shapes,
                &output_dtypes,
            )?)
        };
        Ok(Self {
            program: Arc::new(Mutex::new(Program {
                module,
                _registration: None,
                constants,
                aliases,
            })),
            device: 1,
            queue: crate::portable::pending::Queue::new()?,
            inputs: tensor_specs(&graph.inputs, &graph.input_dtypes)?,
            outputs: tensor_specs(&output_shapes, &output_dtypes)?,
        })
    }

    pub fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }

    fn network(graph: &Graph) -> Result<Self> {
        let (module, constants) = super::network::compile(graph)?;
        let inputs = graph
            .inputs
            .iter()
            .zip(&graph.input_dtypes)
            .map(|(shape, dtype)| spec(shape, dtype))
            .collect::<Result<Vec<_>>>()?;
        let outputs = graph
            .outputs
            .iter()
            .map(|&index| {
                if index < inputs.len() {
                    Ok(inputs[index].clone())
                } else {
                    let node = &graph.nodes[index - inputs.len()];
                    spec(&node.shape, &node.dtype)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            program: Arc::new(Mutex::new(Program {
                module: Some(module),
                _registration: None,
                constants,
                aliases: None,
            })),
            device: 1,
            queue: crate::portable::pending::Queue::new()?,
            inputs,
            outputs,
        })
    }

    /// Compile a Relax call to an owned native tensor kernel. The callback
    /// must complete all writes before returning immutable resident results.
    /// This integrates a native kernel; it does not translate that kernel.
    pub fn native(
        inputs: Vec<Tensor>,
        outputs: Vec<Tensor>,
        device: &str,
        kernel: impl Fn(&[TvmTensor]) -> Result<Vec<TvmTensor>> + Send + Sync + 'static,
    ) -> Result<Self> {
        for spec in inputs.iter().chain(&outputs) {
            layout(spec)?;
        }
        let device = match device {
            "cpu" => 1,
            "metal" => {
                super::device::metal()?;
                8
            }
            _ => return Err(format!("unsupported TVM native device {device}")),
        };
        let registration =
            super::callback::Registration::new(inputs.clone(), outputs.clone(), kernel)?;
        let module =
            super::compiler::external(&registration.name, &inputs, &outputs, i64::from(device))?;
        Ok(Self {
            program: Arc::new(Mutex::new(Program {
                module: Some(module),
                _registration: Some(registration),
                constants: vec![],
                aliases: None,
            })),
            device,
            inputs,
            outputs,
            queue: crate::portable::pending::Queue::new()?,
        })
    }

    pub fn submit(
        &self,
        inputs: Vec<TvmTensor>,
    ) -> Result<crate::portable::pending::Pending<TvmTensor>> {
        if inputs.len() != self.inputs.len()
            || inputs
                .iter()
                .zip(&self.inputs)
                .any(|(v, s)| v.spec() != s || v.device != self.device)
        {
            return Err("TVM input tensors differ from compiled signature or device".into());
        }
        let model = self.clone();
        self.queue
            .submit(move || model.run(&inputs.iter().collect::<Vec<_>>()))
    }
    pub fn outputs(&self) -> &[Tensor] {
        &self.outputs
    }

    pub fn run(&self, inputs: &[&TvmTensor]) -> Result<Vec<TvmTensor>> {
        if inputs.len() != self.inputs.len()
            || inputs
                .iter()
                .zip(&self.inputs)
                .any(|(v, s)| v.spec() != s || v.device != self.device)
        {
            return Err("TVM input tensors differ from compiled signature or device".into());
        }
        let program = self
            .program
            .lock()
            .map_err(|_| "TVM session mutex poisoned")?;
        if let Some(aliases) = &program.aliases {
            return aliases
                .iter()
                .map(|&index| {
                    inputs
                        .get(index)
                        .map(|tensor| (*tensor).clone())
                        .ok_or_else(|| "TVM alias output index is invalid".into())
                })
                .collect();
        }
        let mut args = inputs.to_vec();
        args.extend(program.constants.iter());
        let result = program
            .module
            .as_ref()
            .ok_or("missing compiled TVM module")?
            .function("main")?
            .ok_or("missing Relax entry")?
            .run(&args)?;
        if result.len() != self.outputs.len()
            || result.iter().zip(&self.outputs).any(|(v, s)| v.spec() != s)
        {
            return Err("TVM outputs differ from compiled signature".into());
        }
        Ok(result)
    }
}
