//! Owned snapshot of verified MLIR. C handles never escape the parser session.
//! ABI: IREE 3.13 compiler/mlir_interop.h and MLIR C API IR.h/BuiltinTypes.h.
use super::graph::{Attribute, Graph, Node};
type Result<T> = std::result::Result<T, String>;
use std::ffi::c_void;
use std::sync::Once;

#[repr(C)]
#[derive(Clone, Copy)]
struct Handle(*mut c_void);
#[repr(C)]
#[derive(Clone, Copy)]
struct Text {
    data: *const u8,
    length: isize,
}
impl Text {
    fn new(s: &str) -> Self {
        Self {
            data: s.as_ptr(),
            length: s.len() as isize,
        }
    }
    unsafe fn owned(self) -> String {
        (self.length != 0)
            .then(|| {
                String::from_utf8_lossy(unsafe {
                    std::slice::from_raw_parts(self.data, self.length as usize)
                })
                .into_owned()
            })
            .unwrap_or_default()
    }
}
unsafe extern "C" {
    #[link_name = "ireeCompilerGlobalInitialize"]
    fn initialize();
    #[link_name = "ireeCompilerSessionCreate"]
    fn session() -> *mut c_void;
    #[link_name = "ireeCompilerSessionDestroy"]
    fn destroy(s: *mut c_void);
    #[link_name = "ireeCompilerSessionBorrowContext"]
    fn context(s: *mut c_void) -> Handle;
    #[link_name = "mlirModuleCreateParse"]
    fn parse(c: Handle, source: Text) -> Handle;
    #[link_name = "mlirModuleDestroy"]
    fn release(m: Handle);
    #[link_name = "mlirModuleGetOperation"]
    fn operation(m: Handle) -> Handle;
    #[link_name = "mlirModuleGetBody"]
    fn body(m: Handle) -> Handle;
    #[link_name = "mlirOperationVerify"]
    fn verify(op: Handle) -> bool;
    #[link_name = "mlirOperationGetName"]
    fn identifier(op: Handle) -> Handle;
    #[link_name = "mlirIdentifierStr"]
    fn name(id: Handle) -> Text;
    #[link_name = "mlirOperationGetAttributeByName"]
    fn attribute(op: Handle, name: Text) -> Handle;
    #[link_name = "mlirStringAttrGetValue"]
    fn string(attr: Handle) -> Text;
    #[link_name = "mlirOperationGetNumRegions"]
    fn regions(op: Handle) -> isize;
    #[link_name = "mlirOperationGetRegion"]
    fn region(op: Handle, index: isize) -> Handle;
    #[link_name = "mlirRegionGetFirstBlock"]
    fn block(r: Handle) -> Handle;
    #[link_name = "mlirBlockGetNextInRegion"]
    fn next_block(b: Handle) -> Handle;
    #[link_name = "mlirBlockGetFirstOperation"]
    fn first(b: Handle) -> Handle;
    #[link_name = "mlirOperationGetNextInBlock"]
    fn next(op: Handle) -> Handle;
    #[link_name = "mlirBlockGetNumArguments"]
    fn arguments(b: Handle) -> isize;
    #[link_name = "mlirBlockGetArgument"]
    fn argument(b: Handle, index: isize) -> Handle;
    #[link_name = "mlirOperationGetNumOperands"]
    fn operands(op: Handle) -> isize;
    #[link_name = "mlirOperationGetOperand"]
    fn operand(op: Handle, index: isize) -> Handle;
    #[link_name = "mlirOperationGetNumResults"]
    fn results(op: Handle) -> isize;
    #[link_name = "mlirOperationGetResult"]
    fn result(op: Handle, index: isize) -> Handle;
    #[link_name = "mlirValueGetType"]
    fn value_type(v: Handle) -> Handle;
    #[link_name = "mlirTypeIsARankedTensor"]
    fn ranked(t: Handle) -> bool;
    #[link_name = "mlirShapedTypeHasStaticShape"]
    fn static_shape(t: Handle) -> bool;
    #[link_name = "mlirShapedTypeGetElementType"]
    fn element(t: Handle) -> Handle;
    #[link_name = "mlirTypePrint"]
    fn print_type(t: Handle, cb: unsafe extern "C" fn(Text, *mut c_void), data: *mut c_void);
    #[link_name = "mlirShapedTypeGetRank"]
    fn rank(t: Handle) -> i64;
    #[link_name = "mlirShapedTypeGetDimSize"]
    fn dimension(t: Handle, i: isize) -> i64;
    #[link_name = "mlirAttributePrint"]
    fn print(attr: Handle, cb: unsafe extern "C" fn(Text, *mut c_void), data: *mut c_void);
    #[link_name = "mlirAttributeIsADenseI64Array"]
    fn dense_i64(attr: Handle) -> bool;
    #[link_name = "mlirDenseArrayGetNumElements"]
    fn array_length(attr: Handle) -> isize;
    #[link_name = "mlirDenseI64ArrayGetElement"]
    fn array_element(attr: Handle, i: isize) -> i64;
    #[link_name = "mlirElementsAttrGetNumElements"]
    fn elements(attr: Handle) -> i64;
    #[link_name = "mlirAttributeIsAInteger"]
    fn integer_attr(attr: Handle) -> bool;
    #[link_name = "mlirIntegerAttrGetValueInt"]
    fn integer_value(attr: Handle) -> i64;
    #[link_name = "mlirAttributeIsADenseElements"]
    fn dense(attr: Handle) -> bool;
    #[link_name = "mlirDenseElementsAttrIsSplat"]
    fn splat(attr: Handle) -> bool;
    #[link_name = "mlirDenseElementsAttrGetRawData"]
    fn raw_data(attr: Handle) -> *const u8;
    #[link_name = "mlirDenseElementsAttrGetBoolValue"]
    fn bool_value(attr: Handle, index: isize) -> bool;
    #[link_name = "mlirPassManagerCreate"]
    fn pass_manager(context: Handle) -> Handle;
    #[link_name = "mlirPassManagerDestroy"]
    fn destroy_passes(manager: Handle);
    #[link_name = "mlirCreateTransformsInlinerPass"]
    fn inliner() -> Handle;
    #[link_name = "mlirPassManagerAddOwnedPass"]
    fn add_pass(manager: Handle, pass: Handle);
    #[link_name = "mlirPassManagerRunOnOp"]
    fn run_passes(manager: Handle, op: Handle) -> LogicalResult;
}

#[repr(C)]
struct LogicalResult {
    value: i8,
}
struct PassManager(Handle);
impl Drop for PassManager {
    fn drop(&mut self) {
        unsafe { destroy_passes(self.0) }
    }
}

struct Session(*mut c_void);
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { destroy(self.0) }
    }
}
struct Module(Handle);
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { release(self.0) }
    }
}

fn ensure(ok: bool, msg: &str) -> Result<()> {
    ok.then_some(()).ok_or_else(|| msg.to_string())
}

unsafe extern "C" fn append(text: Text, data: *mut c_void) {
    // MLIR calls this synchronously; data borrows the local String in inspect.
    unsafe { (&mut *data.cast::<String>()).push_str(&text.owned()) };
}

unsafe fn op_name(op: Handle) -> String {
    unsafe { name(identifier(op)).owned() }
}

unsafe fn dense_vals(attr: Handle) -> Vec<i64> {
    (0..unsafe { array_length(attr) })
        .map(|i| unsafe { array_element(attr, i) })
        .collect()
}

unsafe fn print_attr(attr: Handle) -> String {
    let mut text = String::new();
    unsafe { print(attr, append, (&raw mut text).cast()) };
    text
}

unsafe fn read_i64s(op: Handle, key: &str, missing: &str) -> Result<Vec<i64>> {
    let attr = unsafe { attribute(op, Text::new(key)) };
    ensure(!attr.0.is_null() && unsafe { dense_i64(attr) }, missing)?;
    Ok(unsafe { dense_vals(attr) })
}

unsafe fn signature(value: Handle) -> Result<(Vec<i64>, String)> {
    let t = unsafe { value_type(value) };
    ensure(
        unsafe { ranked(t) && static_shape(t) },
        "TVM lowering requires static ranked tensors",
    )?;
    let mut dtype = String::new();
    unsafe { print_type(element(t), append, (&raw mut dtype).cast()) };
    let dtype = match dtype.as_str() {
        "i1" => "bool",
        "i32" => "int32",
        "i64" => "int64",
        "ui32" => "uint32",
        "ui64" => "uint64",
        "f16" => "float16",
        "bf16" => "bfloat16",
        "f32" => "float32",
        "f64" => "float64",
        _ => return Err(format!("unsupported TVM tensor dtype {dtype}")),
    };
    Ok((
        (0..unsafe { rank(t) })
            .map(|i| unsafe { dimension(t, i as isize) })
            .collect(),
        dtype.into(),
    ))
}

const ATTR_KEYS: &[&str] = &[
    "comparison_direction",
    "compare_type",
    "start_indices",
    "limit_indices",
    "strides",
    "dimension",
    "iota_dimension",
    "edge_padding_low",
    "edge_padding_high",
    "interior_padding",
    "slice_sizes",
    "dimension_numbers",
];

unsafe fn read_attr(a: Handle) -> Attribute {
    if unsafe { dense_i64(a) } {
        Attribute::Integers(unsafe { dense_vals(a) })
    } else if unsafe { integer_attr(a) } {
        Attribute::Integer(unsafe { integer_value(a) })
    } else {
        Attribute::Text(unsafe { print_attr(a) })
    }
}

unsafe fn read_constant(op: Handle, dtype: &str) -> Result<Vec<u8>> {
    let a = unsafe { attribute(op, Text::new("value")) };
    ensure(
        !a.0.is_null() && unsafe { dense(a) },
        "expected dense tensor constant",
    )?;
    let count = usize::try_from(unsafe { elements(a) }).map_err(|e| e.to_string())?;
    if dtype == "bool" {
        return Ok((0..count)
            .map(|i| u8::from(unsafe { bool_value(a, i as isize) }))
            .collect());
    }
    if count == 0 {
        return Ok(vec![]);
    }
    let width = match dtype {
        "float16" | "bfloat16" => 2,
        "float32" | "int32" | "uint32" => 4,
        "float64" | "int64" | "uint64" => 8,
        _ => return Err("unsupported constant dtype".into()),
    };
    let pointer = unsafe { raw_data(a) };
    ensure(!pointer.is_null(), "missing dense constant storage")?;
    let stride = if unsafe { splat(a) } { 0 } else { width };
    // Verified DenseElementsAttr stores one element for a splat,
    // otherwise count elements; native byte order matches TVM.
    Ok((0..count)
        .flat_map(|i| unsafe { std::slice::from_raw_parts(pointer.add(i * stride), width) })
        .copied()
        .collect())
}

unsafe fn inspect(op: Handle, inputs: Vec<usize>) -> Result<Node> {
    let name = unsafe { op_name(op) };
    ensure(
        unsafe { regions(op) == 0 && results(op) == 1 },
        &format!("unsupported StableHLO operation {name}: expected one result and no regions"),
    )?;
    let (shape, dtype) = unsafe { signature(result(op, 0)) }?;
    let attributes = ATTR_KEYS
        .iter()
        .filter_map(|&key| {
            let a = unsafe { attribute(op, Text::new(key)) };
            (!a.0.is_null()).then(|| (key.into(), unsafe { read_attr(a) }))
        })
        .collect();
    let dimensions = match name.as_str() {
        "stablehlo.transpose" => unsafe { read_i64s(op, "permutation", "missing permutation")? },
        "stablehlo.broadcast_in_dim" => unsafe {
            read_i64s(op, "broadcast_dimensions", "missing broadcast_dimensions")?
        },
        "stablehlo.reverse" => unsafe { read_i64s(op, "dimensions", "missing dimensions")? },
        _ => vec![],
    };
    let dot = if name == "stablehlo.dot_general" {
        ensure(
            unsafe { attribute(op, Text::new("algorithm")) }.0.is_null(),
            "native TVM does not support explicit dot algorithms",
        )?;
        let a = unsafe { attribute(op, Text::new("dot_dimension_numbers")) };
        ensure(!a.0.is_null(), "missing dot dimension numbers")?;
        unsafe { print_attr(a) }
    } else {
        String::new()
    };
    let constant = if name == "stablehlo.constant" {
        unsafe { read_constant(op, &dtype)? }
    } else {
        vec![]
    };
    Ok(Node {
        name,
        inputs,
        shape,
        dtype,
        dimensions,
        reducer: String::new(),
        dot,
        constant,
        attributes,
    })
}

unsafe fn read_reducers(body: Handle, count: usize) -> Result<Vec<String>> {
    let mut reducers = Vec::with_capacity(count);
    let mut outputs = Vec::with_capacity(count);
    let mut current = unsafe { first(body) };
    while !current.0.is_null() {
        let current_name = unsafe { op_name(current) };
        if current_name == "stablehlo.return" {
            let matches = unsafe { operands(current) } == count as isize
                && (0..count).all(|i| {
                    unsafe { operand(current, i as isize) }.0
                        == outputs
                            .get(i)
                            .map_or(std::ptr::null_mut(), |v: &Handle| v.0)
                });
            ensure(
                matches,
                "StableHLO reduce must return each independent reducer result",
            )?;
            ensure(
                reducers.len() == count,
                "StableHLO reduce region is incomplete",
            )?;
            return Ok(reducers);
        }
        let i = reducers.len();
        let pair = (
            unsafe { operand(current, 0) }.0,
            unsafe { operand(current, 1) }.0,
        );
        let args = (
            unsafe { argument(body, i as isize) }.0,
            unsafe { argument(body, (i + count) as isize) }.0,
        );
        ensure(
            i < count
                && unsafe {
                    regions(current) == 0 && results(current) == 1 && operands(current) == 2
                }
                && (pair == args || (pair.1, pair.0) == args),
            "StableHLO reduce requires independent binary reducers",
        )?;
        let reducer = current_name
            .strip_prefix("stablehlo.")
            .filter(|n| {
                matches!(
                    *n,
                    "add" | "multiply" | "minimum" | "maximum" | "and" | "or" | "xor"
                )
            })
            .ok_or("StableHLO reduce requires independent binary reducers")?;
        reducers.push(reducer.to_string());
        outputs.push(unsafe { result(current, 0) });
        current = unsafe { next(current) };
    }
    Err("StableHLO reduce region is incomplete".into())
}

unsafe fn reduction(op: Handle, inputs: &[usize]) -> Result<Vec<(Handle, Node)>> {
    let count = usize::try_from(unsafe { results(op) }).map_err(|error| error.to_string())?;
    ensure(
        count != 0 && unsafe { operands(op) == (count * 2) as isize && regions(op) == 1 },
        "StableHLO reduce requires N tensors, N initial values and N results",
    )?;
    let dimensions =
        unsafe { read_i64s(op, "dimensions", "StableHLO reduce is missing dimensions")? };
    let body = unsafe { block(region(op, 0)) };
    ensure(
        !body.0.is_null()
            && unsafe { next_block(body) }.0.is_null()
            && unsafe { arguments(body) } == (count * 2) as isize,
        "StableHLO reduce requires one region block with 2N arguments",
    )?;
    let reducers = unsafe { read_reducers(body, count)? };
    (0..count)
        .map(|index| {
            let output = unsafe { result(op, index as isize) };
            let (shape, dtype) = unsafe { signature(output) }?;
            Ok((
                output,
                Node {
                    name: "stablehlo.reduce".into(),
                    inputs: vec![inputs[index], inputs[index + count]],
                    shape,
                    dtype,
                    dimensions: dimensions.clone(),
                    reducer: reducers[index].clone(),
                    dot: String::new(),
                    constant: vec![],
                    attributes: std::collections::BTreeMap::new(),
                },
            ))
        })
        .collect()
}

unsafe fn scatter(op: Handle, inputs: &[usize]) -> Result<Vec<(Handle, Node)>> {
    ensure(
        unsafe { results(op) == 1 && operands(op) == 3 && regions(op) == 1 },
        "StableHLO scatter requires operand, indices, updates, one result, and one region",
    )?;
    let body = unsafe { block(region(op, 0)) };
    ensure(
        !body.0.is_null()
            && unsafe { next_block(body) }.0.is_null()
            && unsafe { arguments(body) } == 2,
        "StableHLO scatter requires one region block with 2 arguments",
    )?;
    let reducer = unsafe { read_reducers(body, 1)? }
        .into_iter()
        .next()
        .unwrap();
    let dims = unsafe { attribute(op, Text::new("scatter_dimension_numbers")) };
    ensure(
        !dims.0.is_null(),
        "StableHLO scatter missing scatter_dimension_numbers",
    )?;
    let mut attributes = std::collections::BTreeMap::new();
    attributes.insert("scatter_dimension_numbers".into(), unsafe {
        read_attr(dims)
    });
    let output = unsafe { result(op, 0) };
    let (shape, dtype) = unsafe { signature(output) }?;
    Ok(vec![(
        output,
        Node {
            name: "stablehlo.scatter".into(),
            inputs: inputs.to_vec(),
            shape,
            dtype,
            dimensions: vec![],
            reducer,
            dot: String::new(),
            constant: vec![],
            attributes,
        },
    )])
}

impl Graph {
    pub fn parse(source: &str, entry: &str) -> Result<Self> {
        static INIT: Once = Once::new();
        INIT.call_once(|| unsafe { initialize() });
        let session = Session(unsafe { session() });
        ensure(!session.0.is_null(), "could not create MLIR session")?;
        let context = unsafe { context(session.0) };
        ensure(!context.0.is_null(), "could not activate MLIR context")?;
        let module = Module(unsafe { parse(context, Text::new(source)) });
        ensure(!module.0.0.is_null(), "invalid StableHLO module")?;
        ensure(
            unsafe { verify(operation(module.0)) },
            "StableHLO verification failed",
        )?;
        let passes = PassManager(unsafe { pass_manager(context) });
        unsafe { add_pass(passes.0, inliner()) };
        ensure(
            unsafe { run_passes(passes.0, operation(module.0)) }.value != 0,
            "StableHLO function inlining failed",
        )?;
        let mut op = unsafe { first(body(module.0)) };
        while !op.0.is_null() {
            if unsafe { op_name(op) } == "func.func" {
                let symbol = unsafe { attribute(op, Text::new("sym_name")) };
                if !symbol.0.is_null() && unsafe { string(symbol).owned() } == entry {
                    return unsafe { Self::read(op) };
                }
            }
            op = unsafe { next(op) };
        }
        Err(format!("StableHLO entry {entry:?} not found"))
    }

    unsafe fn read(function: Handle) -> Result<Self> {
        let b = unsafe { block(region(function, 0)) };
        ensure(
            !b.0.is_null() && unsafe { next_block(b) }.0.is_null(),
            "TVM lowering requires a single function block",
        )?;
        let mut values = std::collections::HashMap::new();
        let mut graph = Self {
            inputs: vec![],
            input_dtypes: vec![],
            nodes: vec![],
            outputs: vec![],
        };
        for i in 0..unsafe { arguments(b) } {
            let arg = unsafe { argument(b, i) };
            values.insert(arg.0 as usize, i as usize);
            let (shape, dtype) = unsafe { signature(arg) }?;
            graph.inputs.push(shape);
            graph.input_dtypes.push(dtype);
        }
        let mut op = unsafe { first(b) };
        while !op.0.is_null() {
            let inputs = (0..unsafe { operands(op) })
                .map(|i| {
                    values
                        .get(&(unsafe { operand(op, i) }.0 as usize))
                        .copied()
                        .ok_or_else(|| "unknown SSA operand".to_string())
                })
                .collect::<Result<Vec<_>>>()?;
            let entries = match unsafe { op_name(op) }.as_str() {
                "func.return" => {
                    graph.outputs = inputs;
                    return Ok(graph);
                }
                "stablehlo.reduce" => unsafe { reduction(op, &inputs)? },
                "stablehlo.scatter" => unsafe { scatter(op, &inputs)? },
                _ => vec![(unsafe { result(op, 0) }, unsafe { inspect(op, inputs)? })],
            };
            for (res, node) in entries {
                values.insert(res.0 as usize, graph.inputs.len() + graph.nodes.len());
                graph.nodes.push(node);
            }
            op = unsafe { next(op) };
        }
        Err("StableHLO function has no return".into())
    }
}
