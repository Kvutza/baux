use super::*;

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
