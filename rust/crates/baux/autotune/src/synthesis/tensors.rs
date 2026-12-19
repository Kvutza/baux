//! The tensor graph adapter for target-independent whole-program selection.

use super::{Experiment, Selection, Workload};
use ::executor::target::{State, Target};
use ::plan::plan::CompiledPlan;
use ::synth::synth::{Algorithm, Choice, Executable, Graph, Kernels, Module, Policy, Tensor};

/// Ready to launch on fresh inputs. The certificate is the Lean source
/// for the matrix-chain equalities, if any, used by this specific candidate.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub module: Module,
    pub executable: Executable,
    pub certificate: Option<String>,
}

impl Compiled {
    pub fn load<T: Target<Err = String>>(
        &self,
        target: T,
        inputs: &[Vec<f32>],
    ) -> Result<State<T>, String> {
        let ex = &self.executable;
        let mut st = State::new(target, ex.plan.clone(), &ex.specs, vec![])?;
        self.module.bind(&mut st, inputs)?;
        Ok(st)
    }

    pub fn run<T: Target<Err = String>>(
        &self,
        target: T,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, String> {
        self.module.read(&self.load(target, inputs)?.run()?)
    }
}

struct Tensors<'a, F> {
    target: F,
    base: Module,
    chain: Option<(Module, String)>,
    inputs: [&'a [Vec<f32>]; 2],
}

impl<T: Target<Err = String>, F: Fn() -> Result<T, String>> Workload for Tensors<'_, F> {
    type Device = T;
    type Model = Compiled;

    fn choices(&self, policy: Policy) -> Vec<Choice> {
        if self.chain.is_some() {
            policy.choices(&[Algorithm::Chain, Algorithm::Original])
        } else {
            policy.choices(&[Algorithm::Original])
        }
    }

    fn build(&self, c: Choice, p: Policy) -> Result<Compiled, String> {
        let (m, certificate) = match c.algorithm {
            Algorithm::Original => (&self.base, None),
            Algorithm::Chain if p.arithmetic.is_relaxed() => {
                let (graph, proof) = self.chain.as_ref().ok_or("no legal chain rewrite")?;
                (graph, Some(proof.clone()))
            }
            _ => return Err("algorithm outside tensor contract".into()),
        };
        let mut ex = m.graph.clone().compile(c.recipe)?;
        p.specialize(&mut ex.plan, &mut ex.specs, c.rank)?;
        Ok(Compiled {
            module: m.clone(),
            executable: ex,
            certificate,
        })
    }

    fn parts(model: &Compiled) -> (&CompiledPlan, &Kernels) {
        (&model.executable.plan, &model.executable.specs)
    }

    fn load(&self, m: &Compiled, case: usize) -> Result<State<T>, String> {
        m.load((self.target)()?, self.inputs[case])
    }

    fn run(&self, _: &Compiled, st: State<T>) -> Result<State<T>, String> {
        st.run()
    }
}

impl Experiment {
    /// Generate a program from its outputs. Provide an example and a separate
    /// validation case in input order. A factory permits non-Clone GPU targets.
    pub fn compile<T: Target<Err = String>>(
        &self,
        graph: &Graph,
        outputs: &[Tensor],
        inputs: [&[Vec<f32>]; 2],
        target: impl Fn() -> Result<T, String>,
    ) -> Result<Selection<Compiled>, String> {
        let base = graph.lower(outputs, Default::default())?;
        let rewritten = graph.reassociate(outputs, self.policy.arithmetic, 128)?;
        let chain = if rewritten.certificates.is_empty() {
            None
        } else {
            Some((
                rewritten
                    .graph
                    .lower(&rewritten.outputs, Default::default())?,
                rewritten.lean(),
            ))
        };
        self.select(&Tensors {
            target,
            base,
            chain,
            inputs,
        })
    }
}
