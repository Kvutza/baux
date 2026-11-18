//! Device-resident Muon/AdamW primitives. These consume analytic gradients;
//! they do not implement a model backward pass or replace the BO optimizer.
//! Gradient optimizers serve as external baselines rather than baux
//! contributions. References:
//! - Keller Jordan et al., "Muon: An optimizer for hidden layers in neural networks"
//!   (2024, https://github.com/KellerJordan/Muon).
//! - Noah Amsel, David Persson, Christopher Musco, and Robert M. Gower, "The
//!   Polar Express: Optimal Matrix Sign Methods and Their Application to the
//!   Muon Algorithm", arXiv:2505.16932 (2025).
//! - Ilya Loshchilov and Frank Hutter, "Decoupled Weight Decay Regularization",
//!   ICLR 2019 (arXiv:1711.05101).
pub use baux::semantics::muon::{POLAR, Polynomial, Shape, Step, reference};

#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod probe;

#[cfg(all(target_os = "macos", feature = "metal"))]
mod bank {
    use super::{Shape, Step, metal};
    use ::metal::{BufferRef, CommandBufferRef};

    #[derive(Clone, Copy)]
    pub struct MatrixSlice {
        offset: u64,
        shape: Shape,
    }

    #[derive(Clone, Copy)]
    pub struct AuxMatrixSlice {
        offset: u64,
        rows: u32,
        cols: u32,
    }

    #[derive(Clone, Copy)]
    pub struct VectorSlice {
        offset: u64,
        count: u32,
    }

    enum Mode {
        Muon {
            matrices: Vec<(metal::Muon, u64)>,
            vectors: Vec<(metal::Adam, u64)>,
            workspace: metal::Workspace,
        },
        MuonVs {
            matrices: Vec<(metal::MuonVs, u64)>,
            aux_matrices: Vec<(metal::MeqMatrix, u64)>,
            vectors: Vec<(metal::MeqVector, u64)>,
            workspace: metal::Workspace,
        },
        Adamw {
            matrices: Vec<(metal::Adam, u64)>,
            vectors: Vec<(metal::Adam, u64)>,
        },
    }

    pub struct Optimizer {
        mode: Mode,
        matrix_step: Step,
        vector_step: Step,
    }

    impl MatrixSlice {
        pub fn new(offset: u64, rows: u32, cols: u32, batch: u32) -> Result<Self, String> {
            Ok(Self {
                offset,
                shape: Shape::new(rows, cols, batch)?,
            })
        }
    }

    impl AuxMatrixSlice {
        pub fn new(offset: u64, rows: u32, cols: u32) -> Result<Self, String> {
            let _ = Shape::new(rows, cols, 1)?;
            Ok(Self { offset, rows, cols })
        }
    }

    impl VectorSlice {
        pub const fn new(offset: u64, count: u32) -> Self {
            Self { offset, count }
        }
    }

    impl Optimizer {
        pub fn new(
            weights: &BufferRef,
            matrices: &[MatrixSlice],
            vectors: &[VectorSlice],
            workspace: (u32, u32, u32),
        ) -> Result<Self, String> {
            let matrices = matrices
                .iter()
                .map(|bank| {
                    metal::Muon::new(bank.shape, weights, bank.offset).map(|v| (v, bank.offset))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let vectors = vectors
                .iter()
                .map(|bank| {
                    metal::Adam::new(weights, bank.offset, bank.count).map(|v| (v, bank.offset))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self {
                mode: Mode::Muon {
                    matrices,
                    vectors,
                    workspace: metal::Workspace::new(Shape::new(
                        workspace.0,
                        workspace.1,
                        workspace.2,
                    )?)?,
                },
                matrix_step: Step::muon(),
                vector_step: Step::adamw(),
            })
        }

        pub fn muon_vs(
            weights: &BufferRef,
            matrices: &[MatrixSlice],
            aux_matrices: &[AuxMatrixSlice],
            vectors: &[VectorSlice],
            workspace: (u32, u32, u32),
        ) -> Result<Self, String> {
            let matrices = matrices
                .iter()
                .map(|bank| {
                    metal::MuonVs::new(bank.shape, weights, bank.offset).map(|v| (v, bank.offset))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let aux_matrices = aux_matrices
                .iter()
                .map(|bank| {
                    metal::MeqMatrix::new(bank.rows, bank.cols, weights, bank.offset)
                        .map(|v| (v, bank.offset))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let vectors = vectors
                .iter()
                .map(|bank| {
                    metal::MeqVector::new(weights, bank.offset, bank.count)
                        .map(|v| (v, bank.offset))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let step = Step::muon_vs();
            Ok(Self {
                mode: Mode::MuonVs {
                    matrices,
                    aux_matrices,
                    vectors,
                    workspace: metal::Workspace::new(Shape::new(
                        workspace.0,
                        workspace.1,
                        workspace.2,
                    )?)?,
                },
                matrix_step: step,
                vector_step: step,
            })
        }

        pub fn adamw(
            weights: &BufferRef,
            matrices: &[MatrixSlice],
            vectors: &[VectorSlice],
        ) -> Result<Self, String> {
            let matrices = matrices
                .iter()
                .map(|bank| {
                    metal::Adam::new(weights, bank.offset, bank.shape.elements() as u32)
                        .map(|v| (v, bank.offset))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let vectors = vectors
                .iter()
                .map(|bank| {
                    metal::Adam::new(weights, bank.offset, bank.count).map(|v| (v, bank.offset))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self {
                mode: Mode::Adamw { matrices, vectors },
                matrix_step: Step::adamw(),
                vector_step: Step::adamw(),
            })
        }

        pub fn set_steps(&mut self, matrix_step: Step, vector_step: Step) -> Result<(), String> {
            matrix_step.validate()?;
            vector_step.validate()?;
            self.matrix_step = matrix_step;
            self.vector_step = vector_step;
            Ok(())
        }

        pub fn encode(
            &mut self,
            command: &CommandBufferRef,
            weights: &BufferRef,
            gradients: &BufferRef,
        ) -> Result<(), String> {
            if command.status() != ::metal::MTLCommandBufferStatus::NotEnqueued {
                return Err("optimizer requires an unsubmitted command buffer".into());
            }
            let encoder = command.new_compute_command_encoder();
            let result = (|| -> Result<(), String> {
                match &mut self.mode {
                    Mode::Muon {
                        matrices,
                        vectors,
                        workspace,
                    } => {
                        for (idx, (optimizer, offset)) in matrices.iter_mut().enumerate() {
                            if idx > 0 {
                                baux::apple_gpu::barrier_buffers(encoder);
                            }
                            optimizer.encode_pass(
                                workspace,
                                encoder,
                                weights,
                                *offset,
                                gradients,
                                *offset * 2,
                                self.matrix_step,
                            )?;
                        }
                        for (optimizer, offset) in vectors {
                            optimizer.encode_pass(
                                encoder,
                                weights,
                                *offset,
                                gradients,
                                *offset * 2,
                                self.vector_step,
                            )?;
                        }
                    }
                    Mode::MuonVs {
                        matrices,
                        aux_matrices,
                        vectors,
                        workspace,
                    } => {
                        for (idx, (optimizer, offset)) in matrices.iter_mut().enumerate() {
                            if idx > 0 {
                                baux::apple_gpu::barrier_buffers(encoder);
                            }
                            optimizer.encode_pass(
                                workspace,
                                encoder,
                                weights,
                                *offset,
                                gradients,
                                *offset * 2,
                                self.matrix_step,
                            )?;
                        }
                        for (optimizer, offset) in aux_matrices {
                            baux::apple_gpu::barrier_buffers(encoder);
                            optimizer.encode_pass(
                                encoder,
                                weights,
                                *offset,
                                gradients,
                                *offset * 2,
                                self.vector_step,
                            )?;
                        }
                        for (optimizer, offset) in vectors {
                            baux::apple_gpu::barrier_buffers(encoder);
                            optimizer.encode_pass(
                                encoder,
                                weights,
                                *offset,
                                gradients,
                                *offset * 2,
                                self.vector_step,
                            )?;
                        }
                    }
                    Mode::Adamw { matrices, vectors } => {
                        for (optimizer, offset) in matrices {
                            optimizer.encode_pass(
                                encoder,
                                weights,
                                *offset,
                                gradients,
                                *offset * 2,
                                self.matrix_step,
                            )?;
                        }
                        for (optimizer, offset) in vectors {
                            optimizer.encode_pass(
                                encoder,
                                weights,
                                *offset,
                                gradients,
                                *offset * 2,
                                self.vector_step,
                            )?;
                        }
                    }
                }
                Ok(())
            })();
            encoder.end_encoding();
            result
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
pub use bank::{AuxMatrixSlice, MatrixSlice, Optimizer, VectorSlice};
