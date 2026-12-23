//! Device session ownership, resident tensor buffers, and compiled executable
//! dispatch.

use std::any::Any;
use std::ffi::{CString, c_void};
use std::sync::{Arc, Mutex};

use super::pending::{Pending, Queue};
use super::raw;
use super::tensor_layout::{Result, Tensor, layout};

/// A device kernel must finish its writes before returning resident outputs.
pub(super) type NativeKernel = dyn Fn(&Executable, &[Buffer]) -> Result<Vec<Buffer>> + Send + Sync;

pub(super) struct Session(pub(super) Mutex<raw::Context>);

pub(super) struct Storage {
    pub(super) owner: Arc<Session>,
    pub(super) pointer: *mut c_void,
    pub(super) spec: Tensor,
    pub(super) leases: Vec<Arc<dyn Any + Send + Sync>>,
}

// Buffer handles are only accessed under their Session mutex. Metadata is
// immutable, and Arc keeps both the buffer and session live during every use.
unsafe impl Send for Storage {}
unsafe impl Sync for Storage {}

impl Drop for Storage {
    fn drop(&mut self) {
        let context = self.owner.0.lock().unwrap_or_else(|e| e.into_inner());
        // Exactly one Storage owns this retained device buffer reference.
        unsafe { (context.1.release)(self.pointer) };
    }
}

/// Immutable resident tensor; clones share the allocation and retain its owner.
#[derive(Clone)]
pub struct Buffer(pub(super) Arc<Storage>);

impl Buffer {
    pub fn spec(&self) -> &Tensor {
        &self.0.spec
    }

    pub fn read(&self) -> Result<Vec<u8>> {
        let (_, length) = layout(self.spec())?;
        let mut bytes = vec![0; length];
        self.read_into(&mut bytes)?;
        Ok(bytes)
    }

    /// Copy into caller-owned storage without an intermediate host allocation.
    pub fn read_into(&self, bytes: &mut [u8]) -> Result<()> {
        let (_, length) = layout(self.spec())?;
        if bytes.len() != length {
            return Err("readback byte length differs from tensor signature".into());
        }
        let context = self
            .0
            .owner
            .0
            .lock()
            .map_err(|_| "session mutex poisoned")?;
        let mut error = [0; 2048];
        // The buffer retains this session. The destination is writable for
        // length.
        let code = unsafe {
            (context.1.read)(
                context.0,
                self.0.pointer,
                bytes.as_mut_ptr(),
                length,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        raw::status(code, &error)
    }
}

/// A compiled function. State and RNG are ordinary tensor inputs/outputs.
#[derive(Clone)]
pub struct Executable {
    pub(super) owner: Arc<Session>,
    pub(super) inputs: Arc<[Tensor]>,
    pub(super) outputs: Arc<[Tensor]>,
    pub(super) queue: Queue,
    pub(super) kernel: Option<Arc<NativeKernel>>,
}

impl Executable {
    pub fn load(
        bytecode: &[u8],
        entry: &str,
        device: &str,
        inputs: Vec<Tensor>,
        outputs: Vec<Tensor>,
    ) -> Result<Self> {
        for spec in inputs.iter().chain(&outputs) {
            layout(spec)?;
        }
        let driver = match device {
            "cpu" => "local-task",
            "metal" => "metal",
            _ => return Err(format!("unsupported native device {device:?}")),
        };
        let driver = CString::new(driver).map_err(|e| e.to_string())?;
        let entry = CString::new(entry).map_err(|e| e.to_string())?;
        let bridge = raw::iree()?;
        let mut context = std::ptr::null_mut();
        let mut error = [0; 2048];
        // C copies bytecode; no borrowed input pointer survives this call.
        let code = unsafe {
            (bridge.load)(
                bytecode.as_ptr(),
                bytecode.len(),
                driver.as_ptr(),
                entry.as_ptr(),
                &mut context,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        raw::status(code, &error)?;
        let owner = Arc::new(Session(Mutex::new(raw::Context(context, &bridge.api))));
        Ok(Self {
            owner,
            inputs: inputs.into(),
            outputs: outputs.into(),
            queue: Queue::new()?,
            kernel: None,
        })
    }

    /// Load an already compiled TVM artifact through the shared portable ABI.
    pub fn load_tvm(
        library: &str,
        entry: &str,
        device: &str,
        inputs: Vec<Tensor>,
        outputs: Vec<Tensor>,
    ) -> Result<Self> {
        for spec in inputs.iter().chain(&outputs) {
            layout(spec)?;
        }
        let library = CString::new(library).map_err(|error| error.to_string())?;
        let entry = CString::new(entry).map_err(|error| error.to_string())?;
        let device = CString::new(device).map_err(|error| error.to_string())?;
        let bridge = raw::tvm()?;
        let mut pointer = std::ptr::null_mut();
        let mut error = [0; 2048];
        let code = unsafe {
            (bridge.load)(
                library.as_ptr(),
                entry.as_ptr(),
                device.as_ptr(),
                &raw mut pointer,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        raw::status(code, &error)?;
        Ok(Self {
            owner: Arc::new(Session(Mutex::new(raw::Context(pointer, &bridge.api)))),
            inputs: inputs.into(),
            outputs: outputs.into(),
            queue: Queue::new()?,
            kernel: None,
        })
    }

    pub fn put(&self, spec: Tensor, bytes: &[u8]) -> Result<Buffer> {
        let (dtype, length) = layout(&spec)?;
        if bytes.len() != length {
            return Err("upload byte length differs from tensor signature".into());
        }
        let shape: Vec<usize> = spec.shape.clone();
        let context = self.owner.0.lock().map_err(|_| "session mutex poisoned")?;
        let mut pointer = std::ptr::null_mut();
        let mut error = [0; 2048];
        // C copies the supplied bytes into a device-owned allocation.
        let code = unsafe {
            (context.1.put)(
                context.0,
                shape.as_ptr(),
                shape.len(),
                dtype,
                bytes.as_ptr(),
                bytes.len(),
                &mut pointer,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        raw::status(code, &error)?;
        drop(context);
        Ok(Buffer(Arc::new(Storage {
            owner: self.owner.clone(),
            pointer,
            spec,
            leases: Vec::new(),
        })))
    }

    fn validate(&self, inputs: &[Buffer]) -> Result<()> {
        if inputs.len() != self.inputs.len() {
            return Err("input count differs from program signature".into());
        }
        for (input, spec) in inputs.iter().zip(self.inputs.iter()) {
            if !Arc::ptr_eq(&self.owner, &input.0.owner) {
                return Err("buffer belongs to another session".into());
            }
            if input.spec() != spec {
                return Err("input tensor differs from program signature".into());
            }
        }
        Ok(())
    }

    fn check_outputs(&self, outputs: &[Buffer]) -> Result<()> {
        if outputs.len() != self.outputs.len() {
            return Err("native output count differs from signature".into());
        }
        for (value, spec) in outputs.iter().zip(self.outputs.iter()) {
            if !Arc::ptr_eq(&self.owner, &value.0.owner) || value.spec() != spec {
                return Err("native output owner or tensor differs from signature".into());
            }
        }
        Ok(())
    }

    // A compiled result may alias any input. Carry external mutation leases
    // through all results, including pass-throughs, without retaining complete
    // chains of input allocations. Deduplicate by Arc identity.
    fn inherit(&self, inputs: &[Buffer], outputs: &mut [Buffer]) {
        for output in outputs {
            let mut leases = output.0.leases.clone();
            for lease in inputs.iter().flat_map(|v| &v.0.leases) {
                if !leases.iter().any(|other| Arc::ptr_eq(other, lease)) {
                    leases.push(lease.clone());
                }
            }
            if leases.len() == output.0.leases.len() {
                continue;
            }
            // Each new Storage must own a retained device view reference.
            let context = self.owner.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { (context.1.retain)(output.0.pointer) };
            let replacement = Buffer(Arc::new(Storage {
                owner: self.owner.clone(),
                pointer: output.0.pointer,
                spec: output.spec().clone(),
                leases,
            }));
            drop(context);
            *output = replacement;
        }
    }

    pub fn run(&self, inputs: &[Buffer]) -> Result<Vec<Buffer>> {
        self.validate(inputs)?;
        if let Some(kernel) = &self.kernel {
            let mut outputs = kernel(self, inputs)?;
            self.check_outputs(&outputs)?;
            self.inherit(inputs, &mut outputs);
            return Ok(outputs);
        }
        let pointers: Vec<_> = inputs.iter().map(|v| v.0.pointer).collect();
        let mut outputs = vec![std::ptr::null_mut(); self.outputs.len()];
        let context = self.owner.0.lock().map_err(|_| "session mutex poisoned")?;
        let mut error = [0; 2048];
        // Inputs remain retained and the bridge returns owned result
        // references.
        let code = unsafe {
            (context.1.call)(
                context.0,
                pointers.as_ptr(),
                pointers.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        raw::status(code, &error)?;
        let valid = outputs
            .iter()
            .zip(self.outputs.iter())
            .all(|(&pointer, spec)| {
                let shape: Vec<usize> = spec.shape.clone();
                let dtype = layout(spec).expect("validated signature").0;
                // Output references are live and Session is locked.
                unsafe { (context.1.matches)(pointer, shape.as_ptr(), shape.len(), dtype) != 0 }
            });
        if !valid {
            for pointer in outputs {
                unsafe { (context.1.release)(pointer) };
            }
            return Err("compiled output differs from program signature".into());
        }
        drop(context);
        let mut outputs: Vec<Buffer> = outputs
            .into_iter()
            .zip(self.outputs.iter())
            .map(|(pointer, spec)| {
                Buffer(Arc::new(Storage {
                    owner: self.owner.clone(),
                    pointer,
                    spec: spec.clone(),
                    leases: Vec::new(),
                }))
            })
            .collect();
        self.inherit(inputs, &mut outputs);
        Ok(outputs)
    }

    /// Submit without blocking the caller. Completion contains resident
    /// tensors.
    pub fn submit(&self, inputs: Vec<Buffer>) -> Result<Pending<Buffer>> {
        self.validate(&inputs)?;
        let executable = self.clone();
        self.queue.submit(move || executable.run(&inputs))
    }
}
