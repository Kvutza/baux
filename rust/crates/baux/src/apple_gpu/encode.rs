//! Low-level Metal command encoding, buffer slices, timing, and host power
//! queries.

use std::sync::OnceLock;

use metal::objc::{
    __send_message as send_message,
    runtime::{BOOL, Class, Object, Sel, YES},
};
use metal::{BufferRef, CommandBufferRef, ComputeCommandEncoderRef};

pub fn thread_group(width: u64) -> metal::MTLSize {
    metal::MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

pub fn bind_buffers(encoder: &ComputeCommandEncoderRef, buffers: &[(&BufferRef, u64)]) {
    for (slot, &(buffer, offset)) in buffers.iter().enumerate() {
        encoder.set_buffer(slot as u64, Some(buffer), offset);
    }
}

/// Create a concurrent compute command encoder
/// (`[command
/// computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]`)
/// so independent dispatches between explicit buffer barriers overlap on the
/// GPU.
pub fn concurrent_encoder(command: &CommandBufferRef) -> &ComputeCommandEncoderRef {
    static SEL: OnceLock<Sel> = OnceLock::new();
    let sel = SEL.get_or_init(|| Sel::register("computeCommandEncoderWithDispatchType:"));
    unsafe {
        let ptr = send_message::<Object, (u64,), *mut ComputeCommandEncoderRef>(
            command as *const CommandBufferRef as *const Object,
            *sel,
            (1u64,),
        )
        .expect("computeCommandEncoderWithDispatchType:");
        &*ptr
    }
}

/// Issue an in-pass execution and memory barrier covering all buffer resources
/// (`[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]`).
pub fn barrier_buffers(encoder: &ComputeCommandEncoderRef) {
    static BARRIER_SEL: OnceLock<Sel> = OnceLock::new();
    let sel = BARRIER_SEL.get_or_init(|| Sel::register("memoryBarrierWithScope:"));
    unsafe {
        let _ = send_message::<Object, (u64,), ()>(
            encoder as *const ComputeCommandEncoderRef as *const Object,
            *sel,
            (1u64,),
        );
    }
}

pub fn encode_value<T>(encoder: &ComputeCommandEncoderRef, slot: u64, value: &T) {
    encoder.set_bytes(
        slot,
        size_of::<T>() as u64,
        std::ptr::from_ref(value).cast(),
    );
}

pub fn buffer_slice<T: Copy>(buffer: &BufferRef, len: usize) -> Result<&[T], String> {
    let elem = std::mem::size_of::<T>();
    if elem == 0 {
        return Err("zero-sized buffer element type".into());
    }
    let cap = (buffer.length() as usize) / elem;
    if len > cap {
        return Err(format!("buffer slice length {len} exceeds capacity {cap}"));
    }
    if len == 0 {
        return Ok(&[]);
    }
    let ptr = buffer.contents().cast::<T>();
    if ptr.is_null() {
        return Err("Metal buffer host pointer is null".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// # Safety
/// Caller must ensure host-CPU access is synchronized with GPU work and no
/// other Rust reference aliases `buffer` for the lifetime of the returned
/// slice.
pub unsafe fn slice_mut<T: Copy>(buffer: &BufferRef, len: usize) -> Result<&mut [T], String> {
    let elem = std::mem::size_of::<T>();
    if elem == 0 {
        return Err("zero-sized buffer element type".into());
    }
    let cap = (buffer.length() as usize) / elem;
    if len > cap {
        return Err(format!(
            "mutable buffer slice length {len} exceeds capacity {cap}"
        ));
    }
    if len == 0 {
        return Ok(&mut []);
    }
    let ptr = buffer.contents().cast::<T>();
    if ptr.is_null() {
        return Err("Metal buffer host pointer is null".into());
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

pub fn gpu_interval(command: &CommandBufferRef) -> Option<(f64, f64)> {
    if command.status() != metal::MTLCommandBufferStatus::Completed {
        return None;
    }
    static SELECTORS: OnceLock<[Sel; 2]> = OnceLock::new();
    let selectors =
        SELECTORS.get_or_init(|| [Sel::register("GPUStartTime"), Sel::register("GPUEndTime")]);
    // These public properties are read only after successful completion.
    let read = |selector| unsafe {
        send_message::<Object, (), f64>(
            command as *const CommandBufferRef as *const Object,
            selector,
            (),
        )
        .ok()
    };
    let start = read(selectors[0])?;
    let end = read(selectors[1])?;
    (start.is_finite() && end.is_finite() && start > 0.0 && end >= start).then_some((start, end))
}

pub fn gpu_seconds(command: &CommandBufferRef) -> Option<f64> {
    gpu_interval(command).map(|(start, end)| end - start)
}

/// Read the active power-source policy without changing system settings.
pub fn power_mode() -> Result<bool, String> {
    let class = Class::get("NSProcessInfo").ok_or("NSProcessInfo unavailable")?;
    let info =
        unsafe { send_message::<Class, (), *mut Object>(class, Sel::register("processInfo"), ()) }
            .map_err(|error| format!("read process info: {error:?}"))?;
    if info.is_null() {
        return Err("NSProcessInfo returned nil".into());
    }
    let enabled = unsafe {
        send_message::<Object, (), BOOL>(info, Sel::register("isLowPowerModeEnabled"), ())
    }
    .map_err(|error| format!("read Low Power Mode: {error:?}"))?;
    Ok(enabled == YES)
}

/// Reject performance comparisons made under the OS energy-saving policy.
/// Read-only; normal optimization rounds do not call this benchmark guard.
pub fn require_power() -> Result<(), String> {
    if power_mode()? {
        return Err(
            "Low Power Mode is enabled; turn it off for kernel performance comparisons".into(),
        );
    }
    Ok(())
}

pub fn trace(stage: &str) {
    if std::env::var_os("BAUX_METAL_TRACE").is_some() {
        eprintln!("[baux-metal] {stage}");
    }
}

impl super::Runtime {
    pub fn race<F>(
        &self,
        family: &str,
        shape: &[usize],
        candidates: usize,
        rounds: usize,
        mut evaluate: F,
    ) -> Result<usize, String>
    where
        F: FnMut(usize) -> Result<Option<std::time::Duration>, String>,
    {
        let mut hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&format!("{family}:{shape:?}"), &mut hasher);
        let key = std::hash::Hasher::finish(&hasher);
        if let Some(choice) = self
            .schedules
            .lock()
            .map_err(|_| "Apple GPU schedule cache poisoned")?
            .get(&key)
        {
            return Ok(*choice);
        }
        if candidates == 0 || rounds == 0 {
            return Err("Apple GPU race must have candidates and rounds".to_string());
        }
        let mut times = vec![Vec::with_capacity(rounds); candidates];
        let mut valid = vec![true; candidates];
        for round in 0..rounds {
            for offset in 0..candidates {
                let candidate = (round + offset) % candidates;
                if !valid[candidate] {
                    continue;
                }
                if let Some(elapsed) = evaluate(candidate)? {
                    times[candidate].push(elapsed);
                } else {
                    valid[candidate] = false;
                    times[candidate].clear();
                }
            }
        }
        let mut best = None;
        for (candidate, elapsed) in times.iter_mut().enumerate() {
            if !valid[candidate] || elapsed.is_empty() {
                continue;
            }
            elapsed.sort_unstable();
            let median = elapsed[elapsed.len() / 2];
            if best.is_none_or(|(_, current)| median < current) {
                best = Some((candidate, median));
            }
        }
        let choice = best
            .map(|(candidate, _)| candidate)
            .ok_or_else(|| format!("no valid Apple GPU race for {family} {shape:?}"))?;
        self.schedules
            .lock()
            .map_err(|_| "Apple GPU schedule cache poisoned")?
            .insert(key, choice);
        Ok(choice)
    }
}
