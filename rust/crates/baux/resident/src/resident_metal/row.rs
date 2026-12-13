//! Fenced write-once GPU parameter row backed by `Arc<metal::Buffer>`.

use std::sync::Arc;

use metal::{Buffer, CommandBuffer, MTLCommandBufferStatus};

use super::read;

/// Fenced write-once GPU parameter row backed by `Arc<metal::Buffer>`.
#[derive(Clone, Debug)]
pub struct DeviceRow {
    buffer: Arc<Buffer>,
    fence: Option<Arc<CommandBuffer>>,
    dimensions: usize,
}

impl DeviceRow {
    pub(super) fn new(
        buffer: Arc<Buffer>,
        fence: Option<Arc<CommandBuffer>>,
        dimensions: usize,
    ) -> Self {
        Self {
            buffer,
            fence,
            dimensions,
        }
    }

    /// Borrow the underlying Metal buffer immediately for pipelined GPU work
    /// without blocking the host thread.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Shared write-once buffer handle.
    pub fn arc(&self) -> &Arc<Buffer> {
        &self.buffer
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Wait for any pending GPU producer fence before reading on the CPU.
    pub fn wait(&self) -> Result<&Buffer, String> {
        if let Some(command) = &self.fence {
            command.wait_until_completed();
            if command.status() != MTLCommandBufferStatus::Completed {
                return Err(format!(
                    "Metal DeviceRow command failed: {:?}",
                    command.status()
                ));
            }
        }
        Ok(&self.buffer)
    }

    /// Synchronize the producer fence and copy the `u16` row to host memory.
    pub fn read_u16(&self) -> Result<Vec<u16>, String> {
        let buf = self.wait()?;
        Ok(read::<u16>(buf, self.dimensions))
    }
}
