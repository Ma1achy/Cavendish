//! The device on a native process: made here, on the most capable adapter, and waited on when
//! that is what is asked (errors caught in a scope, pixels read back).

use crate::{AdapterReport, Gpu};

impl Gpu {
    /// Creates the device on the most capable adapter.
    ///
    /// # Errors
    /// When no adapter is found or the device cannot be created; the message says which.
    pub fn new() -> Result<Self, String> {
        Self::with_options(crate::GpuOptions::from_env())
    }

    /// [`Gpu::new`] with the profiling features `options` ask for, where the adapter has them
    /// (`CAV_GPU_TIMING` and `CAV_GPU_STATS` are [`crate::GpuOptions::from_env`]).
    ///
    /// # Errors
    /// As [`Gpu::new`].
    pub fn with_options(options: crate::GpuOptions) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN | wgpu::Backends::DX12),
            flags: wgpu::InstanceFlags::from_build_config().with_env(),
            backend_options: wgpu::BackendOptions::from_env_or_default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: None,
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU adapter (Vulkan or DX12) was found: {e}"))?;
        // Profiling only: timestamp queries (and, opt in, pipeline statistics) where the adapter
        // has them.
        let timing = wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        let mut required_features = crate::wanted_features(&adapter);
        if options.timing {
            required_features |= adapter.features() & timing;
        }
        if options.statistics {
            required_features |= adapter.features() & wgpu::Features::PIPELINE_STATISTICS_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cavendish"),
            required_features,
            ..Default::default()
        }))
        .map_err(|e| format!("the adapter `{}` refused a device: {e}", adapter.get_info().name))?;
        Ok(Self { instance, adapter, device, queue, ledger: crate::memory::GpuLedger::new() })
    }

    pub(crate) fn poll_cleanup(&self) {
        self.queue.submit([]);
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Waits for every submitted command to finish: the one place a blocking poll is made, so
    /// that [`crate::blocking_polls`] counts them. For picture-taking and tests, never for a
    /// frame that is shown (the timing ring exists so that a timed frame does not call it).
    ///
    /// # Errors
    /// When the device is lost.
    pub fn wait_idle(&self) -> Result<(), String> {
        crate::BLOCKING_POLLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| format!("waiting for the GPU: {e}"))
    }

    /// Runs `work` and turns a validation error raised by wgpu while it ran into an `Err`, where
    /// it would otherwise reach wgpu's default handler and panic.
    ///
    /// # Errors
    /// What the GPU refused.
    pub fn checked<T>(&self, work: impl FnOnce() -> T) -> Result<T, String> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let done = work();
        match pollster::block_on(scope.pop()) {
            None => Ok(done),
            Some(error) => Err(format!("the GPU refused the work: {error}")),
        }
    }

    /// Every adapter the instance can see, on every enabled backend.
    #[must_use]
    pub fn all_adapters(&self) -> Vec<AdapterReport> {
        pollster::block_on(self.instance.enumerate_adapters(wgpu::Backends::all()))
            .iter()
            .map(|a| AdapterReport::of(&a.get_info()))
            .collect()
    }

    /// Copies an RGBA8 texture back to the CPU: `width × height × 4` bytes, rows top to bottom,
    /// each pixel `[red, green, blue, alpha]` as the texture stores it (sRGB-encoded for an sRGB
    /// format). The texture must have been created with `COPY_SRC`. It waits for the GPU: not
    /// for a frame that is only to be shown.
    ///
    /// # Errors
    /// When the device is lost or the buffer cannot be mapped.
    pub fn read_rgba8(&self, texture: &wgpu::Texture) -> Result<Vec<u8>, String> {
        let (width, height) = (texture.width(), texture.height());
        let row_bytes = width * 4;
        let padded = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.tracked_buffer(
            cav_prof::memory::GpuMemoryKind::Readback,
            &wgpu::BufferDescriptor {
                label: Some("read-back"),
                size: u64::from(padded) * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            },
        );
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait_idle()?;
        receiver
            .recv()
            .map_err(|e| format!("the read-back never completed: {e}"))?
            .map_err(|e| format!("mapping the read-back buffer: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("reading the mapped buffer: {e}"))?;
        let mut rgba = Vec::with_capacity((row_bytes * height) as usize);
        for row in 0..height {
            let start = (row * padded) as usize;
            rgba.extend_from_slice(&data[start..start + row_bytes as usize]);
        }
        Ok(rgba)
    }

    /// Copies the whole of `buffer` back to the CPU, waiting for the GPU: for tests of kernels
    /// against their CPU twins, never for a frame. The buffer must have been created with
    /// `COPY_SRC`.
    ///
    /// # Errors
    /// When the device is lost or the copy cannot be mapped.
    pub fn read_buffer(&self, buffer: &wgpu::Buffer) -> Result<Vec<u8>, String> {
        let copy = self.tracked_buffer(
            cav_prof::memory::GpuMemoryKind::Readback,
            &wgpu::BufferDescriptor {
                label: Some("read-back"),
                size: buffer.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            },
        );
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        let slice = copy.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait_idle()?;
        receiver
            .recv()
            .map_err(|e| format!("the read-back never completed: {e}"))?
            .map_err(|e| format!("mapping the read-back buffer: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("reading the mapped buffer: {e}"))?;
        Ok(data.to_vec())
    }
}

impl Gpu {
    /// The smallest time two timestamps can tell apart, in milliseconds: one tick of the queue's
    /// clock.
    #[must_use]
    pub fn timestamp_quantum_ms(&self) -> f64 {
        f64::from(self.queue.get_timestamp_period()) * 1e-6
    }
}
