//! ONNX Runtime (`ort`) backend for Kokoro-style acoustic models (`backend-ort` feature).
//!
//! [`KokoroOnnxBackend`] automatically inspects ONNX graph input/output signatures (`tokens` or
//! `input_ids`, 2D or 3D `style`, and 0D scalar or 1D `speed`) so `fp32`, `fp16`, and `int8`
//! Kokoro v1.0 exports run seamlessly on CPU.

use std::fmt;
use std::path::Path;
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, ValueType};

use crate::backend::AcousticBackend;
use crate::error::{CadenziaError, Result};
use crate::vocab::{MAX_PHONEME_TOKENS, pad_tokens};
use crate::voice::STYLE_DIM;

/// Default Kokoro output sample rate (24 kHz).
pub const KOKORO_SAMPLE_RATE: u32 = 24_000;

static SHARED_ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

fn shared_environment(dylib_path: Option<&Path>) -> Result<Environment> {
    let mut guard = SHARED_ORT_ENV
        .lock()
        .map_err(|e| CadenziaError::ModelLoad(format!("ORT environment mutex poisoned: {e}")))?;
    if let Some(env) = guard.as_ref() {
        let cloned = env.clone();
        drop(guard);
        return Ok(cloned);
    }

    #[cfg(feature = "ort-load-dynamic")]
    let builder = if let Some(path) = dylib_path {
        ort::init_from(path).map_err(|e| {
            CadenziaError::ModelLoad(format!(
                "failed to load ONNX Runtime dylib '{}': {e}",
                path.display()
            ))
        })?
    } else {
        ort::init()
    };

    #[cfg(not(feature = "ort-load-dynamic"))]
    let builder = {
        let _ = dylib_path;
        ort::init()
    };

    let env = builder
        .with_name("cadenzia")
        .with_telemetry(false)
        .build()
        .map_err(|e| CadenziaError::ModelLoad(format!("failed to init ONNX Runtime: {e}")))?;
    *guard = Some(env.clone());
    drop(guard);
    Ok(env)
}

#[derive(Debug, Clone)]
struct GraphSignature {
    tokens_name: String,
    style_name: String,
    speed_name: String,
    style_rank: usize,
    speed_rank: usize,
    output_name: String,
}

/// ONNX Runtime acoustic backend supporting Kokoro v1.0 (`fp32`, `fp16`, `int8`).
pub struct KokoroOnnxBackend {
    session: Mutex<Session>,
    sig: GraphSignature,
    sample_rate: u32,
}

impl fmt::Debug for KokoroOnnxBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KokoroOnnxBackend")
            .field("sig", &self.sig)
            .field("sample_rate", &self.sample_rate)
            .finish_non_exhaustive()
    }
}

impl KokoroOnnxBackend {
    /// Initializes the global ONNX Runtime environment from a specific `onnxruntime`
    /// shared library path before loading models (requires the `ort-load-dynamic` feature).
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::ModelLoad`] if loading the shared library or initializing
    /// ONNX Runtime fails.
    #[cfg(feature = "ort-load-dynamic")]
    pub fn init_dynamic_runtime(dylib_path: impl AsRef<Path>) -> Result<()> {
        let _env = shared_environment(Some(dylib_path.as_ref()))?;
        Ok(())
    }

    /// Loads a Kokoro ONNX model from disk.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::ModelLoad`] if ONNX Runtime fails to initialize,
    /// the model cannot be loaded, or its graph inputs/outputs are incompatible.
    pub fn from_file(path: impl AsRef<Path>, threads: Option<usize>) -> Result<Self> {
        Self::from_file_with_dylib(path, threads, None)
    }

    pub(crate) fn from_file_with_dylib(
        path: impl AsRef<Path>,
        threads: Option<usize>,
        dylib_path: Option<&Path>,
    ) -> Result<Self> {
        let env = shared_environment(dylib_path)?;
        let mut builder = Session::builder(&env)
            .map_err(|e| CadenziaError::ModelLoad(format!("session builder failed: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| CadenziaError::ModelLoad(format!("optimization level failed: {e}")))?;

        if let Some(n) = threads {
            builder = builder
                .with_intra_threads(n.max(1))
                .map_err(|e| CadenziaError::ModelLoad(format!("intra_threads failed: {e}")))?;
        }

        let session = builder
            .commit_from_file(path.as_ref())
            .map_err(|e| CadenziaError::ModelLoad(format!("failed to load ONNX model: {e}")))?;

        Self::from_session(session)
    }

    /// Loads a Kokoro ONNX model from an in-memory byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::ModelLoad`] if ONNX Runtime fails to initialize,
    /// the model bytes are invalid, or its graph inputs/outputs are incompatible.
    pub fn from_memory(bytes: &[u8], threads: Option<usize>) -> Result<Self> {
        Self::from_memory_with_dylib(bytes, threads, None)
    }

    pub(crate) fn from_memory_with_dylib(
        bytes: &[u8],
        threads: Option<usize>,
        dylib_path: Option<&Path>,
    ) -> Result<Self> {
        let env = shared_environment(dylib_path)?;
        let mut builder = Session::builder(&env)
            .map_err(|e| CadenziaError::ModelLoad(format!("session builder failed: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| CadenziaError::ModelLoad(format!("optimization level failed: {e}")))?;

        if let Some(n) = threads {
            builder = builder
                .with_intra_threads(n.max(1))
                .map_err(|e| CadenziaError::ModelLoad(format!("intra_threads failed: {e}")))?;
        }

        let session = builder
            .commit_from_memory(bytes)
            .map_err(|e| CadenziaError::ModelLoad(format!("failed to load ONNX bytes: {e}")))?;

        Self::from_session(session)
    }

    fn from_session(session: Session) -> Result<Self> {
        let sig = inspect_signature(&session)?;
        Ok(Self {
            session: Mutex::new(session),
            sig,
            sample_rate: KOKORO_SAMPLE_RATE,
        })
    }
}

fn inspect_signature(session: &Session) -> Result<GraphSignature> {
    let inputs = session.inputs();
    let outputs = session.outputs();

    if outputs.is_empty() {
        return Err(CadenziaError::ModelLoad(
            "ONNX model declares zero outputs".into(),
        ));
    }

    let mut tokens_name = None;
    let mut style_name = None;
    let mut style_rank = 2_usize;
    let mut speed_name = None;
    let mut speed_rank = 1_usize;

    for inlet in inputs {
        let name = inlet.name();
        let rank = match inlet.dtype() {
            ValueType::Tensor { shape, .. } => shape.len(),
            _ => 0,
        };
        if name == "tokens" || name == "input_ids" {
            tokens_name = Some(name.to_owned());
        } else if name == "style" {
            style_name = Some(name.to_owned());
            if rank == 2 || rank == 3 {
                style_rank = rank;
            }
        } else if name == "speed" {
            speed_name = Some(name.to_owned());
            speed_rank = rank;
        }
    }

    let tokens_name = tokens_name.ok_or_else(|| {
        CadenziaError::ModelLoad("ONNX model missing 'tokens' or 'input_ids' input".into())
    })?;
    let style_name = style_name
        .ok_or_else(|| CadenziaError::ModelLoad("ONNX model missing 'style' input".into()))?;
    let speed_name = speed_name
        .ok_or_else(|| CadenziaError::ModelLoad("ONNX model missing 'speed' input".into()))?;

    let output_name = outputs
        .iter()
        .find(|o| o.name() == "audio" || o.name() == "waveform")
        .unwrap_or(&outputs[0])
        .name()
        .to_owned();

    Ok(GraphSignature {
        tokens_name,
        style_name,
        speed_name,
        style_rank,
        speed_rank,
        output_name,
    })
}

impl AcousticBackend for KokoroOnnxBackend {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn max_tokens(&self) -> usize {
        MAX_PHONEME_TOKENS
    }

    fn synthesize_tokens(
        &self,
        unpadded_tokens: &[i64],
        style: &[f32; STYLE_DIM],
        speed: f32,
    ) -> Result<Vec<f32>> {
        if unpadded_tokens.is_empty() {
            return Ok(Vec::new());
        }

        let padded = pad_tokens(unpadded_tokens);
        let tokens_tensor = Tensor::from_array(([1_usize, padded.len()], padded))
            .map_err(|e| CadenziaError::Inference(format!("tokens tensor error: {e}")))?;

        let style_vec = style.to_vec();
        let style_tensor = if self.sig.style_rank == 3 {
            Tensor::from_array(([1_usize, 1, STYLE_DIM], style_vec))
        } else {
            Tensor::from_array(([1_usize, STYLE_DIM], style_vec))
        }
        .map_err(|e| CadenziaError::Inference(format!("style tensor error: {e}")))?;

        let speed_tensor = if self.sig.speed_rank == 0 {
            Tensor::from_array(((), vec![speed]))
        } else {
            Tensor::from_array(([1_usize], vec![speed]))
        }
        .map_err(|e| CadenziaError::Inference(format!("speed tensor error: {e}")))?;

        let inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
            (self.sig.tokens_name.as_str(), tokens_tensor.into()),
            (self.sig.style_name.as_str(), style_tensor.into()),
            (self.sig.speed_name.as_str(), speed_tensor.into()),
        ];

        let mut session = self
            .session
            .lock()
            // A panic during `session.run` does not corrupt the session's state, so the guard of
            // a poisoned lock is still usable: recover it rather than failing every later call.
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let outputs = session
            .run(inputs)
            .map_err(|e| CadenziaError::Inference(format!("ONNX inference failed: {e}")))?;

        let audio_val = outputs.get(&self.sig.output_name).ok_or_else(|| {
            CadenziaError::Inference(format!("missing output tensor '{}'", self.sig.output_name))
        })?;

        let (_shape, slice) = audio_val
            .try_extract_tensor::<f32>()
            .map_err(|e| CadenziaError::Inference(format!("output tensor extract failed: {e}")))?;

        let samples = slice.to_vec();
        drop(outputs);
        drop(session);
        Ok(samples)
    }
}
