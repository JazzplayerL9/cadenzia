//! Opt-in OS speaker playback backed by `rodio` (MIT / Apache-2.0).

use std::fmt;
use std::num::NonZero;

use rodio::buffer::SamplesBuffer;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player};

use crate::audio::{AudioBuffer, AudioChunk};
use crate::error::{CadenziaError, Result};

/// Streaming audio output player for playing synthesized PCM directly through the system speakers.
pub struct AudioPlayer {
    _sink: MixerDeviceSink,
    player: Player,
}

impl fmt::Debug for AudioPlayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioPlayer")
            .field("empty", &self.is_empty())
            .finish()
    }
}

impl AudioPlayer {
    /// Opens the default OS audio output device.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Audio`] if no default audio output device is available
    /// or opening the stream fails.
    pub fn try_default() -> Result<Self> {
        let mut sink = DeviceSinkBuilder::open_default_sink()
            .map_err(|e| CadenziaError::Audio(format!("failed to open default audio sink: {e}")))?;
        sink.log_on_drop(false);
        let player = Player::connect_new(sink.mixer());
        Ok(Self {
            _sink: sink,
            player,
        })
    }

    /// Enqueues mono `f32` PCM samples at `sample_rate` Hz for sequential playback.
    pub fn enqueue_samples(&self, samples: Vec<f32>, sample_rate: u32) {
        if samples.is_empty() {
            return;
        }
        let Some(rate) = NonZero::new(sample_rate) else {
            return;
        };
        let source = SamplesBuffer::new(NonZero::<u16>::MIN, rate, samples);
        self.player.append(source);
    }

    /// Enqueues a complete [`AudioBuffer`] for playback.
    pub fn enqueue_buffer(&self, audio: &AudioBuffer) {
        self.enqueue_samples(audio.samples.clone(), audio.sample_rate);
    }

    /// Enqueues a single [`AudioChunk`] for low-latency streaming playback.
    pub fn enqueue_chunk(&self, chunk: &AudioChunk) {
        self.enqueue_samples(chunk.samples.clone(), chunk.sample_rate);
    }

    /// Sets playback volume multiplier (`1.0` is unity gain).
    pub fn set_volume(&self, volume: f32) {
        self.player.set_volume(volume);
    }

    /// Pauses audio playback.
    pub fn pause(&self) {
        self.player.pause();
    }

    /// Resumes paused audio playback.
    pub fn play(&self) {
        self.player.play();
    }

    /// Stops playback and clears the queue.
    pub fn stop(&self) {
        self.player.stop();
    }

    /// Returns `true` when no audio buffers remain in the playback queue.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.player.empty()
    }

    /// Blocks the current thread until all queued audio finishes playing.
    pub fn sleep_until_end(&self) {
        self.player.sleep_until_end();
    }
}
