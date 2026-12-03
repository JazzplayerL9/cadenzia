//! Cross-platform OS speaker playback backed by `rodio` (`playback` feature, MIT / Apache-2.0).
//!
//! Supports Windows (WASAPI), macOS (`CoreAudio`), and Linux (ALSA / `PulseAudio` / `PipeWire`).
//! [`AudioPlayer`] keeps the OS stream handle (`MixerDeviceSink`) on the creating thread while
//! sharing `Arc<Player>` and a generation counter with background workers so [`PlaybackHandle::stop`]
//! and [`LivePlayback::stop`] immediately clear queued audio and invalidate any in-flight chunks
//! for zero-lag barge-in.
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use cadenzia::{TtsEngine, VoiceParams};
//!
//! # fn play_live(engine: Arc<TtsEngine>) -> cadenzia::Result<()> {
//! let live = engine.live_playback(VoiceParams::conversational())?;
//! live.push_text("Speaking live through default speakers. ")?;
//! live.push_text("Finishing smoothly.")?;
//! live.finish()?; // Or call `live.stop()` at any time for instant barge-in
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::num::NonZero;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rodio::buffer::SamplesBuffer;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player};

use crate::audio::{AudioBuffer, AudioChunk};
use crate::engine::{LiveStreamWriter, StreamCancelHandle};
use crate::error::{CadenziaError, Result};

/// Streaming audio output player for playing synthesized PCM directly through the system speakers.
pub struct AudioPlayer {
    sink: MixerDeviceSink,
    player: Arc<Player>,
    generation: Arc<AtomicU64>,
}

impl fmt::Debug for AudioPlayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioPlayer")
            .field("empty", &self.is_empty())
            .field("queued_len", &self.queued_len())
            .field("paused", &self.is_paused())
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
        let player = Arc::new(Player::connect_new(sink.mixer()));
        Ok(Self {
            sink,
            player,
            generation: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Enqueues mono `f32` PCM samples at `sample_rate` Hz for sequential playback.
    pub fn enqueue_samples(&self, samples: Vec<f32>, sample_rate: u32) {
        enqueue_on_player(&self.player, samples, sample_rate);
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

    /// Returns the current playback volume multiplier.
    #[must_use]
    pub fn volume(&self) -> f32 {
        self.player.volume()
    }

    /// Pauses audio playback.
    pub fn pause(&self) {
        self.player.pause();
    }

    /// Resumes paused audio playback.
    pub fn play(&self) {
        self.player.play();
    }

    /// Returns `true` when playback is currently paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.player.is_paused()
    }

    /// Stops playback, clears the queue, and invalidates any in-flight async streams.
    pub fn stop(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.player.stop();
    }

    /// Skips the currently playing audio chunk, advancing immediately to the next queued chunk.
    pub fn skip_one(&self) {
        self.player.skip_one();
    }

    /// Returns the number of chunks currently queued in the playback mixer.
    #[must_use]
    pub fn queued_len(&self) -> usize {
        self.player.len()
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

    pub(crate) fn shared_player(&self) -> Arc<Player> {
        Arc::clone(&self.player)
    }

    pub(crate) fn generation_handle(&self) -> (Arc<AtomicU64>, u64) {
        let current = self.generation.load(Ordering::SeqCst);
        (Arc::clone(&self.generation), current)
    }

    pub(crate) fn into_parts(self) -> (MixerDeviceSink, Arc<Player>, Arc<AtomicU64>) {
        (self.sink, self.player, self.generation)
    }
}

pub(crate) fn enqueue_on_player(player: &Player, samples: Vec<f32>, sample_rate: u32) {
    if samples.is_empty() {
        return;
    }
    let Some(rate) = NonZero::new(sample_rate) else {
        return;
    };
    let source = SamplesBuffer::new(NonZero::<u16>::MIN, rate, samples);
    player.append(source);
}

/// Non-blocking handle for controlling an active background speech playback task.
///
/// Dropping a handle created by [`TtsEngine::speak_async`](crate::TtsEngine::speak_async)
/// cancels synthesis and stops audio playback cleanly. Dropping a handle created by
/// [`TtsEngine::speak_to_async`](crate::TtsEngine::speak_to_async) cancels remaining
/// synthesis while leaving the shared [`AudioPlayer`] usable for new utterances.
pub struct PlaybackHandle {
    owned_sink: Option<MixerDeviceSink>,
    player: Arc<Player>,
    generation: Arc<AtomicU64>,
    cancel: StreamCancelHandle,
    synth_done: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<Result<()>>>,
}

impl fmt::Debug for PlaybackHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlaybackHandle")
            .field("finished", &self.is_finished())
            .field("paused", &self.is_paused())
            .field("cancelled", &self.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl PlaybackHandle {
    pub(crate) const fn new(
        owned_sink: Option<MixerDeviceSink>,
        player: Arc<Player>,
        generation: Arc<AtomicU64>,
        cancel: StreamCancelHandle,
        synth_done: Arc<AtomicBool>,
        join: std::thread::JoinHandle<Result<()>>,
    ) -> Self {
        Self {
            owned_sink,
            player,
            generation,
            cancel,
            synth_done,
            join: Some(join),
        }
    }

    /// Pauses audio playback.
    pub fn pause(&self) {
        self.player.pause();
    }

    /// Resumes paused audio playback.
    pub fn resume(&self) {
        self.player.play();
    }

    /// Returns `true` when playback is currently paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.player.is_paused()
    }

    /// Sets playback volume multiplier (`1.0` is unity gain).
    pub fn set_volume(&self, volume: f32) {
        self.player.set_volume(volume);
    }

    /// Returns the current playback volume multiplier.
    #[must_use]
    pub fn volume(&self) -> f32 {
        self.player.volume()
    }

    /// Immediately cancels remaining synthesis and clears queued audio for barge-in.
    pub fn stop(&self) {
        self.cancel.cancel();
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.player.stop();
    }

    /// Returns `true` once synthesis has finished and all queued audio has played out.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.synth_done.load(Ordering::Acquire) && self.player.empty()
    }

    /// Blocks until synthesis completes and all queued audio finishes playing.
    ///
    /// # Errors
    ///
    /// Returns any synthesis error produced on the background worker thread, or
    /// [`CadenziaError::Audio`] if the worker thread panicked.
    pub fn wait(mut self) -> Result<()> {
        let join_res = if let Some(handle) = self.join.take() {
            handle.join().map_err(|_panic_payload| {
                CadenziaError::Audio("playback synthesis thread panicked".into())
            })?
        } else {
            Ok(())
        };
        if !self.cancel.is_cancelled() && join_res.is_ok() {
            self.player.sleep_until_end();
        }
        join_res
    }
}

impl Drop for PlaybackHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
        if self.owned_sink.is_some() {
            self.generation.fetch_add(1, Ordering::SeqCst);
            self.player.stop();
        }
    }
}

/// Interactive live speaker-playback session supporting incremental text pushing
/// (`push_text` / `flush` / `finish`) and instant barge-in cancellation (`stop`).
pub struct LivePlayback {
    owned_sink: Option<MixerDeviceSink>,
    player: Arc<Player>,
    generation: Arc<AtomicU64>,
    writer: LiveStreamWriter,
    synth_done: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<Result<()>>>,
}

impl fmt::Debug for LivePlayback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LivePlayback")
            .field("finished", &self.is_finished())
            .field("paused", &self.is_paused())
            .field("cancelled", &self.writer.cancel_handle().is_cancelled())
            .finish_non_exhaustive()
    }
}

impl LivePlayback {
    pub(crate) const fn new(
        owned_sink: Option<MixerDeviceSink>,
        player: Arc<Player>,
        generation: Arc<AtomicU64>,
        writer: LiveStreamWriter,
        synth_done: Arc<AtomicBool>,
        join: std::thread::JoinHandle<Result<()>>,
    ) -> Self {
        Self {
            owned_sink,
            player,
            generation,
            writer,
            synth_done,
            join: Some(join),
        }
    }

    /// Pushes a streamed text fragment (such as an LLM token delta) into the playback session.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Inference`] if playback was stopped or finished.
    pub fn push_text(&self, fragment: &str) -> Result<()> {
        self.writer.push_text(fragment)
    }

    /// Forces any partially buffered text to be synthesized and queued for playback immediately.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Inference`] if playback was stopped or finished.
    pub fn flush(&self) -> Result<()> {
        self.writer.flush()
    }

    /// Pauses audio playback.
    pub fn pause(&self) {
        self.player.pause();
    }

    /// Resumes paused audio playback.
    pub fn resume(&self) {
        self.player.play();
    }

    /// Returns `true` when playback is currently paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.player.is_paused()
    }

    /// Sets playback volume multiplier (`1.0` is unity gain).
    pub fn set_volume(&self, volume: f32) {
        self.player.set_volume(volume);
    }

    /// Returns the current playback volume multiplier.
    #[must_use]
    pub fn volume(&self) -> f32 {
        self.player.volume()
    }

    /// Immediately cancels remaining synthesis and clears queued audio for barge-in.
    pub fn stop(&self) {
        self.writer.cancel();
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.player.stop();
    }

    /// Returns `true` once all buffered input has synthesized and finished playing out.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.synth_done.load(Ordering::Acquire) && self.player.empty()
    }

    /// Closes the input stream, synthesizes any trailing text, and blocks until all audio
    /// finishes playing.
    ///
    /// # Errors
    ///
    /// Returns any synthesis error produced by the worker thread, or [`CadenziaError::Audio`]
    /// if the worker thread panicked.
    pub fn finish(mut self) -> Result<()> {
        self.writer.close_input();
        let join_res = if let Some(handle) = self.join.take() {
            handle.join().map_err(|_panic_payload| {
                CadenziaError::Audio("live playback thread panicked".into())
            })?
        } else {
            Ok(())
        };
        if !self.writer.cancel_handle().is_cancelled() && join_res.is_ok() {
            self.player.sleep_until_end();
        }
        join_res
    }
}

impl Drop for LivePlayback {
    fn drop(&mut self) {
        self.writer.cancel();
        if self.owned_sink.is_some() {
            self.generation.fetch_add(1, Ordering::SeqCst);
            self.player.stop();
        }
    }
}
