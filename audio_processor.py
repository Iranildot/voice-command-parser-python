"""Audio recording and transcription module using Whisper."""

import logging
import queue
import threading
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from scipy.io.wavfile import write

logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Audio processor for recording and transcribing voice commands.

    This class provides functionality to record audio from the system's default input device
    and transcribe it asynchronously using the Faster Whisper model.

    Attributes:
        DEFAULT_SAMPLE_RATE (int): Default audio sample rate in Hz.
        DEFAULT_CHANNELS (int): Default number of audio channels.
    """

    DEFAULT_SAMPLE_RATE = 44100
    DEFAULT_CHANNELS = 1

    def __init__(
        self,
        output_filepath: str = "./assets/audio/audio.wav",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        num_channels: int = DEFAULT_CHANNELS,
    ) -> None:
        """
        Initialize the AudioRecorder.

        Args:
            output_filepath: Path to save the audio file. Defaults to "./assets/audio/audio.wav".
            sample_rate: Sample rate in Hz. Defaults to 44100 Hz.
            num_channels: Number of audio channels. Defaults to 1 (mono).

        Raises:
            ValueError: If sample_rate or num_channels are invalid.
        """
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        if num_channels <= 0:
            raise ValueError("Number of channels must be positive")

        self.output_filepath = Path(output_filepath)
        self.sample_rate = sample_rate
        self.num_channels = num_channels

        self._input_stream: Optional[sd.InputStream] = None
        self._is_recording = False
        self._audio_frames: list[np.ndarray] = []
        self._buffer_lock = Lock()

    def _on_audio_received(self, audio_data: np.ndarray, frame_count: int, time_info, status) -> None:
        """
        Callback function for audio stream processing.

        Args:
            audio_data: Audio input data.
            frame_count: Number of frames.
            time_info: Time information.
            status: Status information from the stream.
        """
        if status:
            logger.warning(f"Audio stream status: {status}")

        if self._is_recording:
            with self._buffer_lock:
                self._audio_frames.append(audio_data.copy())

    def start(self) -> None:
        """
        Start recording audio from the input device.

        If already recording, this method does nothing.
        """
        if self._is_recording:
            logger.debug("Recording already in progress")
            return

        self._audio_frames = []
        self._is_recording = True

        self._input_stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.num_channels,
            callback=self._on_audio_received,
        )
        self._input_stream.start()
        logger.info(f"Recording started at {self.sample_rate} Hz")

    def stop(self) -> None:
        """
        Stop recording and save the audio to file.

        If not recording, this method does nothing. Creates parent directories
        if they don't exist.
        """
        if not self._is_recording:
            logger.debug("No recording in progress")
            return

        self._is_recording = False

        if self._input_stream:
            self._input_stream.stop()
            self._input_stream.close()
            self._input_stream = None

        with self._buffer_lock:
            if not self._audio_frames:
                logger.warning("No audio data to save")
                return

            audio_data = np.concatenate(self._audio_frames, axis=0)

        # Ensure parent directory exists
        self.output_filepath.parent.mkdir(parents=True, exist_ok=True)

        write(self.output_filepath, self.sample_rate, audio_data)
        logger.info(f"Audio saved to {self.output_filepath}")

    def is_recording(self) -> bool:
        """
        Check if the recorder is currently recording.

        Returns:
            True if recording, False otherwise.
        """
        return self._is_recording

    def transcribe_async(
        self,
        model_size: str = "small",
        device: str = "cpu",
        language: str = "pt",
        on_complete: Optional[Callable[[Optional[str], Optional[Exception]], None]] = None,
    ) -> None:
        """
        Transcribe the audio file asynchronously using Faster Whisper.

        Args:
            model_size: Size of the Whisper model. Defaults to "small".
            device: Device to run the model on ("cpu" or "cuda"). Defaults to "cpu".
            language: Language code for transcription. Defaults to "pt" (Portuguese).
            on_complete: Optional callback function that receives (text, error).
                        Will be called with (text, None) on success or (None, error) on failure.

        Raises:
            FileNotFoundError: If the audio file does not exist.
        """
        if not self.output_filepath.exists():
            raise FileNotFoundError(f"Audio file not found: {self.output_filepath}")

        def _transcription_worker() -> None:
            try:
                logger.info(f"Loading Whisper model ({model_size}) on {device}")
                model = WhisperModel(model_size, device=device)

                logger.info(f"Transcribing audio with language: {language}")
                segments, info = model.transcribe(str(self.output_filepath), language=language)
                transcribed_text = " ".join(seg.text for seg in segments)

                logger.info("Transcription completed successfully")
                if on_complete:
                    on_complete(transcribed_text, None)

            except FileNotFoundError as e:
                logger.error(f"Audio file not found: {e}")
                if on_complete:
                    on_complete(None, e)
            except Exception as e:
                logger.error(f"Transcription error: {e}")
                if on_complete:
                    on_complete(None, e)

        thread = threading.Thread(
            target=_transcription_worker,
            daemon=True,
            name="WhisperTranscriber"
        )
        thread.start()
