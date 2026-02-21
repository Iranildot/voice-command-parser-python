"""
Complete example demonstrating AudioRecorder and CommandParser integration.

This example shows a voice command system that:
1. Records audio from the microphone
2. Transcribes it using Whisper
3. Parses the transcribed text into movement commands
4. Displays the results
"""

import json
import logging
from pathlib import Path

from audio_processor import AudioProcessor
from command_parser import CommandParser, CommandParseError, OllamaConnectionError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class VoiceCommandSystem:
    """
    Complete voice command system that integrates speech-to-text and command parsing.

    This system orchestrates the workflow:
    1. Record audio from user voice command
    2. Transcribe audio to text using Whisper
    3. Parse text into structured movement commands
    4. Execute or display the parsed commands
    """

    def __init__(
        self,
        audio_output_dir: str = "./assets/audio",
        whisper_model: str = "small",
        ollama_url: str = "http://localhost:11434/api/chat",
        ollama_model: str = "llama3:latest",
    ) -> None:
        """
        Initialize the voice command system.

        Args:
            audio_output_dir: Directory to save recorded audio files.
            whisper_model: Whisper model size ("tiny", "small", "medium", "large").
            ollama_url: URL of Ollama API endpoint.
            ollama_model: Name of language model in Ollama.
        """
        self.audio_output_dir = Path(audio_output_dir)
        self.whisper_model = whisper_model

        # Initialize components
        self.processor = AudioProcessor(
            output_filepath=str(self.audio_output_dir / "command_audio.wav")
        )
        self.parser = CommandParser(
            ollama_url=ollama_url,
            model_name=ollama_model,
        )

        self.last_transcription = None
        self.last_commands = None

    def record_voice_command(self, duration_seconds: float = 5.0) -> str:
        """
        Record a voice command from the microphone.

        Args:
            duration_seconds: Duration to record in seconds.

        Returns:
            Path to the recorded audio file.

        Raises:
            RuntimeError: If recording fails.
        """
        try:
            logger.info(f"Starting recording for {duration_seconds} seconds...")
            self.processor.start()

            # Simulate recording duration with input
            input(f"🎤 Speak your command (press Enter after {duration_seconds}s)...\n")

            self.processor.stop()
            logger.info(f"Recording saved to {self.processor.output_filepath}")

            return str(self.processor.output_filepath)

        except Exception as e:
            logger.error(f"Recording failed: {e}")
            raise RuntimeError(f"Failed to record audio: {e}")

    def transcribe_audio(self) -> str:
        """
        Transcribe the last recorded audio to text.

        Args:
            None (uses internal audio file)

        Returns:
            Transcribed text.

        Raises:
            RuntimeError: If transcription fails.
        """
        try:
            logger.info("Starting transcription...")
            transcription_result = []
            transcription_error = []

            def on_transcription_complete(text: str, error: Exception) -> None:
                if error:
                    transcription_error.append(error)
                    logger.error(f"Transcription error: {error}")
                else:
                    transcription_result.append(text)
                    logger.info(f"Transcription complete: {text}")

            self.processor.transcribe_async(
                model_size=self.whisper_model,
                device="cpu",
                language="pt",
                on_complete=on_transcription_complete,
            )

            # Wait for async operation
            import time

            timeout = 120
            elapsed = 0
            while not transcription_result and not transcription_error and elapsed < timeout:
                time.sleep(0.5)
                elapsed += 0.5

            if transcription_error:
                raise transcription_error[0]

            if not transcription_result:
                raise RuntimeError("Transcription timed out")

            self.last_transcription = transcription_result[0]
            return self.last_transcription

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise RuntimeError(f"Failed to transcribe audio: {e}")

    def parse_commands(self, text: str = None) -> list[dict]:
        """
        Parse natural language text into movement commands.

        Args:
            text: Text to parse. If None, uses last transcription.

        Returns:
            List of parsed movement commands.

        Raises:
            CommandParseError: If parsing fails.
            OllamaConnectionError: If connection to Ollama fails.
        """
        if text is None:
            if self.last_transcription is None:
                raise ValueError("No text to parse. Transcribe audio first or provide text.")
            text = self.last_transcription

        try:
            logger.info(f"Parsing commands from: '{text}'")
            commands = self.parser.parse(text)
            self.last_commands = commands
            logger.info(f"Parsed {len(commands)} movement commands")
            return commands

        except (CommandParseError, OllamaConnectionError) as e:
            logger.error(f"Command parsing failed: {e}")
            raise

    def execute_command_workflow(self) -> dict:
        """
        Execute the complete voice command workflow.

        Returns:
            Dictionary containing transcription and parsed commands.
        """
        try:
            # Step 1: Record
            logger.info("=" * 60)
            logger.info("STEP 1: Recording Audio")
            logger.info("=" * 60)
            audio_file = self.record_voice_command(duration_seconds=5.0)

            # Step 2: Transcribe
            logger.info("\n" + "=" * 60)
            logger.info("STEP 2: Transcribing Audio")
            logger.info("=" * 60)
            transcription = self.transcribe_audio()

            # Step 3: Parse
            logger.info("\n" + "=" * 60)
            logger.info("STEP 3: Parsing Commands")
            logger.info("=" * 60)
            commands = self.parse_commands(transcription)

            # Display results
            result = {
                "audio_file": audio_file,
                "transcription": transcription,
                "commands": commands,
            }

            return result

        except Exception as e:
            logger.error(f"Workflow failed: {e}")
            raise

    def display_results(self, result: dict) -> None:
        """
        Display the results of the voice command workflow in a formatted way.

        Args:
            result: Dictionary containing workflow results.
        """
        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)

        print(f"\n📁 Audio File: {result['audio_file']}")
        print(f"\n📝 Transcription:\n   \"{result['transcription']}\"")
        print(f"\n🎮 Parsed Commands:")
        print(f"   {json.dumps(result['commands'], indent=2)}")
        print("\n" + "=" * 60)


def example_direct_parsing() -> None:
    """
    Example: Parse pre-recorded text directly without recording.

    This is useful for testing the parsing system without microphone.
    """
    logger.info("\n" + "=" * 60)
    logger.info("EXAMPLE 1: Direct Text Parsing")
    logger.info("=" * 60)

    parser = CommandParser()

    # Test cases
    test_cases = [
        "suba cinco passos",
        "vire para a direita três vezes",
        "desça dois e vire à esquerda",
        "pra cima dez, depois pra direita cinco",
        "um para norte, dois para oeste",
    ]

    for test_text in test_cases:
        try:
            logger.info(f"\nInput: '{test_text}'")
            commands = parser.parse(test_text)
            logger.info(f"Output: {json.dumps(commands, indent=2)}")
            print(f"  Input:  {test_text}")
            print(f"  Output: {commands}\n")
        except Exception as e:
            logger.error(f"Failed to parse: {e}")


def example_async_parsing() -> None:
    """
    Example: Asynchronous parsing using callbacks.

    Useful when you don't want to block while waiting for results.
    """
    logger.info("\n" + "=" * 60)
    logger.info("EXAMPLE 2: Asynchronous Parsing")
    logger.info("=" * 60)

    parser = CommandParser()
    results = []

    def on_parse_complete(commands, error):
        if error:
            logger.error(f"Parse error: {error}")
            results.append(None)
        else:
            logger.info(f"Async parse complete: {commands}")
            results.append(commands)

    # Start async parse
    user_input = "suba dez passos, vire à direita"
    logger.info(f"Starting async parse: '{user_input}'")

    thread = parser.parse_async(user_input, on_parse_complete)

    # Wait for result
    import time

    timeout = 30
    elapsed = 0
    while not results and elapsed < timeout:
        time.sleep(0.5)
        elapsed += 0.5

    if results[0]:
        print(f"\nAsync Result: {json.dumps(results[0], indent=2)}")
    else:
        print("\nAsync parsing failed or timed out")


def example_voice_workflow() -> None:
    """
    Example: Complete voice command workflow.

    This demonstrates the full pipeline: record → transcribe → parse.
    Requires microphone and Ollama running.
    """
    logger.info("\n" + "=" * 60)
    logger.info("EXAMPLE 3: Complete Voice Workflow")
    logger.info("=" * 60)

    try:
        system = VoiceCommandSystem()
        result = system.execute_command_workflow()
        system.display_results(result)

    except RuntimeError as e:
        logger.error(f"Workflow error: {e}")
    except KeyboardInterrupt:
        logger.info("Workflow cancelled by user")


def main() -> None:
    """Main entry point for running examples."""
    print("\n" + "=" * 60)
    print("VOICE COMMAND SYSTEM - EXAMPLES")
    print("=" * 60)

    while True:
        print("\nChoose an example to run:")
        print("1. Direct Text Parsing (no microphone needed)")
        print("2. Asynchronous Parsing (no microphone needed)")
        print("3. Complete Voice Workflow (requires microphone + Ollama)")
        print("0. Exit")

        choice = input("\nEnter your choice (0-3): ").strip()

        if choice == "1":
            example_direct_parsing()
        elif choice == "2":
            example_async_parsing()
        elif choice == "3":
            example_voice_workflow()
        elif choice == "0":
            logger.info("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
