"""Built-in event handlers for simple console output."""

from __future__ import annotations

import asyncio
import pathlib
from typing import TYPE_CHECKING

from pydantic_ai import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
)
from pydantic_ai.messages import (
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolReturnPart,
)

from llmling_agent.agent.events import (
    FileEditProgressEvent,
    ProcessExitEvent,
    ProcessStartEvent,
    RunErrorEvent,
    StreamCompleteEvent,
    ToolCallStartEvent,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai import AgentStreamEvent, RunContext

    from llmling_agent.agent.events import (
        RichAgentStreamEvent,
    )
    from llmling_agent.common_types import BuiltinEventHandlerType, IndividualEventHandler


async def simple_print_handler(ctx: RunContext, event: AgentStreamEvent) -> None:
    """Simple event handler that prints text and basic tool information.

    Focus: Core text output and minimal tool notifications.
    Prints:
    - Text content (streaming)
    - Tool calls (name only)
    - Errors
    """
    match event:
        case (
            PartStartEvent(part=TextPart(content=delta))
            | PartDeltaEvent(delta=TextPartDelta(content_delta=delta))
        ):
            print(delta, end="", flush=True)

        case FunctionToolCallEvent(part=ToolCallPart(tool_name=tool_name)):
            print(f"\n🔧 {tool_name}", flush=True)

        case FunctionToolResultEvent(result=ToolReturnPart()):
            pass  # Silent completion

        case RunErrorEvent(message=message):
            print(f"\n❌ Error: {message}", flush=True)

        case StreamCompleteEvent():
            print()  # Final newline


# Module-level state for TTS handler
_tts_state: dict[str, object] = {
    "buffer": [],
    "initialized": False,
    "model": None,
    "processor": None,
    "prefilled_outputs": None,
}


async def tts_handler(ctx: RunContext, event: RichAgentStreamEvent) -> None:
    """Text-to-speech event handler using VibeVoice for audio output.

    Focus: Audio output of text content.
    Speaks:
    - Text content (accumulated and spoken on completion)
    - Errors
    """
    match event:
        case (
            PartStartEvent(part=TextPart(content=delta))
            | PartDeltaEvent(delta=TextPartDelta(content_delta=delta))
        ):
            _tts_state["buffer"].append(delta)  # type: ignore[union-attr]

        case RunErrorEvent(message=message):
            print(f"\n❌ Error: {message}", flush=True)

        case StreamCompleteEvent():
            # Speak accumulated text
            buffer = _tts_state["buffer"]
            full_text = "".join(buffer)  # type: ignore[arg-type]
            buffer.clear()  # type: ignore[union-attr]

            if full_text.strip():
                await _speak_text(full_text)


async def _speak_text(text: str) -> None:
    """Speak text using VibeVoice TTS."""
    try:
        import copy
        import tempfile

        import torch
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (
            VibeVoiceStreamingForConditionalGenerationInference,
        )
        from vibevoice.processor.vibevoice_streaming_processor import (
            VibeVoiceStreamingProcessor,
        )

        # Lazy initialization of TTS model
        if not _tts_state["initialized"]:
            model_path = "microsoft/VibeVoice-Realtime-0.5B"
            _tts_state["processor"] = VibeVoiceStreamingProcessor.from_pretrained(model_path)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            load_dtype = torch.bfloat16 if device == "cuda" else torch.float32
            attn_impl = "flash_attention_2" if device == "cuda" else "sdpa"

            try:
                _tts_state["model"] = (
                    VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                        model_path,
                        torch_dtype=load_dtype,
                        device_map=device,
                        attn_implementation=attn_impl,
                    )
                )
            except Exception:  # noqa: BLE001
                # Fallback to SDPA if flash_attention_2 fails
                _tts_state["model"] = (
                    VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                        model_path,
                        torch_dtype=load_dtype,
                        device_map=device,
                        attn_implementation="sdpa",
                    )
                )

            _tts_state["model"].eval()  # type: ignore[union-attr]
            _tts_state["model"].set_ddpm_inference_steps(num_steps=5)  # type: ignore[union-attr]

            # Load voice preset once during initialization
            voices_dir = pathlib.Path(__file__).parent / ".." / ".." / "voices" / "streaming_model"
            voice_file = None
            if pathlib.Path(voices_dir).exists():
                pt_files = [p for p in voices_dir.iterdir() if p.suffix == ".pt"]
                if pt_files:
                    voice_file = voices_dir / pt_files[0]

            if voice_file and pathlib.Path(voice_file).exists():
                model = _tts_state["model"]
                device = next(model.parameters()).device  # type: ignore[union-attr]
                _tts_state["prefilled_outputs"] = torch.load(
                    voice_file, map_location=device, weights_only=False
                )

            _tts_state["initialized"] = True

        # Generate and play audio
        processor = _tts_state["processor"]
        model = _tts_state["model"]
        prefilled_outputs = _tts_state["prefilled_outputs"]

        inputs = processor.process_input_with_cached_prompt(  # type: ignore[union-attr]
            text=text.strip(),
            cached_prompt=prefilled_outputs,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )

        device = next(model.parameters()).device  # type: ignore[union-attr]
        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to(device)

        outputs = model.generate(  # type: ignore[union-attr]
            **inputs,
            max_new_tokens=None,
            cfg_scale=1.5,
            tokenizer=processor.tokenizer,  # type: ignore[union-attr]
            generation_config={"do_sample": False},
            verbose=False,
            all_prefilled_outputs=copy.deepcopy(prefilled_outputs) if prefilled_outputs else None,
        )

        if outputs.speech_outputs and outputs.speech_outputs[0] is not None:
            # Save to temp file and play
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_path = f.name

            processor.save_audio(outputs.speech_outputs[0], output_path=temp_path)  # type: ignore[union-attr]

            # Play audio using system command
            await _play_audio(temp_path)

            # Clean up temp file
            pathlib.Path(temp_path).unlink()

    except ImportError:
        print(f"\n🔊 [TTS unavailable - install vibevoice]: {text[:100]}...", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"\n🔊 [TTS error: {e}]: {text[:100]}...", flush=True)


async def _play_audio(path: str) -> None:
    """Play audio file using system audio player."""
    import shutil
    import subprocess
    import sys

    if sys.platform == "darwin":
        cmd = ["afplay", path]
    elif sys.platform == "win32":
        # Use PowerShell on Windows
        cmd = ["powershell", "-c", f"(New-Object Media.SoundPlayer '{path}').PlaySync()"]
    else:
        # Linux - try common players
        for player in ["aplay", "paplay", "ffplay"]:
            if shutil.which(player):
                cmd = [player, "-q", path] if player == "ffplay" else [player, path]
                break
        else:
            print(f"No audio player found, saved to: {path}")
            return

    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    await proc.wait()


async def detailed_print_handler(ctx: RunContext, event: RichAgentStreamEvent) -> None:
    """Detailed event handler with rich tool execution information.

    Focus: Comprehensive execution visibility.
    Prints:
    - Text content (streaming)
    - Thinking content
    - Tool calls with inputs
    - Tool results
    - Process execution
    - File operations
    - Errors
    """
    match event:
        case (
            PartStartEvent(part=TextPart(content=delta))
            | PartDeltaEvent(delta=TextPartDelta(content_delta=delta))
        ):
            print(delta, end="", flush=True)

        case (
            PartStartEvent(part=ThinkingPart(content=delta))
            | PartDeltaEvent(delta=ThinkingPartDelta(content_delta=delta))
        ):
            if delta:
                print(f"\n💭 {delta}", end="", flush=True)

        case ToolCallStartEvent(tool_name=tool_name, title=title, tool_call_id=call_id):
            print(f"\n🔧 {tool_name}: {title} (#{call_id[:8]})", flush=True)

        case FunctionToolCallEvent(part=ToolCallPart(tool_name=tool_name, args=args)):
            args_str = str(args)
            if len(args_str) > 100:  # noqa: PLR2004
                args_str = args_str[:97] + "..."
            print(f"  📝 Input: {args_str}", flush=True)

        case FunctionToolResultEvent(result=ToolReturnPart(content=content, tool_name=tool_name)):
            result_str = str(content)
            if len(result_str) > 150:  # noqa: PLR2004
                result_str = result_str[:147] + "..."
            print(f"  ✅ {tool_name}: {result_str}", flush=True)

        case ProcessStartEvent(process_id=pid, command=command, success=success):
            if success:
                print(f"  🖥️  Started process: {command} (PID: {pid})", flush=True)
            else:
                print(f"  ❌ Failed to start: {command}", flush=True)

        case ProcessExitEvent(process_id=pid, exit_code=code, success=success):
            status = "✅" if success else "❌"
            print(f"  {status} Process {pid} exited: code {code}", flush=True)

        case FileEditProgressEvent(path=path, status=status):
            emoji = {"in_progress": "✏️", "completed": "✅", "failed": "❌"}.get(status, "📝")
            print(f"  {emoji} {status}: {path}", flush=True)

        case RunErrorEvent(message=message, code=code):
            error_info = f" [{code}]" if code else ""
            print(f"\n❌ Error{error_info}: {message}", flush=True)

        case StreamCompleteEvent():
            print()  # Final newline


def resolve_event_handlers(
    event_handlers: Sequence[IndividualEventHandler | BuiltinEventHandlerType] | None,
) -> list[IndividualEventHandler]:
    """Resolve event handlers, converting builtin handler names to actual handlers."""
    if not event_handlers:
        return []
    builtin_map = {
        "simple": simple_print_handler,
        "detailed": detailed_print_handler,
        "tts": tts_handler,
    }
    return [builtin_map[h] if isinstance(h, str) else h for h in event_handlers]
