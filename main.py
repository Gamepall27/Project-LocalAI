import argparse
import ast
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sqlite3
import sys
import tempfile
import threading
from urllib.parse import urlparse
import wave
import webbrowser

import numpy as np
import pyttsx3
import requests
import sounddevice as sd
from faster_whisper import WhisperModel


OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_LLM_MODEL = "qwen2.5-coder:7b"
DEFAULT_STT_MODEL = "medium"
SAMPLE_RATE = 16000
CONFIG_PATH = "config.json"
WORKSPACE_ROOT = Path(__file__).resolve().parent
MEMORY_TOPIC_RULES = {
    "Gesundheit": {
        "ernaehrung": [
            "ernaehrung",
            "essen",
            "nahrung",
            "lebensmittel",
            "kalorien",
            "protein",
            "vitamin",
            "zucker",
            "diat",
            "diaet",
            "abnehmen",
            "zunehmen",
        ],
        "schlaf": [
            "schlaf",
            "muedigkeit",
            "muedigkeit",
            "einschlafen",
            "durchschlafen",
            "bett",
        ],
        "fitness": [
            "training",
            "sport",
            "fitness",
            "krafttraining",
            "ausdauer",
            "laufen",
            "gym",
        ],
    },
    "Arbeit": {
        "projekte": [
            "projekt",
            "arbeit",
            "job",
            "meeting",
            "kunde",
            "deadline",
            "aufgabe",
        ],
        "lernen": [
            "lernen",
            "studium",
            "kurs",
            "pruefung",
            "prufung",
            "wissen",
        ],
    },
    "Beziehungen": {
        "familie": [
            "familie",
            "mutter",
            "vater",
            "eltern",
            "bruder",
            "schwester",
            "kind",
        ],
        "freunde": [
            "freund",
            "freunde",
            "kollege",
            "kollegin",
            "beziehung",
            "partner",
        ],
    },
    "Freizeit": {
        "hobbys": [
            "hobby",
            "spielen",
            "gaming",
            "musik",
            "film",
            "lesen",
            "kochen",
            "reisen",
        ]
    },
}
DEFAULT_CONFIG = {
    "wakeword": {
        "enabled": False,
        "phrase": "hey local ai",
        "chunk_duration_seconds": 3.5,
        "similarity_threshold": 0.72,
        "context_max_entries": 8,
        "audio_queue_max_chunks": 48,
        "transcript_queue_max_entries": 64,
    },
    "memory": {
        "enabled": True,
        "base_dir": "data/memory",
        "retrieval_limit": 6,
        "classification_min_confidence": 0.55,
    },
    "stt": {
        "model": DEFAULT_STT_MODEL,
        "language": "de",
        "beam_size": 5,
        "best_of": 5,
        "temperature": 0.0,
        "vad_filter": True,
        "min_silence_duration_ms": 500,
        "speech_pad_ms": 250,
        "condition_on_previous_text": False,
        "initial_prompt": (
            "Dies ist ein deutsches Gespraech. Es kann um Technik, Alltag, "
            "Gesundheit, Ernaehrung, Arbeit oder persoenliche Themen gehen."
        ),
        "voice_activity_threshold": 0.008,
        "utterance_silence_seconds": 1.8,
        "pre_speech_pad_seconds": 0.3,
        "min_speech_duration_seconds": 0.35,
        "max_utterance_seconds": 20.0,
    },
    "tools": {
        "enabled": True,
        "max_steps": 4,
        "allowed_roots": ["."],
        "browser_allowed_schemes": ["http", "https"],
        "write_create_directories": True,
        "max_read_chars": 20000,
        "max_write_chars": 50000,
        "max_directory_entries": 200,
        "allow_all_programs": False,
        "allowed_programs": [
            "notepad.exe",
            "explorer.exe",
            "code.exe",
            "python.exe",
        ],
    },
}


@dataclass
class TranscriptEvent:
    text: str
    created_at: float


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    output: str


def copy_default_config() -> dict:
    return {
        "wakeword": DEFAULT_CONFIG["wakeword"].copy(),
        "memory": DEFAULT_CONFIG["memory"].copy(),
        "stt": DEFAULT_CONFIG["stt"].copy(),
        "tools": DEFAULT_CONFIG["tools"].copy(),
    }


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        return copy_default_config()

    try:
        with open(config_path, "r", encoding="utf-8") as config_file:
            raw_config = json.load(config_file)
    except OSError as exc:
        raise RuntimeError(f"Config-Datei konnte nicht gelesen werden: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Config-Datei ist ungueltig: {exc}") from exc

    if not isinstance(raw_config, dict):
        raise RuntimeError("Config-Datei muss ein JSON-Objekt enthalten.")

    wakeword_raw = raw_config.get("wakeword", {})
    memory_raw = raw_config.get("memory", {})
    stt_raw = raw_config.get("stt", {})
    tools_raw = raw_config.get("tools", {})

    if not isinstance(wakeword_raw, dict):
        raise RuntimeError("'wakeword' muss ein JSON-Objekt sein.")
    if not isinstance(memory_raw, dict):
        raise RuntimeError("'memory' muss ein JSON-Objekt sein.")
    if not isinstance(stt_raw, dict):
        raise RuntimeError("'stt' muss ein JSON-Objekt sein.")
    if not isinstance(tools_raw, dict):
        raise RuntimeError("'tools' muss ein JSON-Objekt sein.")

    phrase = str(
        wakeword_raw.get("phrase", DEFAULT_CONFIG["wakeword"]["phrase"])
    ).strip()
    enabled = bool(
        wakeword_raw.get("enabled", DEFAULT_CONFIG["wakeword"]["enabled"])
    )

    try:
        chunk_duration_seconds = float(
            wakeword_raw.get(
                "chunk_duration_seconds",
                DEFAULT_CONFIG["wakeword"]["chunk_duration_seconds"],
            )
        )
        similarity_threshold = float(
            wakeword_raw.get(
                "similarity_threshold",
                DEFAULT_CONFIG["wakeword"]["similarity_threshold"],
            )
        )
        context_max_entries = int(
            wakeword_raw.get(
                "context_max_entries",
                DEFAULT_CONFIG["wakeword"]["context_max_entries"],
            )
        )
        audio_queue_max_chunks = int(
            wakeword_raw.get(
                "audio_queue_max_chunks",
                DEFAULT_CONFIG["wakeword"]["audio_queue_max_chunks"],
            )
        )
        transcript_queue_max_entries = int(
            wakeword_raw.get(
                "transcript_queue_max_entries",
                DEFAULT_CONFIG["wakeword"]["transcript_queue_max_entries"],
            )
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Wakeword-Config enthaelt einen ungueltigen Zahlwert.") from exc

    memory_enabled = bool(memory_raw.get("enabled", DEFAULT_CONFIG["memory"]["enabled"]))
    memory_base_dir = str(
        memory_raw.get("base_dir", DEFAULT_CONFIG["memory"]["base_dir"])
    ).strip()
    try:
        memory_retrieval_limit = int(
            memory_raw.get(
                "retrieval_limit", DEFAULT_CONFIG["memory"]["retrieval_limit"]
            )
        )
        memory_classification_min_confidence = float(
            memory_raw.get(
                "classification_min_confidence",
                DEFAULT_CONFIG["memory"]["classification_min_confidence"],
            )
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Memory-Config enthaelt einen ungueltigen Zahlwert.") from exc

    if enabled and not phrase:
        raise RuntimeError("Wakeword ist aktiviert, aber 'wakeword.phrase' ist leer.")
    if chunk_duration_seconds <= 0:
        raise RuntimeError("'wakeword.chunk_duration_seconds' muss groesser als 0 sein.")
    if not 0 <= similarity_threshold <= 1:
        raise RuntimeError("'wakeword.similarity_threshold' muss zwischen 0 und 1 liegen.")
    if context_max_entries <= 0:
        raise RuntimeError("'wakeword.context_max_entries' muss groesser als 0 sein.")
    if audio_queue_max_chunks <= 0:
        raise RuntimeError("'wakeword.audio_queue_max_chunks' muss groesser als 0 sein.")
    if transcript_queue_max_entries <= 0:
        raise RuntimeError(
            "'wakeword.transcript_queue_max_entries' muss groesser als 0 sein."
        )
    if memory_enabled and not memory_base_dir:
        raise RuntimeError("'memory.base_dir' darf nicht leer sein.")
    if memory_retrieval_limit <= 0:
        raise RuntimeError("'memory.retrieval_limit' muss groesser als 0 sein.")
    if not 0 <= memory_classification_min_confidence <= 1:
        raise RuntimeError(
            "'memory.classification_min_confidence' muss zwischen 0 und 1 liegen."
        )

    stt_model = str(stt_raw.get("model", DEFAULT_CONFIG["stt"]["model"])).strip()
    stt_language = stt_raw.get("language", DEFAULT_CONFIG["stt"]["language"])
    if stt_language is not None:
        stt_language = str(stt_language).strip() or None

    try:
        stt_beam_size = int(stt_raw.get("beam_size", DEFAULT_CONFIG["stt"]["beam_size"]))
        stt_best_of = int(stt_raw.get("best_of", DEFAULT_CONFIG["stt"]["best_of"]))
        stt_temperature = float(
            stt_raw.get("temperature", DEFAULT_CONFIG["stt"]["temperature"])
        )
        stt_vad_filter = bool(
            stt_raw.get("vad_filter", DEFAULT_CONFIG["stt"]["vad_filter"])
        )
        stt_min_silence_duration_ms = int(
            stt_raw.get(
                "min_silence_duration_ms",
                DEFAULT_CONFIG["stt"]["min_silence_duration_ms"],
            )
        )
        stt_speech_pad_ms = int(
            stt_raw.get("speech_pad_ms", DEFAULT_CONFIG["stt"]["speech_pad_ms"])
        )
        stt_condition_on_previous_text = bool(
            stt_raw.get(
                "condition_on_previous_text",
                DEFAULT_CONFIG["stt"]["condition_on_previous_text"],
            )
        )
        stt_voice_activity_threshold = float(
            stt_raw.get(
                "voice_activity_threshold",
                DEFAULT_CONFIG["stt"]["voice_activity_threshold"],
            )
        )
        stt_utterance_silence_seconds = float(
            stt_raw.get(
                "utterance_silence_seconds",
                DEFAULT_CONFIG["stt"]["utterance_silence_seconds"],
            )
        )
        stt_pre_speech_pad_seconds = float(
            stt_raw.get(
                "pre_speech_pad_seconds",
                DEFAULT_CONFIG["stt"]["pre_speech_pad_seconds"],
            )
        )
        stt_min_speech_duration_seconds = float(
            stt_raw.get(
                "min_speech_duration_seconds",
                DEFAULT_CONFIG["stt"]["min_speech_duration_seconds"],
            )
        )
        stt_max_utterance_seconds = float(
            stt_raw.get(
                "max_utterance_seconds",
                DEFAULT_CONFIG["stt"]["max_utterance_seconds"],
            )
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError("STT-Config enthaelt einen ungueltigen Zahlwert.") from exc

    stt_initial_prompt = str(
        stt_raw.get("initial_prompt", DEFAULT_CONFIG["stt"]["initial_prompt"])
    ).strip()

    tools_enabled = bool(tools_raw.get("enabled", DEFAULT_CONFIG["tools"]["enabled"]))
    try:
        tools_max_steps = int(
            tools_raw.get("max_steps", DEFAULT_CONFIG["tools"]["max_steps"])
        )
        tools_max_read_chars = int(
            tools_raw.get(
                "max_read_chars", DEFAULT_CONFIG["tools"]["max_read_chars"]
            )
        )
        tools_max_write_chars = int(
            tools_raw.get(
                "max_write_chars", DEFAULT_CONFIG["tools"]["max_write_chars"]
            )
        )
        tools_max_directory_entries = int(
            tools_raw.get(
                "max_directory_entries",
                DEFAULT_CONFIG["tools"]["max_directory_entries"],
            )
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Tools-Config enthaelt einen ungueltigen Zahlwert.") from exc

    allowed_roots_raw = tools_raw.get(
        "allowed_roots", DEFAULT_CONFIG["tools"]["allowed_roots"]
    )
    browser_allowed_schemes_raw = tools_raw.get(
        "browser_allowed_schemes",
        DEFAULT_CONFIG["tools"]["browser_allowed_schemes"],
    )
    allowed_programs_raw = tools_raw.get(
        "allowed_programs", DEFAULT_CONFIG["tools"]["allowed_programs"]
    )
    allow_all_programs = bool(
        tools_raw.get(
            "allow_all_programs",
            DEFAULT_CONFIG["tools"]["allow_all_programs"],
        )
    )
    write_create_directories = bool(
        tools_raw.get(
            "write_create_directories",
            DEFAULT_CONFIG["tools"]["write_create_directories"],
        )
    )

    if not isinstance(allowed_roots_raw, list) or not all(
        isinstance(item, str) for item in allowed_roots_raw
    ):
        raise RuntimeError("'tools.allowed_roots' muss eine Liste von Strings sein.")
    if not isinstance(browser_allowed_schemes_raw, list) or not all(
        isinstance(item, str) for item in browser_allowed_schemes_raw
    ):
        raise RuntimeError(
            "'tools.browser_allowed_schemes' muss eine Liste von Strings sein."
        )
    if not isinstance(allowed_programs_raw, list) or not all(
        isinstance(item, str) for item in allowed_programs_raw
    ):
        raise RuntimeError("'tools.allowed_programs' muss eine Liste von Strings sein.")

    if not stt_model:
        raise RuntimeError("'stt.model' darf nicht leer sein.")
    if stt_beam_size <= 0:
        raise RuntimeError("'stt.beam_size' muss groesser als 0 sein.")
    if stt_best_of <= 0:
        raise RuntimeError("'stt.best_of' muss groesser als 0 sein.")
    if stt_min_silence_duration_ms < 0:
        raise RuntimeError("'stt.min_silence_duration_ms' darf nicht negativ sein.")
    if stt_speech_pad_ms < 0:
        raise RuntimeError("'stt.speech_pad_ms' darf nicht negativ sein.")
    if stt_voice_activity_threshold <= 0:
        raise RuntimeError("'stt.voice_activity_threshold' muss groesser als 0 sein.")
    if stt_utterance_silence_seconds <= 0:
        raise RuntimeError("'stt.utterance_silence_seconds' muss groesser als 0 sein.")
    if stt_pre_speech_pad_seconds < 0:
        raise RuntimeError("'stt.pre_speech_pad_seconds' darf nicht negativ sein.")
    if stt_min_speech_duration_seconds <= 0:
        raise RuntimeError(
            "'stt.min_speech_duration_seconds' muss groesser als 0 sein."
        )
    if stt_max_utterance_seconds <= 0:
        raise RuntimeError("'stt.max_utterance_seconds' muss groesser als 0 sein.")
    if tools_max_steps <= 0:
        raise RuntimeError("'tools.max_steps' muss groesser als 0 sein.")
    if tools_max_read_chars <= 0:
        raise RuntimeError("'tools.max_read_chars' muss groesser als 0 sein.")
    if tools_max_write_chars <= 0:
        raise RuntimeError("'tools.max_write_chars' muss groesser als 0 sein.")
    if tools_max_directory_entries <= 0:
        raise RuntimeError(
            "'tools.max_directory_entries' muss groesser als 0 sein."
        )

    allowed_roots = [item.strip() for item in allowed_roots_raw if item.strip()]
    browser_allowed_schemes = [
        item.strip().lower() for item in browser_allowed_schemes_raw if item.strip()
    ]
    allowed_programs = [
        item.strip().lower() for item in allowed_programs_raw if item.strip()
    ]

    if tools_enabled and not allowed_roots:
        raise RuntimeError(
            "Bei aktivierten Tools darf 'tools.allowed_roots' nicht leer sein."
        )
    if tools_enabled and not browser_allowed_schemes:
        raise RuntimeError(
            "Bei aktivierten Tools darf 'tools.browser_allowed_schemes' nicht leer sein."
        )
    if tools_enabled and not allow_all_programs and not allowed_programs:
        raise RuntimeError(
            "Bei aktivierten Tools darf 'tools.allowed_programs' nicht leer sein."
        )

    return {
        "wakeword": {
            "enabled": enabled,
            "phrase": phrase,
            "chunk_duration_seconds": chunk_duration_seconds,
            "similarity_threshold": similarity_threshold,
            "context_max_entries": context_max_entries,
            "audio_queue_max_chunks": audio_queue_max_chunks,
            "transcript_queue_max_entries": transcript_queue_max_entries,
        },
        "memory": {
            "enabled": memory_enabled,
            "base_dir": memory_base_dir,
            "retrieval_limit": memory_retrieval_limit,
            "classification_min_confidence": memory_classification_min_confidence,
        },
        "stt": {
            "model": stt_model,
            "language": stt_language,
            "beam_size": stt_beam_size,
            "best_of": stt_best_of,
            "temperature": stt_temperature,
            "vad_filter": stt_vad_filter,
            "min_silence_duration_ms": stt_min_silence_duration_ms,
            "speech_pad_ms": stt_speech_pad_ms,
            "condition_on_previous_text": stt_condition_on_previous_text,
            "initial_prompt": stt_initial_prompt,
            "voice_activity_threshold": stt_voice_activity_threshold,
            "utterance_silence_seconds": stt_utterance_silence_seconds,
            "pre_speech_pad_seconds": stt_pre_speech_pad_seconds,
            "min_speech_duration_seconds": stt_min_speech_duration_seconds,
            "max_utterance_seconds": stt_max_utterance_seconds,
        },
        "tools": {
            "enabled": tools_enabled,
            "max_steps": tools_max_steps,
            "allowed_roots": allowed_roots,
            "browser_allowed_schemes": browser_allowed_schemes,
            "write_create_directories": write_create_directories,
            "max_read_chars": tools_max_read_chars,
            "max_write_chars": tools_max_write_chars,
            "max_directory_entries": tools_max_directory_entries,
            "allow_all_programs": allow_all_programs,
            "allowed_programs": allowed_programs,
        },
    }


def create_tts_engine() -> pyttsx3.Engine | None:
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 185)
        return engine
    except Exception as exc:
        print(f"TTS deaktiviert: {exc}")
        return None


def speak_text(tts_engine: pyttsx3.Engine | None, text: str) -> None:
    if tts_engine is None or not text:
        return

    try:
        tts_engine.say(text)
        tts_engine.runAndWait()
    except Exception as exc:
        print(f"TTS-Fehler: {exc}")


def ask_ollama(prompt: str, model: str, response_format: str | None = None) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if response_format is not None:
        payload["format"] = response_format

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Keine Verbindung zu Ollama. Pruefe, ob Ollama gestartet ist."
        ) from None
    except requests.exceptions.Timeout:
        raise RuntimeError("Die Anfrage an Ollama hat zu lange gedauert.") from None
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Fehler bei der Anfrage an Ollama: {exc}") from None

    data = response.json()
    answer = data.get("response", "").strip()

    if not answer:
        raise RuntimeError("Ollama hat keine gueltige Antwort geliefert.")

    return answer


def build_allowed_roots(tool_config: dict) -> list[Path]:
    allowed_paths: list[Path] = []
    for root_entry in tool_config["allowed_roots"]:
        candidate_path = Path(root_entry)
        if not candidate_path.is_absolute():
            candidate_path = (WORKSPACE_ROOT / candidate_path).resolve()
        else:
            candidate_path = candidate_path.resolve()
        allowed_paths.append(candidate_path)
    return allowed_paths


def is_relative_to_path(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def resolve_safe_path(raw_path: str, allowed_roots: list[Path]) -> Path:
    candidate_path = Path(raw_path)
    if not candidate_path.is_absolute():
        candidate_path = (WORKSPACE_ROOT / candidate_path).resolve()
    else:
        candidate_path = candidate_path.resolve()

    for allowed_root in allowed_roots:
        if is_relative_to_path(candidate_path, allowed_root):
            return candidate_path

    raise RuntimeError(
        "Pfad liegt ausserhalb der erlaubten Bereiche."
    )


def build_tool_instruction_block(tool_config: dict) -> str:
    if not tool_config["enabled"]:
        return "Tools sind deaktiviert."

    roots_text = ", ".join(tool_config["allowed_roots"])
    programs_text = (
        "alle Programme"
        if tool_config["allow_all_programs"]
        else ", ".join(tool_config["allowed_programs"])
    )
    schemes_text = ", ".join(tool_config["browser_allowed_schemes"])
    return (
        "Du kannst bei Bedarf sichere lokale Tools verwenden. "
        "Wenn du ein Tool brauchst, antworte ausschliesslich als JSON-Objekt "
        "mit den Feldern action, tool, arguments, reasoning.\n"
        "Wenn du kein Tool brauchst, antworte ausschliesslich als JSON-Objekt "
        "mit den Feldern action='final', answer, reasoning.\n"
        "Erlaubte Tools:\n"
        "- browser_open: arguments {\"url\": \"https://...\"}\n"
        "- file_read: arguments {\"path\": \"relativer/oder/absoluter/pfad\"}\n"
        "- file_write: arguments {\"path\": \"...\", \"content\": \"...\", \"append\": false}\n"
        "- list_directory: arguments {\"path\": \".\"}\n"
        "- start_program: arguments {\"program\": \"notepad.exe\", \"args\": [\"datei.txt\"], \"cwd\": \".\"}\n"
        f"Erlaubte Wurzelpfade: {roots_text}\n"
        f"Erlaubte URL-Schemata: {schemes_text}\n"
        f"Erlaubte Programme: {programs_text}\n"
        f"Datei-Leselimit: {tool_config['max_read_chars']} Zeichen\n"
        f"Datei-Schreiblimit: {tool_config['max_write_chars']} Zeichen\n"
        f"Ordnerlisten-Limit: {tool_config['max_directory_entries']} Eintraege\n"
        "Nutze niemals andere Tools oder Freitext ausserhalb des JSON."
    )


def execute_browser_open(arguments: dict, tool_config: dict) -> ToolResult:
    url = str(arguments.get("url", "")).strip()
    if not url:
        raise RuntimeError("browser_open benoetigt 'url'.")

    parsed_url = urlparse(url)
    if parsed_url.scheme.lower() not in tool_config["browser_allowed_schemes"]:
        raise RuntimeError("URL-Schema ist nicht erlaubt.")

    if not webbrowser.open(url):
        raise RuntimeError("Browser konnte nicht geoeffnet werden.")

    return ToolResult("browser_open", True, f"Browser geoeffnet: {url}")


def execute_file_read(arguments: dict, tool_config: dict) -> ToolResult:
    path = str(arguments.get("path", "")).strip()
    if not path:
        raise RuntimeError("file_read benoetigt 'path'.")

    safe_path = resolve_safe_path(path, build_allowed_roots(tool_config))
    if not safe_path.exists():
        raise RuntimeError("Datei existiert nicht.")
    if not safe_path.is_file():
        raise RuntimeError("Pfad ist keine Datei.")

    try:
        content = safe_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = safe_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RuntimeError(f"Datei konnte nicht gelesen werden: {exc}") from exc

    if len(content) > tool_config["max_read_chars"]:
        content = content[: tool_config["max_read_chars"]] + "\n...[gekuerzt]"

    return ToolResult(
        "file_read",
        True,
        f"Datei: {safe_path}\nInhalt:\n{content}",
    )


def execute_file_write(arguments: dict, tool_config: dict) -> ToolResult:
    path = str(arguments.get("path", "")).strip()
    if not path:
        raise RuntimeError("file_write benoetigt 'path'.")

    content = str(arguments.get("content", ""))
    if len(content) > tool_config["max_write_chars"]:
        raise RuntimeError("Inhalt ueberschreitet das erlaubte Schreiblimit.")
    append = bool(arguments.get("append", False))
    safe_path = resolve_safe_path(path, build_allowed_roots(tool_config))

    if tool_config["write_create_directories"]:
        safe_path.parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if append else "w"
    try:
        with open(safe_path, mode, encoding="utf-8") as file_handle:
            file_handle.write(content)
    except OSError as exc:
        raise RuntimeError(f"Datei konnte nicht geschrieben werden: {exc}") from exc

    action_text = "angehaengt" if append else "geschrieben"
    return ToolResult("file_write", True, f"Datei {action_text}: {safe_path}")


def execute_list_directory(arguments: dict, tool_config: dict) -> ToolResult:
    path = str(arguments.get("path", ".")).strip() or "."
    safe_path = resolve_safe_path(path, build_allowed_roots(tool_config))
    if not safe_path.exists():
        raise RuntimeError("Ordner existiert nicht.")
    if not safe_path.is_dir():
        raise RuntimeError("Pfad ist kein Ordner.")

    entries = []
    try:
        for index, child in enumerate(
            sorted(safe_path.iterdir(), key=lambda item: item.name.lower())
        ):
            if index >= tool_config["max_directory_entries"]:
                entries.append("...[gekuerzt]")
                break
            entry_type = "DIR" if child.is_dir() else "FILE"
            entries.append(f"{entry_type} {child.name}")
    except OSError as exc:
        raise RuntimeError(f"Ordner konnte nicht gelesen werden: {exc}") from exc

    output = "\n".join(entries) if entries else "(leer)"
    return ToolResult(
        "list_directory",
        True,
        f"Ordner: {safe_path}\nEintraege:\n{output}",
    )


def execute_start_program(arguments: dict, tool_config: dict) -> ToolResult:
    program = str(arguments.get("program", "")).strip()
    if not program:
        raise RuntimeError("start_program benoetigt 'program'.")

    normalized_program = Path(program).name.lower()
    if (
        not tool_config["allow_all_programs"]
        and normalized_program not in tool_config["allowed_programs"]
    ):
        raise RuntimeError("Programm ist nicht erlaubt.")

    args = arguments.get("args", [])
    if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
        raise RuntimeError("'args' muss eine Liste von Strings sein.")

    cwd_raw = str(arguments.get("cwd", ".")).strip() or "."
    cwd_path = resolve_safe_path(cwd_raw, build_allowed_roots(tool_config))
    if not cwd_path.is_dir():
        raise RuntimeError("Arbeitsverzeichnis ist kein Ordner.")

    command = [program, *args]
    try:
        if os.name == "nt":
            argument_text = subprocess.list2cmdline(args)
            os.startfile(
                program,
                arguments=argument_text or None,
                cwd=str(cwd_path),
            )
        else:
            resolved_program = shutil.which(program) or program
            subprocess.Popen([resolved_program, *args], cwd=str(cwd_path))
    except OSError as exc:
        raise RuntimeError(f"Programm konnte nicht gestartet werden: {exc}") from exc

    return ToolResult(
        "start_program",
        True,
        f"Programm gestartet: {' '.join(command)} (cwd={cwd_path})",
    )


def execute_tool_call(tool_name: str, arguments: dict, tool_config: dict) -> ToolResult:
    if not tool_config["enabled"]:
        raise RuntimeError("Tools sind deaktiviert.")
    if not isinstance(arguments, dict):
        raise RuntimeError("Tool-Argumente muessen ein JSON-Objekt sein.")

    handlers = {
        "browser_open": execute_browser_open,
        "file_read": execute_file_read,
        "file_write": execute_file_write,
        "list_directory": execute_list_directory,
        "start_program": execute_start_program,
    }
    handler = handlers.get(tool_name)
    if handler is None:
        raise RuntimeError(f"Unbekanntes Tool: {tool_name}")
    return handler(arguments, tool_config)


def request_tool_decision(
    llm_model: str,
    tool_config: dict,
    user_input: str,
    prompt: str,
    tool_history: list[str],
) -> dict:
    instructions = build_tool_instruction_block(tool_config)
    history_text = "\n".join(tool_history) if tool_history else "Noch keine Tool-Aufrufe."
    decision_prompt = (
        f"{instructions}\n\n"
        f"Nutzeranfrage:\n{user_input}\n\n"
        f"Assistenten-Kontext:\n{prompt}\n\n"
        f"Bisherige Tool-Historie:\n{history_text}\n"
    )
    raw_response = ask_ollama(decision_prompt, llm_model, response_format="json")
    parsed = extract_json_object(raw_response)
    if parsed is not None:
        return normalize_tool_decision(parsed, raw_response)

    extracted_tool_call = extract_tool_call_from_text(raw_response)
    if extracted_tool_call is not None:
        return extracted_tool_call

    return {
        "action": "final",
        "answer": raw_response.strip(),
        "reasoning": "Freitext-Fallback ohne strukturiertes JSON.",
    }


def run_assistant_with_tools(
    user_input: str,
    prompt: str,
    llm_model: str,
    tool_config: dict,
) -> str:
    if not tool_config["enabled"]:
        return ask_ollama(prompt, llm_model)

    tool_history: list[str] = []

    for _ in range(tool_config["max_steps"]):
        decision = request_tool_decision(
            llm_model=llm_model,
            tool_config=tool_config,
            user_input=user_input,
            prompt=prompt,
            tool_history=tool_history,
        )

        action = str(decision.get("action", "")).strip().lower()
        if action == "final":
            answer = str(decision.get("answer", "")).strip()
            if not answer:
                raise RuntimeError("Ollama hat keine finale Antwort geliefert.")
            return answer

        if action != "tool":
            raise RuntimeError("Ollama hat eine ungueltige Tool-Aktion geliefert.")

        tool_name = str(decision.get("tool", "")).strip()
        arguments = decision.get("arguments", {})
        reasoning = str(decision.get("reasoning", "")).strip()

        try:
            tool_result = execute_tool_call(tool_name, arguments, tool_config)
            result_text = tool_result.output
        except RuntimeError as exc:
            result_text = f"Fehler bei {tool_name}: {exc}"

        tool_history.append(
            f"Tool: {tool_name}\nBegruendung: {reasoning}\nErgebnis:\n{result_text}"
        )

    raise RuntimeError("Maximale Anzahl an Tool-Schritten erreicht.")


def create_whisper_model(
    model_name: str, device: str, compute_type: str
) -> WhisperModel:
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def warm_up_whisper_model(
    whisper_model: WhisperModel,
    sample_rate: int,
    language: str | None,
    stt_config: dict,
) -> None:
    silence_audio = np.zeros((sample_rate, 1), dtype="int16")
    transcribe_audio(
        whisper_model=whisper_model,
        audio=silence_audio,
        sample_rate=sample_rate,
        language=language,
        stt_config=stt_config,
        allow_empty=True,
    )


def load_whisper_model(
    model_name: str,
    sample_rate: int,
    language: str | None,
    stt_config: dict,
) -> tuple[WhisperModel, str]:
    try:
        print("Lade faster-whisper auf GPU ...")
        whisper_model = create_whisper_model(
            model_name, device="cuda", compute_type="float16"
        )
        try:
            warm_up_whisper_model(
                whisper_model=whisper_model,
                sample_rate=sample_rate,
                language=language,
                stt_config=stt_config,
            )
        except RuntimeError as exc:
            if is_gpu_runtime_error(exc):
                print(
                    "GPU-Fehler in faster-whisper erkannt. "
                    "Wechsel automatisch auf CPU ..."
                )
                return load_whisper_model_cpu(
                    model_name=model_name,
                    sample_rate=sample_rate,
                    language=language,
                    stt_config=stt_config,
                )
            raise

        return whisper_model, "cuda"
    except Exception:
        print("GPU nicht verfuegbar. Wechsel auf CPU ...")
        try:
            return load_whisper_model_cpu(
                model_name=model_name,
                sample_rate=sample_rate,
                language=language,
                stt_config=stt_config,
            )
        except Exception as exc:
            raise RuntimeError(
                "Whisper-Modell konnte nicht geladen werden. "
                "Pruefe die Installation von faster-whisper."
            ) from exc


def load_whisper_model_cpu(
    model_name: str,
    sample_rate: int,
    language: str | None,
    stt_config: dict,
) -> tuple[WhisperModel, str]:
    print("Lade faster-whisper auf CPU ...")
    try:
        whisper_model = create_whisper_model(
            model_name, device="cpu", compute_type="int8"
        )
        warm_up_whisper_model(
            whisper_model=whisper_model,
            sample_rate=sample_rate,
            language=language,
            stt_config=stt_config,
        )
        return whisper_model, "cpu"
    except Exception as exc:
        raise RuntimeError("CPU-Fallback fuer Whisper konnte nicht geladen werden.") from exc


def is_gpu_runtime_error(exc: Exception) -> bool:
    error_text = str(exc).lower()
    gpu_markers = (
        "cublas",
        "cudnn",
        "cuda",
        "cublas64_12.dll",
        "cudnn64",
    )
    return any(marker in error_text for marker in gpu_markers)


def record_audio_until_enter(
    sample_rate: int, start_prompt: str | None = "Druecke Enter, um die Aufnahme zu starten."
) -> np.ndarray:
    frames = []

    def callback(indata, frame_count, time_info, status):
        del frame_count, time_info
        if status:
            print(f"Audio-Hinweis: {status}")
        frames.append(indata.copy())

    if start_prompt is not None:
        input(start_prompt)
    print("Aufnahme laeuft. Sprich jetzt ins Mikrofon.")

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            callback=callback,
        ):
            input("Druecke Enter, um die Aufnahme zu stoppen.")
    except sd.PortAudioError as exc:
        raise RuntimeError(
            "Mikrofon konnte nicht geoeffnet werden. "
            "Pruefe dein Eingabegeraet in Windows."
        ) from exc

    if not frames:
        raise RuntimeError("Es wurde kein Audio aufgenommen.")

    return np.concatenate(frames, axis=0)


def save_wav_file(audio: np.ndarray, sample_rate: int) -> str:
    file_descriptor, file_path = tempfile.mkstemp(suffix=".wav")
    os.close(file_descriptor)

    with wave.open(file_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio.tobytes())

    return file_path


def transcribe_audio(
    whisper_model: WhisperModel,
    audio: np.ndarray,
    sample_rate: int,
    language: str | None,
    stt_config: dict,
    allow_empty: bool = False,
) -> str:
    audio_path = save_wav_file(audio, sample_rate)

    try:
        try:
            segments, info = whisper_model.transcribe(
                audio_path,
                language=language,
                beam_size=stt_config["beam_size"],
                best_of=stt_config["best_of"],
                temperature=stt_config["temperature"],
                vad_filter=stt_config["vad_filter"],
                vad_parameters={
                    "min_silence_duration_ms": stt_config["min_silence_duration_ms"],
                    "speech_pad_ms": stt_config["speech_pad_ms"],
                },
                condition_on_previous_text=stt_config[
                    "condition_on_previous_text"
                ],
                initial_prompt=stt_config["initial_prompt"] or None,
            )
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

    if not transcript and allow_empty:
        return ""

    if not transcript:
        language_text = info.language if info else "unbekannt"
        raise RuntimeError(f"Kein Text erkannt. Erkannte Sprache: {language_text}.")

    return transcript


def transcribe_with_fallback(
    whisper_model: WhisperModel,
    whisper_device: str,
    whisper_model_name: str,
    audio: np.ndarray,
    sample_rate: int,
    language: str | None,
    stt_config: dict,
    allow_empty: bool = False,
) -> tuple[str, WhisperModel, str]:
    try:
        transcript = transcribe_audio(
            whisper_model=whisper_model,
            audio=audio,
            sample_rate=sample_rate,
            language=language,
            stt_config=stt_config,
            allow_empty=allow_empty,
        )
        return transcript, whisper_model, whisper_device
    except RuntimeError as exc:
        if whisper_device != "cuda" or not is_gpu_runtime_error(exc):
            raise

        print(
            "\nGPU-Fehler in faster-whisper erkannt. "
            "Wechsel automatisch auf CPU und versuche es erneut ..."
        )
        whisper_model, whisper_device = load_whisper_model_cpu(
            model_name=whisper_model_name,
            sample_rate=sample_rate,
            language=language,
            stt_config=stt_config,
        )
        transcript = transcribe_audio(
            whisper_model=whisper_model,
            audio=audio,
            sample_rate=sample_rate,
            language=language,
            stt_config=stt_config,
            allow_empty=allow_empty,
        )
        return transcript, whisper_model, whisper_device


def normalize_text(text: str) -> str:
    replacements = str.maketrans(
        {
            "ä": "ae",
            "ö": "oe",
            "ü": "ue",
            "ß": "ss",
        }
    )
    cleaned_text = text.casefold().translate(replacements)
    cleaned_text = re.sub(r"[^\w\s]", " ", cleaned_text)
    return " ".join(cleaned_text.split())


def sanitize_identifier(name: str, fallback: str) -> str:
    normalized_name = normalize_text(name).replace(" ", "_")
    normalized_name = re.sub(r"[^a-z0-9_]", "", normalized_name)
    normalized_name = re.sub(r"_+", "_", normalized_name).strip("_")
    return normalized_name or fallback


def build_memory_taxonomy_text() -> str:
    lines = []
    for domain_name, topics in MEMORY_TOPIC_RULES.items():
        topic_names = ", ".join(sorted(topics))
        lines.append(f"- {domain_name}: {topic_names}")
    return "\n".join(lines)


def extract_json_object(text: str) -> dict | None:
    stripped_text = text.strip()

    if stripped_text.startswith("```"):
        stripped_text = re.sub(r"^```(?:json)?", "", stripped_text).strip()
        stripped_text = re.sub(r"```$", "", stripped_text).strip()

    try:
        parsed = json.loads(stripped_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped_text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    return parsed if isinstance(parsed, dict) else None


def extract_tool_call_from_text(text: str) -> dict | None:
    tool_names = (
        "browser_open",
        "file_read",
        "file_write",
        "list_directory",
        "start_program",
    )

    for tool_name in tool_names:
        if tool_name not in text:
            continue

        arguments: dict = {}
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                parsed_arguments = ast.literal_eval(match.group(0))
            except (SyntaxError, ValueError):
                parsed_arguments = None

            if isinstance(parsed_arguments, dict):
                arguments = parsed_arguments

        return {
            "action": "tool",
            "tool": tool_name,
            "arguments": arguments,
            "reasoning": "Aus Freitextantwort extrahierter Tool-Aufruf.",
        }

    return None


def normalize_tool_decision(decision: dict, raw_response: str = "") -> dict:
    normalized = dict(decision)
    action = str(normalized.get("action", "")).strip().lower()
    tool_name = str(normalized.get("tool", "")).strip()

    known_tools = {
        "browser_open",
        "file_read",
        "file_write",
        "list_directory",
        "start_program",
    }

    if tool_name in known_tools and action in {"", "call", "use"}:
        normalized["action"] = "tool"
        return normalized

    if action in known_tools:
        normalized["tool"] = action
        normalized["action"] = "tool"
        return normalized

    if tool_name in known_tools and action == "tool":
        return normalized

    if action in {"final", "answer"}:
        normalized["action"] = "final"
        if "answer" not in normalized and raw_response.strip():
            normalized["answer"] = raw_response.strip()
        return normalized

    if "answer" in normalized and not tool_name:
        normalized["action"] = "final"
        return normalized

    return normalized


def split_wakeword_text(
    transcript: str, wakeword_phrase: str, similarity_threshold: float
) -> tuple[bool, str]:
    normalized_transcript = normalize_text(transcript)
    normalized_wakeword = normalize_text(wakeword_phrase)
    transcript_tokens = normalized_transcript.split()
    wakeword_tokens = normalized_wakeword.split()

    if not wakeword_tokens:
        return False, ""

    max_start_index = len(transcript_tokens) - len(wakeword_tokens) + 1
    for index in range(max_start_index):
        if transcript_tokens[index : index + len(wakeword_tokens)] == wakeword_tokens:
            remainder = " ".join(transcript_tokens[index + len(wakeword_tokens) :])
            return True, remainder

    best_ratio = 0.0
    best_remainder = ""
    min_window_size = max(1, len(wakeword_tokens) - 1)
    max_window_size = min(len(transcript_tokens), len(wakeword_tokens) + 1)

    for window_size in range(min_window_size, max_window_size + 1):
        max_start_index = len(transcript_tokens) - window_size + 1
        for index in range(max_start_index):
            candidate_tokens = transcript_tokens[index : index + window_size]
            candidate_text = " ".join(candidate_tokens)
            similarity_ratio = SequenceMatcher(
                None, candidate_text, normalized_wakeword
            ).ratio()

            if similarity_ratio > best_ratio:
                best_ratio = similarity_ratio
                best_remainder = " ".join(transcript_tokens[index + window_size :])

    if best_ratio >= similarity_threshold:
        return True, best_remainder

    return False, ""


def topic_matches_for_text(text: str) -> list[tuple[str, str, int]]:
    normalized_text = normalize_text(text)
    tokens = set(normalized_text.split())
    matches: list[tuple[str, str, int]] = []

    for domain_name, topics in MEMORY_TOPIC_RULES.items():
        for topic_name, keywords in topics.items():
            score = 0
            for keyword in keywords:
                normalized_keyword = normalize_text(keyword)
                if " " in normalized_keyword:
                    if normalized_keyword in normalized_text:
                        score += 1
                elif normalized_keyword in tokens:
                    score += 1

            if score > 0:
                matches.append((domain_name, topic_name, score))

    matches.sort(key=lambda item: item[2], reverse=True)
    return matches


def fallback_memory_metadata(text: str) -> dict:
    categories = []
    for domain_name, topic_name, score in topic_matches_for_text(text)[:3]:
        categories.append(
            {
                "domain": domain_name,
                "topic": topic_name,
                "confidence": min(0.99, 0.5 + score * 0.1),
            }
        )

    return {
        "memory_worthy": bool(categories),
        "summary": text.strip(),
        "facts": [text.strip()] if text.strip() else [],
        "categories": categories,
    }


def extract_memory_metadata(
    text: str,
    model: str,
    min_confidence: float,
    context_hint: str = "",
) -> dict:
    normalized_text = normalize_text(text)
    if len(normalized_text.split()) < 3:
        return {
            "memory_worthy": False,
            "summary": text.strip(),
            "facts": [],
            "categories": [],
        }

    taxonomy_text = build_memory_taxonomy_text()
    context_block = context_hint.strip() or "Kein zusaetzlicher Kontext."
    prompt = f"""
Du extrahierst semantische Langzeit-Erinnerungen aus einem Transkript.
Antworte ausschliesslich als JSON-Objekt mit genau diesen Feldern:
- memory_worthy: boolean
- summary: string
- facts: array aus kurzen strings
- categories: array aus Objekten mit domain, topic, confidence

Regeln:
- Nutze fuer `summary` nur explizit Gesagtes, keine Vermutungen.
- Nutze fuer `facts` nur konkrete, wiederverwendbare Fakten ueber die Person, Vorlieben, Gewohnheiten, Plaene oder Probleme.
- Wenn der Text nur Smalltalk, Rauschen oder ohne persoenlichen Mehrwert ist, setze `memory_worthy` auf false.
- `domain` soll ein kurzes deutsches Oberthema sein, zum Beispiel `Gesundheit`.
- `topic` soll ein kurzes deutsches Unterthema im snake_case-Stil sein, zum Beispiel `ernaehrung`.
- Bevorzuge diese vorhandene Taxonomie, wenn sie passt:
{taxonomy_text}
- Wenn nichts passt, darfst du ein neues sinnvolles Oberthema und Unterthema vergeben.
- `confidence` ist eine Zahl zwischen 0 und 1.
- Maximal 3 Kategorien.

Zusaetzlicher Kontext:
{context_block}

Transkript:
{text}
""".strip()

    try:
        raw_response = ask_ollama(prompt, model, response_format="json")
    except RuntimeError:
        return fallback_memory_metadata(text)

    parsed = extract_json_object(raw_response)
    if parsed is None:
        return fallback_memory_metadata(text)

    categories = []
    for item in parsed.get("categories", []):
        if not isinstance(item, dict):
            continue

        domain_name = str(item.get("domain", "")).strip()
        topic_name = str(item.get("topic", "")).strip()

        try:
            confidence = float(item.get("confidence", 0))
        except (TypeError, ValueError):
            continue

        if confidence < min_confidence or not domain_name or not topic_name:
            continue

        categories.append(
            {
                "domain": domain_name,
                "topic": topic_name,
                "confidence": confidence,
            }
        )

    facts = [
        str(item).strip()
        for item in parsed.get("facts", [])
        if str(item).strip()
    ]
    summary = str(parsed.get("summary", "")).strip() or text.strip()
    memory_worthy = bool(parsed.get("memory_worthy", False)) or bool(categories)

    if not categories and memory_worthy:
        fallback = fallback_memory_metadata(text)
        categories = fallback["categories"]

    return {
        "memory_worthy": memory_worthy,
        "summary": summary,
        "facts": facts,
        "categories": categories[:3],
    }


class MemoryStore:
    def __init__(
        self,
        enabled: bool,
        base_dir: str,
        retrieval_limit: int,
        llm_model: str,
        classification_min_confidence: float,
    ):
        self.enabled = enabled
        self.base_dir = Path(base_dir)
        self.retrieval_limit = retrieval_limit
        self.llm_model = llm_model
        self.classification_min_confidence = classification_min_confidence
        self.recent_entries: deque[str] = deque(maxlen=50)

        if self.enabled:
            self.base_dir.mkdir(parents=True, exist_ok=True)

    def _db_path(self, domain_name: str) -> Path:
        return self.base_dir / f"{domain_name}.db"

    def _ensure_table(self, connection: sqlite3.Connection, table_name: str) -> None:
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS "{table_name}" (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                normalized_text TEXT NOT NULL,
                topic_score INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            f"""
            CREATE INDEX IF NOT EXISTS "idx_{table_name}_created_at"
            ON "{table_name}" (created_at DESC)
            """
        )

    def _insert_entry(
        self,
        db_path: Path,
        table_name: str,
        text: str,
        normalized_text: str,
        source: str,
        topic_score: int,
    ) -> None:
        with sqlite3.connect(db_path) as connection:
            self._ensure_table(connection, table_name)
            connection.execute(
                f"""
                INSERT INTO "{table_name}" (
                    created_at,
                    source,
                    text,
                    normalized_text,
                    topic_score
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    source,
                    text,
                    normalized_text,
                    topic_score,
                ),
            )
            connection.commit()

    def _store_general_entry(self, text: str, source: str) -> None:
        self._insert_entry(
            db_path=self._db_path("Allgemein"),
            table_name="konversation",
            text=text,
            normalized_text=normalize_text(text),
            source=source,
            topic_score=0,
        )

    def store_transcript(
        self,
        text: str,
        source: str,
        context_hint: str = "",
    ) -> list[str]:
        if not self.enabled:
            return []

        normalized_text = normalize_text(text)
        if len(normalized_text.split()) < 3:
            return []
        if normalized_text in self.recent_entries:
            return []

        self.recent_entries.append(normalized_text)
        destinations = ["Allgemein.db:konversation"]
        self._store_general_entry(text, source)

        metadata = extract_memory_metadata(
            text=text,
            model=self.llm_model,
            min_confidence=self.classification_min_confidence,
            context_hint=context_hint,
        )

        if not metadata["memory_worthy"]:
            return destinations

        memory_text = metadata["summary"]
        if metadata["facts"]:
            memory_text = f"{metadata['summary']} | Fakten: " + "; ".join(
                metadata["facts"][:4]
            )

        for category in metadata["categories"]:
            domain_name = sanitize_identifier(category["domain"], "allgemein")
            topic_name = sanitize_identifier(category["topic"], "notizen")
            score = int(round(category["confidence"] * 100))
            self._insert_entry(
                db_path=self._db_path(domain_name),
                table_name=topic_name,
                text=memory_text,
                normalized_text=normalize_text(memory_text),
                source=source,
                topic_score=score,
            )
            destinations.append(f"{domain_name}.db:{topic_name}")

        return destinations

    def _fetch_recent_entries(
        self, db_path: Path, table_name: str, limit: int
    ) -> list[tuple[str, str]]:
        if not db_path.exists():
            return []

        with sqlite3.connect(db_path) as connection:
            self._ensure_table(connection, table_name)
            rows = connection.execute(
                f"""
                SELECT created_at, text
                FROM "{table_name}"
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [(row[0], row[1]) for row in rows]

    def retrieve_relevant_memories(
        self, user_input: str, context_hint: str = ""
    ) -> list[str]:
        if not self.enabled:
            return []

        metadata = extract_memory_metadata(
            text=user_input,
            model=self.llm_model,
            min_confidence=self.classification_min_confidence,
            context_hint=context_hint,
        )
        collected: list[tuple[str, str]] = []

        if metadata["categories"]:
            for category in metadata["categories"][:3]:
                domain_name = sanitize_identifier(category["domain"], "allgemein")
                topic_name = sanitize_identifier(category["topic"], "notizen")
                collected.extend(
                    self._fetch_recent_entries(
                        db_path=self._db_path(domain_name),
                        table_name=topic_name,
                        limit=max(2, self.retrieval_limit // 2),
                    )
                )
        else:
            collected.extend(
                self._fetch_recent_entries(
                    db_path=self._db_path("Allgemein"),
                    table_name="konversation",
                    limit=self.retrieval_limit,
                )
            )

        collected.sort(key=lambda item: item[0], reverse=True)
        deduplicated: list[str] = []
        seen_texts: set[str] = set()

        for _created_at, text in collected:
            normalized_text = normalize_text(text)
            if normalized_text in seen_texts:
                continue
            seen_texts.add(normalized_text)
            deduplicated.append(text)
            if len(deduplicated) >= self.retrieval_limit:
                break

        return deduplicated


class ContinuousAudioListener:
    def __init__(
        self,
        sample_rate: int,
        voice_activity_threshold: float,
        utterance_silence_seconds: float,
        pre_speech_pad_seconds: float,
        min_speech_duration_seconds: float,
        max_utterance_seconds: float,
        audio_queue_max_chunks: int,
    ):
        self.sample_rate = sample_rate
        self.voice_activity_threshold = voice_activity_threshold
        self.utterance_silence_frames = max(
            1, int(sample_rate * utterance_silence_seconds)
        )
        self.pre_speech_pad_frames = max(0, int(sample_rate * pre_speech_pad_seconds))
        self.min_speech_frames = max(
            1, int(sample_rate * min_speech_duration_seconds)
        )
        self.max_utterance_frames = max(1, int(sample_rate * max_utterance_seconds))
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=audio_queue_max_chunks
        )
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()
        self._pre_speech_frames: deque[np.ndarray] = deque()
        self._pre_speech_frame_count = 0
        self._current_frames: list[np.ndarray] = []
        self._current_frame_count = 0
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._in_speech = False

    def _put_audio_chunk(self, audio_chunk: np.ndarray) -> None:
        try:
            self.audio_queue.put_nowait(audio_chunk)
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.audio_queue.put_nowait(audio_chunk)
            except queue.Full:
                pass

    def _append_pre_speech_frame(self, frame: np.ndarray) -> None:
        if self.pre_speech_pad_frames == 0:
            return

        self._pre_speech_frames.append(frame)
        self._pre_speech_frame_count += len(frame)

        while (
            self._pre_speech_frames
            and self._pre_speech_frame_count > self.pre_speech_pad_frames
        ):
            removed_frame = self._pre_speech_frames.popleft()
            self._pre_speech_frame_count -= len(removed_frame)

    def _reset_current_utterance(self) -> None:
        self._current_frames = []
        self._current_frame_count = 0
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._in_speech = False

    def _finalize_current_utterance(self) -> None:
        if not self._current_frames:
            self._reset_current_utterance()
            return

        if self._speech_frame_count < self.min_speech_frames:
            self._reset_current_utterance()
            return

        utterance = np.concatenate(self._current_frames, axis=0)
        self._put_audio_chunk(utterance)
        self._reset_current_utterance()

    def _callback(self, indata, frame_count, time_info, status) -> None:
        del frame_count, time_info
        if status:
            print(f"Audio-Hinweis: {status}")

        frame = indata.copy()
        frame_float = frame.astype(np.float32) / 32768.0
        rms_level = float(np.sqrt(np.mean(np.square(frame_float))))
        speech_detected = rms_level >= self.voice_activity_threshold

        with self._lock:
            if not self._in_speech:
                self._append_pre_speech_frame(frame)
                if not speech_detected:
                    return

                self._in_speech = True
                self._current_frames = list(self._pre_speech_frames)
                self._current_frame_count = sum(len(item) for item in self._current_frames)
                if not self._current_frames or self._current_frames[-1] is not frame:
                    self._current_frames.append(frame)
                    self._current_frame_count += len(frame)
                self._speech_frame_count = len(frame)
                self._silence_frame_count = 0
                self._pre_speech_frames.clear()
                self._pre_speech_frame_count = 0
                return

            self._current_frames.append(frame)
            self._current_frame_count += len(frame)

            if speech_detected:
                self._speech_frame_count += len(frame)
                self._silence_frame_count = 0
            else:
                self._silence_frame_count += len(frame)

            if self._current_frame_count >= self.max_utterance_frames:
                self._finalize_current_utterance()
                return

            if self._silence_frame_count >= self.utterance_silence_frames:
                self._finalize_current_utterance()

    def start(self) -> None:
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=max(1, self.sample_rate // 2),
                callback=self._callback,
            )
            self._stream.start()
        except sd.PortAudioError as exc:
            raise RuntimeError(
                "Mikrofon konnte nicht geoeffnet werden. "
                "Pruefe dein Eingabegeraet in Windows."
            ) from exc

    def stop(self) -> None:
        if self._stream is None:
            return

        self._stream.stop()
        self._stream.close()
        self._stream = None


class LiveTranscriptionWorker(threading.Thread):
    def __init__(
        self,
        audio_queue: queue.Queue[np.ndarray],
        transcript_queue: queue.Queue[TranscriptEvent],
        whisper_model: WhisperModel,
        whisper_device: str,
        whisper_model_name: str,
        sample_rate: int,
        language: str | None,
        stt_config: dict,
    ):
        super().__init__(daemon=True)
        self.audio_queue = audio_queue
        self.transcript_queue = transcript_queue
        self.whisper_model = whisper_model
        self.whisper_device = whisper_device
        self.whisper_model_name = whisper_model_name
        self.sample_rate = sample_rate
        self.language = language
        self.stt_config = stt_config
        self.stop_event = threading.Event()

    def _put_transcript(self, transcript: str) -> None:
        event = TranscriptEvent(
            text=transcript,
            created_at=datetime.now(timezone.utc).timestamp(),
        )

        try:
            self.transcript_queue.put_nowait(event)
        except queue.Full:
            try:
                self.transcript_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.transcript_queue.put_nowait(event)
            except queue.Full:
                pass

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                audio = self.audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                transcript, self.whisper_model, self.whisper_device = (
                    transcribe_with_fallback(
                        whisper_model=self.whisper_model,
                        whisper_device=self.whisper_device,
                        whisper_model_name=self.whisper_model_name,
                        audio=audio,
                        sample_rate=self.sample_rate,
                        language=self.language,
                        stt_config=self.stt_config,
                        allow_empty=True,
                    )
                )
            except RuntimeError as exc:
                print(f"\nFehler bei Live-Transkription: {exc}\n")
                continue

            if transcript:
                self._put_transcript(transcript)

    def stop(self) -> None:
        self.stop_event.set()


def build_ollama_prompt(
    user_input: str,
    live_context_entries: list[str],
    stored_memories: list[str],
) -> str:
    sections = []

    if live_context_entries:
        context_text = "\n".join(f"- {entry}" for entry in live_context_entries)
        sections.append(
            "Aktueller Gespraechskontext:\n"
            f"{context_text}"
        )

    if stored_memories:
        memory_text = "\n".join(f"- {entry}" for entry in stored_memories)
        sections.append(
            "Frueher gespeicherte Informationen ueber den Nutzer oder fruehere "
            f"Gespraeche:\n{memory_text}"
        )

    sections.append(f"Aktuelle Frage:\n{user_input}")
    sections.append(
        "Antworte knapp und nutze den Kontext nur, wenn er wirklich relevant ist. "
        "Wenn eine Erinnerung unsicher oder unvollstaendig ist, sage das offen."
    )

    return "\n\n".join(sections)


def handle_live_query(
    user_input: str,
    context_entries: deque[str],
    memory_store: MemoryStore,
    llm_model: str,
    tool_config: dict,
    tts_engine: pyttsx3.Engine | None,
) -> None:
    print(f"\nErkannt: {user_input}\n")

    context_hint = "\n".join(context_entries)
    stored_memories = memory_store.retrieve_relevant_memories(
        user_input,
        context_hint=context_hint,
    )
    prompt = build_ollama_prompt(
        user_input=user_input,
        live_context_entries=list(context_entries),
        stored_memories=stored_memories,
    )

    answer = run_assistant_with_tools(
        user_input=user_input,
        prompt=prompt,
        llm_model=llm_model,
        tool_config=tool_config,
    )
    print(f"\nAssistent: {answer}\n")
    memory_store.store_transcript(
        user_input,
        source="wakeword_query",
        context_hint=context_hint,
    )
    speak_text(tts_engine, answer)


def run_live_microphone_mode(
    whisper_model: WhisperModel,
    whisper_device: str,
    whisper_model_name: str,
    sample_rate: int,
    language: str | None,
    stt_config: dict,
    wakeword_config: dict,
    memory_store: MemoryStore,
    llm_model: str,
    tool_config: dict,
    tts_engine: pyttsx3.Engine | None,
) -> tuple[WhisperModel, str]:
    context_entries: deque[str] = deque(
        maxlen=wakeword_config["context_max_entries"]
    )
    transcript_queue: queue.Queue[TranscriptEvent] = queue.Queue(
        maxsize=wakeword_config["transcript_queue_max_entries"]
    )
    listener = ContinuousAudioListener(
        sample_rate=sample_rate,
        voice_activity_threshold=stt_config["voice_activity_threshold"],
        utterance_silence_seconds=stt_config["utterance_silence_seconds"],
        pre_speech_pad_seconds=stt_config["pre_speech_pad_seconds"],
        min_speech_duration_seconds=stt_config["min_speech_duration_seconds"],
        max_utterance_seconds=stt_config["max_utterance_seconds"],
        audio_queue_max_chunks=wakeword_config["audio_queue_max_chunks"],
    )
    worker = LiveTranscriptionWorker(
        audio_queue=listener.audio_queue,
        transcript_queue=transcript_queue,
        whisper_model=whisper_model,
        whisper_device=whisper_device,
        whisper_model_name=whisper_model_name,
        sample_rate=sample_rate,
        language=language,
        stt_config=stt_config,
    )
    wait_for_follow_up = False

    print("Live-Mikrofonmodus aktiv. Aufnahme und Transkription laufen parallel.")
    print("Der Assistent hoert dauerhaft mit und sammelt Kontext im Hintergrund.")
    print("Transkribiert wird erst, wenn du nach einer Aussage kurz still bist.")
    print("Beende mit Ctrl+C oder sage nach dem Wakeword 'exit'.")

    listener.start()
    worker.start()

    try:
        while True:
            try:
                event = transcript_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            transcript = event.text
            print(f"Gehort: {transcript}")

            if wait_for_follow_up:
                wait_for_follow_up = False
                user_input = transcript
            else:
                wakeword_found, remainder = split_wakeword_text(
                    transcript=transcript,
                    wakeword_phrase=wakeword_config["phrase"],
                    similarity_threshold=wakeword_config["similarity_threshold"],
                )

                if not wakeword_found:
                    context_entries.append(transcript)
                    destinations = memory_store.store_transcript(
                        transcript,
                        source="background",
                        context_hint="\n".join(context_entries),
                    )
                    if destinations:
                        print(f"Kontext gespeichert: {', '.join(destinations)}")
                    continue

                print(f"Wakeword erkannt: {transcript}")
                if not remainder:
                    print("Wakeword erkannt. Bitte stelle jetzt deine Frage.")
                    wait_for_follow_up = True
                    continue
                user_input = remainder

            if user_input.lower() in {"exit", "quit"}:
                print("Live-Mikrofonmodus beendet.\n")
                break

            try:
                handle_live_query(
                    user_input=user_input,
                    context_entries=context_entries,
                    memory_store=memory_store,
                    llm_model=llm_model,
                    tool_config=tool_config,
                    tts_engine=tts_engine,
                )
            except RuntimeError as exc:
                print(f"\nFehler: {exc}\n")
    finally:
        listener.stop()
        worker.stop()
        worker.join(timeout=2)

    return worker.whisper_model, worker.whisper_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lokale Terminal-CLI mit Mikrofon, faster-whisper, Ollama und TTS."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_LLM_MODEL,
        help=f"Ollama-Modellname (Standard: {DEFAULT_LLM_MODEL})",
    )
    parser.add_argument(
        "--whisper-model",
        default=None,
        help="faster-whisper Modellgroesse. Standard: Wert aus config.json oder "
        f"{DEFAULT_STT_MODEL}.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Sprachcode fuer Whisper, z. B. de oder en. Standard: Wert aus config.json.",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Deaktiviert die Sprachausgabe.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tts_engine = None if args.mute else create_tts_engine()

    try:
        config = load_config(CONFIG_PATH)
    except RuntimeError as exc:
        print(f"Fehler: {exc}")
        return 1

    stt_config = config["stt"]
    whisper_model_name = args.whisper_model or stt_config["model"]
    effective_language = args.language if args.language is not None else stt_config["language"]

    memory_store = MemoryStore(
        enabled=config["memory"]["enabled"],
        base_dir=config["memory"]["base_dir"],
        retrieval_limit=config["memory"]["retrieval_limit"],
        llm_model=args.model,
        classification_min_confidence=config["memory"][
            "classification_min_confidence"
        ],
    )

    try:
        whisper_model, whisper_device = load_whisper_model(
            model_name=whisper_model_name,
            sample_rate=SAMPLE_RATE,
            language=effective_language,
            stt_config=stt_config,
        )
    except RuntimeError as exc:
        print(f"Fehler: {exc}")
        return 1

    wakeword_config = config["wakeword"]
    tool_config = config["tools"]
    print("LocalAI Phase 2")
    print(f"Ollama-Modell: {args.model}")
    print(f"Whisper-Modell: {whisper_model_name}")
    print(f"Whisper-Sprache: {effective_language or 'auto'}")
    print(f"Sprachausgabe: {'aus' if args.mute else 'an'}")
    if wakeword_config["enabled"]:
        print(f"Wakeword: an ('{wakeword_config['phrase']}')")
    else:
        print("Wakeword: aus")
    print(
        f"Memory: {'an' if config['memory']['enabled'] else 'aus'} "
        f"({config['memory']['base_dir']})"
    )
    print(f"Tools: {'an' if tool_config['enabled'] else 'aus'}")
    if wakeword_config["enabled"]:
        print("Befehle: 'm' fuer Live-Mikrofon, 't' fuer Text, 'exit' zum Beenden.\n")
    else:
        print("Befehle: 'm' fuer Mikrofon, 't' fuer Text, 'exit' zum Beenden.\n")

    while True:
        try:
            command = input("Modus [m/t/exit]: ").strip().lower()
        except KeyboardInterrupt:
            print("\nBeendet.")
            return 0
        except EOFError:
            print("\nBeendet.")
            return 0

        if command in {"exit", "quit"}:
            print("Beendet.")
            return 0

        if command == "t":
            try:
                user_input = input("Du: ").strip()
            except KeyboardInterrupt:
                print("\nBeendet.")
                return 0
            except EOFError:
                print("\nBeendet.")
                return 0
            if not user_input:
                continue
        elif command == "m":
            try:
                if wakeword_config["enabled"]:
                    whisper_model, whisper_device = run_live_microphone_mode(
                        whisper_model=whisper_model,
                        whisper_device=whisper_device,
                        whisper_model_name=whisper_model_name,
                        sample_rate=SAMPLE_RATE,
                        language=effective_language,
                        stt_config=stt_config,
                        wakeword_config=wakeword_config,
                        memory_store=memory_store,
                        llm_model=args.model,
                        tool_config=tool_config,
                        tts_engine=tts_engine,
                    )
                    continue

                audio = record_audio_until_enter(SAMPLE_RATE)
                print("Transkribiere Audio ...")
                user_input, whisper_model, whisper_device = transcribe_with_fallback(
                    whisper_model=whisper_model,
                    whisper_device=whisper_device,
                    whisper_model_name=whisper_model_name,
                    audio=audio,
                    sample_rate=SAMPLE_RATE,
                    language=effective_language,
                    stt_config=stt_config,
                )
            except RuntimeError as exc:
                print(f"\nFehler: {exc}\n")
                continue
            except KeyboardInterrupt:
                print("\nBeendet.")
                return 0
            except EOFError:
                print("\nBeendet.")
                return 0

            print(f"\nErkannt: {user_input}\n")
        else:
            print("Ungueltige Eingabe.\n")
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Beendet.")
            return 0

        try:
            stored_memories = memory_store.retrieve_relevant_memories(user_input)
            prompt = build_ollama_prompt(
                user_input=user_input,
                live_context_entries=[],
                stored_memories=stored_memories,
            )
            answer = run_assistant_with_tools(
                user_input=user_input,
                prompt=prompt,
                llm_model=args.model,
                tool_config=tool_config,
            )
        except RuntimeError as exc:
            print(f"\nFehler: {exc}\n")
            continue

        print(f"\nAssistent: {answer}\n")
        memory_store.store_transcript(user_input, source="microphone")
        speak_text(tts_engine, answer)


if __name__ == "__main__":
    sys.exit(main())
