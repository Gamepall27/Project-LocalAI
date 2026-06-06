# Project-LocalAI

Diese Phase erweitert das Projekt um Spracheingabe per Mikrofon und eine einfache Sprachausgabe.

Der Ablauf ist jetzt:

1. Du sprichst ins Mikrofon.
2. `faster-whisper` wandelt Sprache in Text um.
3. Der erkannte Text wird an Ollama gesendet.
4. Die Antwort wird im Terminal angezeigt und vorgelesen.

## Projektstruktur

```text
Project-LocalAI/
|- config.json
|- main.py
|- requirements.txt
\- README.md
```

## Voraussetzungen

- Windows
- Python 3.10 oder neuer
- [Ollama](https://ollama.com/) installiert
- Ein lokales Ollama-Modell:
  - `qwen2.5-coder:7b`
  - alternativ `qwen3-coder:8b`
- Ein funktionierendes Mikrofon
- Windows-Sprachausgabe ueber SAPI5 (wird von `pyttsx3` genutzt)

## Ollama-Modell laden

```powershell
ollama pull qwen2.5-coder:7b
```

Optional:

```powershell
ollama pull qwen3-coder:8b
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Start

Standard:

```powershell
python main.py
```

Mit anderem Ollama-Modell:

```powershell
python main.py --model qwen3-coder:8b
```

Mit fest gesetzter Sprache fuer Whisper:

```powershell
python main.py --language de
```

Mit anderem Whisper-Modell:

```powershell
python main.py --whisper-model base
```

Ohne Sprachausgabe:

```powershell
python main.py --mute
```

## Konfiguration

Die Wakeword-Funktion wird ueber `config.json` gesteuert:

```json
{
  "wakeword": {
    "enabled": false,
    "phrase": "hey local ai",
    "chunk_duration_seconds": 3.5,
    "similarity_threshold": 0.72,
    "context_max_entries": 8,
    "audio_queue_max_chunks": 48,
    "transcript_queue_max_entries": 64
  },
  "memory": {
    "enabled": true,
    "base_dir": "data/memory",
    "retrieval_limit": 6,
    "classification_min_confidence": 0.55
  },
  "stt": {
    "model": "medium",
    "language": "de",
    "beam_size": 5,
    "best_of": 5,
    "temperature": 0.0,
    "vad_filter": true,
    "min_silence_duration_ms": 500,
    "speech_pad_ms": 250,
    "condition_on_previous_text": false,
    "initial_prompt": "Dies ist ein deutsches Gespraech. Es kann um Technik, Alltag, Gesundheit, Ernaehrung, Arbeit oder persoenliche Themen gehen.",
    "voice_activity_threshold": 0.008,
    "utterance_silence_seconds": 1.8,
    "pre_speech_pad_seconds": 0.3,
    "min_speech_duration_seconds": 0.35,
    "max_utterance_seconds": 20.0
  },
  "tools": {
    "enabled": true,
    "max_steps": 4,
    "allowed_roots": [
      "."
    ],
    "browser_allowed_schemes": [
      "http",
      "https"
    ],
    "write_create_directories": true,
    "max_read_chars": 20000,
    "max_write_chars": 50000,
    "max_directory_entries": 200,
    "allow_all_programs": true,
    "allowed_programs": [
      "notepad.exe",
      "explorer.exe",
      "code.exe",
      "python.exe"
    ]
  }
}
```

- `enabled`: schaltet das Wakeword ein oder aus
- `phrase`: das Wakeword, auf das gewartet wird
- `chunk_duration_seconds`: Laenge der kurzen Audiofenster fuer die Wakeword-Erkennung
- `similarity_threshold`: wie tolerant der Vergleich gegenueber leichten Whisper-Abweichungen ist
- `context_max_entries`: wie viele erkannte Gespraechsabschnitte als Kontext behalten werden
- `audio_queue_max_chunks`: wie viele Audiobloecke waehrend paralleler Analyse gepuffert werden
- `transcript_queue_max_entries`: wie viele bereits transkribierte Bloecke gepuffert werden
- `memory.enabled`: schaltet die dauerhafte Speicherung ein oder aus
- `memory.base_dir`: Zielordner fuer die SQLite-Datenbanken
- `memory.retrieval_limit`: wie viele fruehere Erinnerungen pro Anfrage geladen werden
- `memory.classification_min_confidence`: Mindest-Sicherheit fuer thematische Zuordnung
- `stt.model`: Whisper-Modell fuer die Spracherkennung
- `stt.language`: feste Sprache fuer Whisper, z. B. `de`
- `stt.beam_size` und `stt.best_of`: verbessern die Dekodierung auf Kosten von Geschwindigkeit
- `stt.vad_filter`, `stt.min_silence_duration_ms` und `stt.speech_pad_ms`: steuern Sprachsegmentierung
- `stt.initial_prompt`: Hinweis fuer Whisper zum erwarteten Sprach- und Themenkontext
- `stt.voice_activity_threshold`: Lautstaerkeschwelle, ab der Sprache als Sprache gilt
- `stt.utterance_silence_seconds`: wie lange Stille gewartet wird, bevor eine Aussage als fertig gilt
- `stt.pre_speech_pad_seconds`: wie viel Audio kurz vor dem Sprachbeginn mitgenommen wird
- `stt.min_speech_duration_seconds`: kuerzeste sinnvolle Sprachlaenge fuer eine Analyse
- `stt.max_utterance_seconds`: Sicherheitslimit fuer sehr lange Aussagen
- `tools.enabled`: schaltet lokale Tools ein oder aus
- `tools.max_steps`: maximale Zahl an Tool-Schritten pro Anfrage
- `tools.allowed_roots`: erlaubte Basisordner fuer Lesen, Schreiben und Listen
- `tools.browser_allowed_schemes`: erlaubte URL-Schemata fuer das Browser-Tool
- `tools.write_create_directories`: erstellt fehlende Unterordner beim Schreiben
- `tools.max_read_chars`: maximales Leselimit fuer eine Datei
- `tools.max_write_chars`: maximales Schreiblimit fuer einen Tool-Aufruf
- `tools.max_directory_entries`: maximales Listenlimit fuer Ordnerinhalte
- `tools.allow_all_programs`: hebt die Programm-Allowlist fuer `start_program` komplett auf
- `tools.allowed_programs`: erlaubte Programme fuer `start_program`

Beispiel zum Aktivieren:

```json
{
  "wakeword": {
    "enabled": true,
    "phrase": "hey local ai",
    "chunk_duration_seconds": 3.5,
    "similarity_threshold": 0.72,
    "context_max_entries": 8,
    "audio_queue_max_chunks": 48,
    "transcript_queue_max_entries": 64
  },
  "memory": {
    "enabled": true,
    "base_dir": "data/memory",
    "retrieval_limit": 6,
    "classification_min_confidence": 0.55
  },
  "stt": {
    "model": "medium",
    "language": "de",
    "beam_size": 5,
    "best_of": 5,
    "temperature": 0.0,
    "vad_filter": true,
    "min_silence_duration_ms": 500,
    "speech_pad_ms": 250,
    "condition_on_previous_text": false,
    "initial_prompt": "Dies ist ein deutsches Gespraech. Es kann um Technik, Alltag, Gesundheit, Ernaehrung, Arbeit oder persoenliche Themen gehen.",
    "voice_activity_threshold": 0.008,
    "utterance_silence_seconds": 1.8,
    "pre_speech_pad_seconds": 0.3,
    "min_speech_duration_seconds": 0.35,
    "max_utterance_seconds": 20.0
  },
  "tools": {
    "enabled": true,
    "max_steps": 4,
    "allowed_roots": [
      "."
    ],
    "browser_allowed_schemes": [
      "http",
      "https"
    ],
    "write_create_directories": true,
    "max_read_chars": 20000,
    "max_write_chars": 50000,
    "max_directory_entries": 200,
    "allow_all_programs": true,
    "allowed_programs": [
      "notepad.exe",
      "explorer.exe",
      "code.exe",
      "python.exe"
    ]
  }
}
```

## Bedienung

Nach dem Start gibt es drei Modi:

- `m` fuer Mikrofon
- `t` fuer Texteingabe
- `exit` zum Beenden

### Mikrofonmodus

Wenn Wakeword aus ist:

- `m` eingeben
- Enter druecken, um die Aufnahme zu starten
- sprechen
- Enter druecken, um die Aufnahme zu stoppen

Wenn Wakeword an ist:

- `m` eingeben
- der Live-Mikrofonmodus startet und hoert dauerhaft mit
- Aufnahme und Whisper-Analyse laufen parallel, das Mikrofon stoppt also nicht waehrend der Analyse
- analysiert wird erst, wenn du nach einer Aussage kurz still bist
- normale Gespraechsteile werden als Kontext gesammelt und optional in SQLite gespeichert
- das Wakeword sprechen
- direkt danach die Frage stellen, zum Beispiel: `hey local ai was sagst du zu dem thema`
- mit `Ctrl+C` oder per Wakeword-Frage `exit` den Live-Mikrofonmodus beenden

Danach wird der erkannte Text angezeigt und an Ollama gesendet.
Die Antwort wird anschliessend im Terminal angezeigt und direkt vorgelesen.

## Sichere Tools

Der Assistent kann optional diese lokalen Tools nutzen:

- Browser oeffnen
- Datei lesen
- Datei schreiben
- Ordner auflisten
- Programm starten

Die Tools sind absichtlich begrenzt:

- Dateioperationen funktionieren nur innerhalb der in `tools.allowed_roots` erlaubten Ordner.
- Browser-Links funktionieren nur fuer die in `tools.browser_allowed_schemes` freigegebenen Schemata.
- Programme duerfen aus `tools.allowed_programs` gestartet werden oder bei `tools.allow_all_programs: true` ohne Allowlist-Pruefung.
- Lese-, Schreib- und Listenaktionen haben konfigurierbare Groessenlimits.
- Unter Windows wird `start_program` ueber den Systemstart ausgefuehrt, damit auch Programme wie `chrome.exe` oft ohne expliziten Pfad gefunden werden.
- Wenn das Modell einen Tool-Aufruf nur als Freitext beschreibt statt sauberes JSON zu liefern, versucht das Programm diesen Aufruf trotzdem zu erkennen und auszufuehren.

## Technische Hinweise

- Standard fuer Speech-to-Text ist `faster-whisper` mit Modell `medium`.
- Standard fuer Text-to-Speech ist `pyttsx3` ueber die lokale Windows-Stimme.
- Das Programm versucht zuerst GPU zu nutzen.
- Wenn das nicht funktioniert, faellt es automatisch auf CPU zurueck.
- Wenn Wakeword aktiv ist, lauscht das Programm zuerst auf das konfigurierte Wakeword.
- Im Live-Mikrofonmodus werden die letzten erkannten Gespraechsabschnitte als Kontext an Ollama mitgegeben.
- Im Speicherordner `data/memory` werden thematische SQLite-Datenbanken erzeugt, zum Beispiel `gesundheit.db`.
- Die thematische Zuordnung erfolgt jetzt semantisch ueber Ollama und nicht mehr nur ueber einfache Stichwoerter.
- Wenn ein Thema erkannt wird, legt das Programm dort passende Tabellen wie `ernaehrung`, `schlaf` oder `fitness` an.

## Empfehlung fuer deine Hardware

Mit RTX 3060 12 GB ist das ein sinnvoller Start:

- Ollama: `qwen2.5-coder:7b`
- Speech-to-Text: `medium`

Wenn dir `medium` auf CPU zu langsam ist, reduziere in `config.json` auf `small`.

## Fehlerbehebung

### Ollama nicht erreichbar

Test:

```powershell
ollama list
```

### Kein Mikrofon gefunden

Pruefe in Windows:

- Standard-Eingabegeraet
- Mikrofonberechtigung
- ob das Mikrofon in anderen Programmen funktioniert

### Kein Text erkannt

Dann war die Aufnahme eventuell zu kurz, zu leise oder das falsche Mikrofon war aktiv.

### Fehler mit `cublas64_12.dll` oder anderen CUDA-DLLs

Dann fehlen passende NVIDIA-Laufzeitbibliotheken fuer GPU-Whisper.

Das Programm faellt jetzt automatisch auf CPU zurueck. Das ist langsamer, sollte aber funktionieren.

## Naechster sinnvoller Schritt

Danach erst Chat-Verlauf und spaeter Werkzeugfunktionen.
