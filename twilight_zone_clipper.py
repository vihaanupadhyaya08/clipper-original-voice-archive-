#!/usr/bin/env python3
"""
Twilight Zone Clipper — AI Story-Arc Video Editor (Ranked Top 10, No TTS)

Features:
- Queue-file mode (--links-file archive_links.txt): processes videos 1 by 1 from
  Archive.org links/IDs/multi-video pages and tracks progress in state/processed.json.
- Rates every candidate cut on hook strength, story arc, pacing, and twist/ending.
- Sorts by weighted overall score and keeps/renders only the Top N (--top-k, default 10)
  if more than N candidates are generated.
- Outputs rank-prefixed 1:1 (1080x1080) POV-tracked MP4s + sidecar captions + rankings report.
- Strictly NO TTS — uses original episode audio, noir ASS subtitles, and ducked music.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_WHISPER = "base"
DEFAULT_ARCHIVE_QUERY = (
    '(title:"One Step Beyond" OR title:"Science Fiction Theatre" OR '
    'title:"Lights Out" OR subject:"science fiction television" OR '
    'subject:"horror anthology") AND year:[1950 TO 1965]'
)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class WordTiming(BaseModel):
    word: str
    start: float
    end: float


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: List[WordTiming] = Field(default_factory=list)


class ClipBeat(BaseModel):
    role: Literal["setup", "escalation", "climax", "twist", "resolution", "hook", "cliffhanger"]
    start_sec: float = Field(description="Start timestamp in seconds within the source episode.")
    end_sec: float = Field(description="End timestamp in seconds within the source episode.")
    why_it_works: str = Field(description="Short reason this beat preserves viewer retention.")


class StoryCutPlan(BaseModel):
    cut_type: Literal["full_summary", "subplot"] = Field(
        default="subplot",
        description="Use 'full_summary' for the compulsory complete episode summary cut, and 'subplot' for additional related plot arcs.",
    )
    title: str = Field(description="Punchy, curiosity-driven title in classic suspense style.")
    hook_banner: str = Field(
        description="2 to 5 word teaser banner shown at the top for the first 3 seconds."
    )
    concept_summary: str = Field(
        description="1-2 sentence explanation of the story arc covered in this clip."
    )
    caption: str = Field(description="Short social media caption with 3-5 relevant hashtags.")
    target_duration_sec: float = Field(description="Expected total duration of the stitched clip.")
    hook_score: float = Field(ge=1.0, le=10.0, description="Opening intrigue strength (1-10).")
    story_score: float = Field(ge=1.0, le=10.0, description="Completeness of setup, escalation, climax, and resolution (1-10).")
    coherence_score: float = Field(
        default=7.0,
        ge=1.0,
        le=10.0,
        description="How clearly a first-time viewer understands everything with zero confusion (1-10).",
    )
    pacing_score: float = Field(ge=1.0, le=10.0, description="Natural flow & dialogue tightness without choppy cuts (1-10).")
    twist_score: float = Field(ge=1.0, le=10.0, description="Impact of the climax, reveal, irony, or ending (1-10).")
    overall_score: float = Field(
        default=0.0,
        description="Weighted score: 0.30*story + 0.25*coherence + 0.20*twist + 0.15*hook + 0.10*pacing.",
    )
    rating_reason: str = Field(description="One concise sentence explaining why this cut earned its rating.")
    beats: List[ClipBeat] = Field(
        description="Ordered list of 4 to 8 scene beats forming a complete mini-story."
    )


class EpisodeStoryPlan(BaseModel):
    episode_name: str
    episode_summary: str = Field(
        default="",
        description="Complete written summary of the entire episode (setup, escalation, climax, and twist/resolution).",
    )
    cuts: List[StoryCutPlan]


@dataclass
class OutputSegmentMap:
    source_start: float
    source_end: float
    output_start: float
    role: str


# ---------------------------------------------------------------------------
# State Tracking (prevents repeating videos)
# ---------------------------------------------------------------------------

def load_processed_ids(state_file: Path) -> List[str]:
    if not state_file.exists():
        return []
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return [str(x) for x in data] if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def save_processed_id(state_file: Path, item_id: str) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    items = load_processed_ids(state_file)
    if item_id not in items:
        items.append(item_id)
    state_file.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# FFmpeg / FFprobe Helpers
# ---------------------------------------------------------------------------

def require_binary(name: str) -> None:
    try:
        subprocess.run(
            [name, "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        sys.exit(f"Error: '{name}' is required on your PATH. Install FFmpeg first.")


def get_media_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def run_ffmpeg(cmd: List[str], verbose: bool = False) -> None:
    if verbose:
        print("Running:", " ".join(cmd))
    res = subprocess.run(
        cmd,
        stdout=None if verbose else subprocess.DEVNULL,
        stderr=None if verbose else subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        err = res.stderr or "FFmpeg failed."
        raise RuntimeError(f"FFmpeg error:\n{err[-1500:]}")


def get_dimensions(aspect: str) -> Tuple[int, int]:
    if aspect == "1:1":
        return 1080, 1080
    if aspect == "9:16":
        return 1080, 1920
    return 1920, 1080


# ---------------------------------------------------------------------------
# Archive.org Helpers & Queue-File Parser
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TwilightZoneClipper/1.0 (+https://github.com)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: int = 180) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TwilightZoneClipper/1.0 (+https://github.com)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _decode_archivewatch_list(url: str) -> List[str]:
    """Decode an archivewatch.org/list/#<deflate-base64url> link into unique archive.org item IDs."""
    parsed = urllib.parse.urlparse(url)
    frag = (parsed.fragment or "").strip()
    if not frag:
        return []
    padded = frag + "=" * (-len(frag) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded)
    except Exception:
        return []
    payload_bytes = None
    for wbits in (-15, 15, 31):
        try:
            payload_bytes = zlib.decompress(raw, wbits)
            break
        except Exception:
            continue
    if not payload_bytes:
        return []
    try:
        data = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        return []
    items = data.get("i") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    ids: List[str] = []
    seen = set()
    for entry in items:
        s = str(entry).strip()
        if not s:
            continue
        ident = s.split("@", 1)[0].strip()
        if ident and ident not in seen:
            seen.add(ident)
            ids.append(ident)
    return ids


def _resolve_archivewatch_id(url: str) -> Optional[str]:
    """Resolve an archivewatch.org URL to its underlying archive.org item identifier."""
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    for key in ("id", "item", "identifier", "film"):
        vals = qs.get(key)
        if vals and vals[0].strip():
            return vals[0].strip()

    path_parts = [p for p in parsed.path.split("/") if p]
    if len(path_parts) >= 2 and path_parts[0].lower() in {
        "film", "movie", "title", "show", "series", "watch", "details", "item"
    }:
        return urllib.parse.unquote(path_parts[1])

    # Best-effort HTML lookup for any embedded archive.org/details/<id> link
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "TwilightZoneClipper/1.0 (+https://github.com)"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        m = re.search(r"archive\.org/(?:details|download|embed)/([^\s\"'/?&#]+)", html)
        if m:
            return urllib.parse.unquote(m.group(1))
    except Exception:
        pass
    return None


def _lookup_archive_id_on_archivewatch(slug: str) -> Optional[str]:
    """Fetch archivewatch.org/item/<slug>/ or /series/<slug>/ and extract an archive.org item ID."""
    clean = urllib.parse.quote(slug.strip("/"))
    if not clean:
        return None
    for path_kind in ("item", "series", "film", "show"):
        page_url = f"https://archivewatch.org/{path_kind}/{clean}/"
        try:
            req = urllib.request.Request(
                page_url,
                headers={"User-Agent": "TwilightZoneClipper/1.0 (+https://github.com)"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            m = re.search(r"archive\.org/(?:details|download|embed)/([^\s\"'/?&#]+)", html)
            if m:
                found = urllib.parse.unquote(m.group(1))
                print(f"[queue]   -> Resolved '{slug}' via {page_url} to archive.org id '{found}'")
                return found
        except Exception:
            continue
    return None


def parse_archive_entry(line: str) -> Tuple[str, Optional[str]]:
    raw = line.strip()
    m_embed = re.match(r"^\[archiveorg\s+([^\s\]]+)", raw, flags=re.IGNORECASE)
    if m_embed:
        target = m_embed.group(1).strip("/")
        parts = target.split("/", 1)
        ident = parts[0]
        fname = urllib.parse.unquote_plus(parts[1]) if len(parts) > 1 else None
        return ident, fname

    if raw.startswith("http://") or raw.startswith("https://"):
        parsed = urllib.parse.urlparse(raw)
        host = parsed.netloc.lower()
        if "archivewatch.org" in host:
            resolved = _resolve_archivewatch_id(raw)
            if resolved:
                return resolved, None
            return "", None
        path_parts = [p for p in parsed.path.split("/") if p]
        if len(path_parts) >= 2 and path_parts[0] in {"details", "download", "embed"}:
            ident = path_parts[1]
            fname = urllib.parse.unquote("/".join(path_parts[2:])) if len(path_parts) > 2 else None
            return ident, fname

    parts = raw.strip("/").split("/", 1)
    ident = parts[0]
    fname = urllib.parse.unquote(parts[1]) if len(parts) > 1 else None
    return ident, fname


def _list_archive_videos(identifier: str, max_file_mb: int = 5000) -> Tuple[str, List[Tuple[str, int]]]:
    meta_url = f"https://archive.org/metadata/{urllib.parse.quote(identifier)}"
    meta = _http_get_json(meta_url)
    md = meta.get("metadata") or {}
    item_title = md.get("title") or identifier
    if isinstance(item_title, list):
        item_title = item_title[0]

    mediatype = str(md.get("mediatype") or "").lower()
    files = meta.get("files") or []
    print(f"[queue] Metadata for '{identifier}': mediatype='{mediatype or 'none'}', total_files={len(files)}")
    if not files:
        if mediatype == "collection":
            print(f"[queue]   -> '{identifier}' is a collection page (no direct video files in metadata).")
        else:
            print(f"[queue]   -> No files found on archive.org for identifier '{identifier}'.")

    candidates: List[Tuple[str, int]] = []
    skipped_small = 0
    skipped_large = 0
    video_matches = 0
    for f in files:
        name = str(f.get("name", ""))
        if Path(name).suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        video_matches += 1
        try:
            size_bytes = int(f.get("size", 0))
        except (TypeError, ValueError):
            size_bytes = 0
        if 0 < size_bytes <= 5 * 1024 * 1024:
            skipped_small += 1
            continue
        if size_bytes > max_file_mb * 1024 * 1024:
            skipped_large += 1
            continue
        candidates.append((name, size_bytes))

    if video_matches > 0:
        print(
            f"[queue]   -> video_files={video_matches}, usable={len(candidates)}, "
            f"skipped_small={skipped_small}, skipped_over_{max_file_mb}MB={skipped_large}"
        )

    candidates.sort(key=lambda pair: pair[0].lower())
    return str(item_title), candidates


def fetch_next_from_links_file(
    links_file: Path,
    download_dir: Path,
    state_file: Path,
    max_file_mb: int = 5000,
) -> Tuple[Path, str, str]:
    if not links_file.exists():
        raise FileNotFoundError(f"Links file not found: {links_file}")

    download_dir.mkdir(parents=True, exist_ok=True)
    processed = set(load_processed_ids(state_file))

    entries = [
        ln.strip()
        for ln in links_file.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not entries:
        raise RuntimeError(f"No Archive.org links found in {links_file}. Add at least one link.")

    print(f"[queue] Checking {len(entries)} link(s) from {links_file} ({len(processed)} processed in {state_file})...")

    expanded_entries: List[str] = []
    for raw_entry in entries:
        if "archivewatch.org" in raw_entry.lower() and "/list/" in raw_entry.lower() and "#" in raw_entry:
            decoded_ids = _decode_archivewatch_list(raw_entry)
            print(f"[queue] Decoded archivewatch.org playlist into {len(decoded_ids)} unique archive.org item ID(s).")
            expanded_entries.extend(decoded_ids)
        else:
            expanded_entries.append(raw_entry)

    for entry in expanded_entries:
        identifier, requested_file = parse_archive_entry(entry)
        print(f"[queue] Entry '{entry}' -> id='{identifier}', file='{requested_file or ''}'")
        if not identifier:
            print(f"[queue]   -> Could not resolve an archive.org identifier from '{entry}'.")
            continue

        if requested_file:
            state_key = f"{identifier}::{requested_file}"
            if state_key in processed:
                print(f"[queue]   -> Already processed: {state_key}")
                continue
            dl_url = (
                f"https://archive.org/download/"
                f"{urllib.parse.quote(identifier)}/{urllib.parse.quote(requested_file)}"
            )
            ext = Path(requested_file).suffix or ".mp4"
            dest = download_dir / f"{slugify(identifier)}_{slugify(Path(requested_file).stem)}{ext}"
            print(f"[queue] Downloading '{requested_file}' from {identifier}...")
            _download_file(dl_url, dest)
            return dest.resolve(), state_key, Path(requested_file).stem

        try:
            item_title, videos = _list_archive_videos(identifier, max_file_mb=max_file_mb)
        except Exception as exc:
            print(f"[queue] Skipping '{identifier}' (metadata error: {exc})")
            continue

        if not videos:
            fallback_id = _lookup_archive_id_on_archivewatch(identifier)
            if fallback_id and fallback_id != identifier:
                identifier = fallback_id
                try:
                    item_title, videos = _list_archive_videos(identifier, max_file_mb=max_file_mb)
                except Exception as exc:
                    print(f"[queue] Skipping resolved '{identifier}' (metadata error: {exc})")
                    continue

        already_done = 0
        for fname, size_bytes in videos:
            state_key = f"{identifier}::{fname}"
            if state_key in processed:
                already_done += 1
                continue
            dl_url = (
                f"https://archive.org/download/"
                f"{urllib.parse.quote(identifier)}/{urllib.parse.quote(fname)}"
            )
            ext = Path(fname).suffix or ".mp4"
            dest = download_dir / f"{slugify(identifier)}_{slugify(Path(fname).stem)}{ext}"
            size_label = f"{size_bytes / (1024 * 1024):.1f} MB" if size_bytes > 0 else "unknown size"
            print(f"[queue] Downloading '{fname}' ({size_label}) from '{item_title}'...")
            _download_file(dl_url, dest)
            return dest.resolve(), state_key, f"{item_title} — {Path(fname).stem}"

        if videos and already_done == len(videos):
            print(f"[queue]   -> All {len(videos)} usable video(s) in '{identifier}' are already in {state_file}.")

    raise RuntimeError(
        f"No unprocessed videos found in {links_file}. Check the [queue] lines above for the exact reason."
    )


def prune_completed_links(links_file: Path, state_file: Path, max_file_mb: int = 5000) -> int:
    """Remove link lines from archive_links.txt whose videos are all recorded in state_file."""
    if not links_file.exists():
        return 0
    processed = set(load_processed_ids(state_file))
    lines = links_file.read_text(encoding="utf-8").splitlines()
    kept_lines: List[str] = []
    removed = 0

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            kept_lines.append(raw)
            continue

        # Handle archivewatch.org/list/#... playlists: remove only if all decoded items are done
        if "archivewatch.org" in stripped.lower() and "/list/" in stripped.lower() and "#" in stripped:
            decoded_ids = _decode_archivewatch_list(stripped)
            if not decoded_ids:
                kept_lines.append(raw)
                continue
            all_done = True
            for did in decoded_ids:
                try:
                    _, vids = _list_archive_videos(did, max_file_mb=max_file_mb)
                except Exception:
                    all_done = False
                    break
                if not vids or any(f"{did}::{fn}" not in processed for fn, _ in vids):
                    all_done = False
                    break
            if all_done:
                removed += 1
                print(f"[queue] Removed completed playlist line from {links_file}")
                continue
            kept_lines.append(raw)
            continue

        identifier, requested_file = parse_archive_entry(stripped)
        if not identifier:
            kept_lines.append(raw)
            continue

        if requested_file:
            if f"{identifier}::{requested_file}" in processed:
                removed += 1
                print(f"[queue] Removed completed link from {links_file}: {stripped}")
                continue
            kept_lines.append(raw)
            continue

        try:
            _, videos = _list_archive_videos(identifier, max_file_mb=max_file_mb)
        except Exception:
            kept_lines.append(raw)
            continue

        if videos and all(f"{identifier}::{fname}" in processed for fname, _ in videos):
            removed += 1
            print(f"[queue] Removed completed link from {links_file}: {stripped}")
            continue
        kept_lines.append(raw)

    if removed > 0:
        links_file.write_text("\n".join(kept_lines).rstrip() + "\n", encoding="utf-8")
    return removed


def fetch_next_archive_org_episode(
    query: str,
    download_dir: Path,
    state_file: Path,
    max_file_mb: int = 450,
) -> Tuple[Path, str, str]:
    download_dir.mkdir(parents=True, exist_ok=True)
    processed = set(load_processed_ids(state_file))

    full_query = f"({query}) AND mediatype:movies AND format:MPEG4"
    params = urllib.parse.urlencode({
        "q": full_query,
        "fl[]": ["identifier", "title"],
        "sort[]": "downloads desc",
        "rows": "60",
        "page": "1",
        "output": "json",
    }, doseq=True)
    data = _http_get_json(f"https://archive.org/advancedsearch.php?{params}")
    docs = data.get("response", {}).get("docs", [])
    if not docs:
        raise RuntimeError(f"No Archive.org items matched query: {query}")

    for doc in docs:
        identifier = doc.get("identifier")
        title = doc.get("title") or identifier
        if not identifier or identifier in processed:
            continue
        try:
            _, videos = _list_archive_videos(identifier, max_file_mb=max_file_mb)
        except Exception as exc:
            print(f"[archive.org] Skipping {identifier} (metadata error: {exc})")
            continue
        mp4s = [v for v in videos if v[0].lower().endswith(".mp4")]
        if not mp4s:
            continue
        chosen_name, size_bytes = sorted(mp4s, key=lambda v: v[1])[0]
        dl_url = (
            f"https://archive.org/download/"
            f"{urllib.parse.quote(identifier)}/{urllib.parse.quote(chosen_name)}"
        )
        dest_path = download_dir / f"{slugify(identifier)}.mp4"
        print(f"[archive.org] Downloading '{title}' ({size_bytes / (1024 * 1024):.1f} MB)...")
        _download_file(dl_url, dest_path)
        return dest_path.resolve(), identifier, str(title)

    raise RuntimeError("All matching Archive.org episodes have already been processed.")


def download_youtube_video(url: str, download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(download_dir / "%(title).60s_%(id)s.%(ext)s")
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "-o", output_template,
        "--print", "after_move:filepath",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed:\n{res.stderr[-1200:]}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if lines and Path(lines[-1]).exists():
        return Path(lines[-1]).resolve()
    mp4s = sorted(download_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not mp4s:
        raise RuntimeError(f"No MP4 found in {download_dir}")
    return mp4s[0].resolve()


def pick_music_track(music_file: Optional[Path], music_dir: Optional[Path]) -> Optional[Path]:
    if music_file:
        if not music_file.exists():
            sys.exit(f"Error: Music file not found: {music_file}")
        return music_file.resolve()
    if music_dir and music_dir.is_dir():
        tracks = [
            p.resolve() for p in music_dir.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        ]
        if tracks:
            return random.choice(tracks)
    return None


# ---------------------------------------------------------------------------
# Word-Level Transcription (faster-whisper + JSON cache)
# ---------------------------------------------------------------------------

def transcribe_episode(
    video_path: Path,
    cache_dir: Path,
    model_size: str = DEFAULT_WHISPER,
) -> List[TranscriptSegment]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{video_path.stem}.transcript.json"
    if cache_file.exists():
        print(f"[cache] Loaded transcript: {cache_file.name}")
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return [TranscriptSegment.model_validate(seg) for seg in raw]

    from faster_whisper import WhisperModel

    print(f"[whisper] Transcribing '{video_path.name}' with model '{model_size}'...")
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments_gen, _info = model.transcribe(
        str(video_path),
        word_timestamps=True,
        vad_filter=True,
    )

    segments: List[TranscriptSegment] = []
    for idx, seg in enumerate(segments_gen):
        words = [
            WordTiming(
                word=w.word.strip(),
                start=round(float(w.start), 3),
                end=round(float(w.end), 3),
            )
            for w in (seg.words or [])
            if w.word and w.word.strip()
        ]
        text = seg.text.strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                id=idx,
                start=round(float(seg.start), 3),
                end=round(float(seg.end), 3),
                text=text,
                words=words,
            )
        )

    cache_file.write_text(
        json.dumps([s.model_dump() for s in segments], indent=2),
        encoding="utf-8",
    )
    return segments


# ---------------------------------------------------------------------------
# Gemini AI — Story Arc Planning, Rating & Top-K Ranking
# ---------------------------------------------------------------------------

def format_transcript_for_llm(segments: List[TranscriptSegment]) -> str:
    return "\n".join(f"[{s.start:07.2f}s -> {s.end:07.2f}s] {s.text}" for s in segments)


def build_twilight_zone_prompt(
    episode_name: str,
    duration_sec: float,
    transcript_text: str,
    num_candidates: int,
    min_duration: int,
    max_duration: int,
) -> str:
    cap_sec = max_duration if max_duration > 0 else 98
    if min_duration > 0:
        length_rule = f"EVERY cut (including `full_summary`) MUST be between {min_duration} and {cap_sec} seconds total (STRICTLY under 99 seconds), never cutting off the ending."
    else:
        length_rule = (
            f"EVERY cut (including `full_summary` recap AND every `subplot`) MUST be STRICTLY under 99 seconds total "
            f"(target 75 to {cap_sec} seconds for `full_summary`, and 35 to {cap_sec} seconds for subplots). "
            f"Sum of `(end_sec - start_sec)` across all beats MUST NOT exceed {cap_sec} seconds."
        )

    early_end = round(duration_sec * 0.25, 1)
    mid_start = round(duration_sec * 0.25, 1)
    mid_end = round(duration_sec * 0.70, 1)
    late_start = round(duration_sec * 0.75, 1)

    return f"""You are a master film & suspense story editor.
Inspect this ENTIRE episode transcript (from 0.0s to {duration_sec:.1f}s) and produce:

1. **EXACTLY 1 COMPULSORY FULL-EPISODE RECAP (`cut_type: "full_summary"`)**:
   - This is the MOST important video and MUST cover the **WHOLE episode from start to finish** — NOT just one single scene or inside story!
   - You MUST stitch **4 to 8 tight chronological beats** spanning the FULL timeline of the episode (total runtime strictly under 99 seconds):
     * **Act 1 / Beginning (`0.0s` to `{early_end}s`):** Introduce the main character(s), setting, and central premise/problem.
     * **Act 2 / Escalation (`{mid_start}s` to `{mid_end}s`):** Include all key turning points and rising tension so the plot progression makes total sense.
     * **Act 3 / Climax & Final Twist/Ending (`{late_start}s` to `{duration_sec:.1f}s`):** Include the full climax, reveal, and closing resolution/reaction — do NOT stop halfway through the episode.
   - Use ONLY original episode dialogue and visuals (NO TTS, NO voiceover). Keep `full_summary` **STRICTLY under 99 seconds** (aim for 75–96s total across tight, high-impact chronological beats covering the opening, middle turning points, and final twist/ending).

2. **PLUS up to {max(0, num_candidates - 1)} ATTENTION-GRABBING STANDALONE SCENES / RELATED PLOTS (`cut_type: "subplot"`)**:
   - Pick the most gripping, suspenseful, funny, eerie, shocking, or emotionally intense standalone scenes and subplots inside the episode that catch a viewer's attention immediately.
   - Each subplot cut must still make complete sense on its own with a clear start, escalation, and payoff (prefer 1 to 4 unbroken chronological beats so conversations flow naturally).
   - Never force weak filler cuts — only include scenes that genuinely grab attention.

3. Also write a clear, complete `episode_summary` summarizing the entire episode in plain English.

Episode: {episode_name}
Total duration: {duration_sec:.1f} seconds

CRITICAL RULES:
1. **WHOLE STORY FOR `full_summary`:** Your `full_summary` beats MUST start in the first quarter (`<= {early_end}s`), hit key middle developments, and finish in the final quarter (`>= {late_start}s`). Never turn `full_summary` into a single mid-episode clip.
2. **STRICT CHRONOLOGICAL ORDER ONLY.** Every beat's timestamps MUST move forward in time (`start_sec < end_sec`). Do NOT jump backwards or scramble scenes out of order.
3. **ZERO CONFUSION:** Someone who has never seen this episode must clearly understand who is talking, what is happening, and why the ending lands.
4. **LENGTH:** {length_rule}
5. Align each beat cleanly with natural speech boundaries (start ~0.4s before the first line, end ~0.8s after the final line/reaction).
6. Every beat MUST satisfy: `0 <= start_sec < end_sec <= {duration_sec:.1f}`.
7. Make `hook_banner` ultra-punchy (2-5 words, ALL CAPS vibe) that sets up the intrigue without spoiling the twist.

HONEST RATING RULES (score critically from 1 to 10):
- `story_score`: How complete and satisfying is the setup -> escalation -> climax -> payoff arc?
- `coherence_score`: Would a first-time viewer follow 100% of what is happening without confusion?
- `twist_score`: How strong is the climax, reveal, irony, or emotional landing?
- `hook_score`: How quickly does the opening grab viewer attention?
- `pacing_score`: How smoothly does the scene play without dead stretches or abrupt cuts?
- `rating_reason`: One concise sentence explaining why this cut works.

TRANSCRIPT:
{transcript_text}
"""


def sanitize_beats(beats: List[ClipBeat], max_duration_sec: float, merge_gap_sec: float = 2.0) -> List[ClipBeat]:
    cleaned: List[ClipBeat] = []
    for b in beats:
        s = max(0.0, round(b.start_sec, 2))
        e = min(max_duration_sec, round(b.end_sec, 2))
        if e - s < 1.5:
            continue
        cleaned.append(b.model_copy(update={"start_sec": s, "end_sec": e}))

    # Enforce strict chronological order so stories never jump backwards
    cleaned.sort(key=lambda b: (b.start_sec, b.end_sec))

    # Merge overlapping or nearly-adjacent beats into smooth unbroken footage
    merged: List[ClipBeat] = []
    for b in cleaned:
        if merged and b.start_sec <= merged[-1].end_sec + merge_gap_sec:
            prev = merged[-1]
            merged[-1] = prev.model_copy(
                update={"end_sec": max(prev.end_sec, b.end_sec)}
            )
        else:
            merged.append(b)
    return merged


def enforce_max_duration(beats: List[ClipBeat], max_total_sec: float = 98.0) -> List[ClipBeat]:
    """Proportionally trim beats so the stitched clip is strictly under max_total_sec."""
    if max_total_sec <= 0 or not beats:
        return beats
    total = sum(b.end_sec - b.start_sec for b in beats)
    if total <= max_total_sec:
        return beats

    scale = max_total_sec / total
    min_beat_sec = min(2.0, max_total_sec / len(beats))
    trimmed: List[ClipBeat] = []
    for i, b in enumerate(beats):
        dur = b.end_sec - b.start_sec
        new_dur = max(min_beat_sec, round(dur * scale, 2))
        if i == len(beats) - 1:
            # Preserve the ending/twist tail for the final beat
            new_start = round(b.end_sec - new_dur, 2)
            new_end = round(b.end_sec, 2)
        else:
            new_start = round(b.start_sec, 2)
            new_end = round(b.start_sec + new_dur, 2)
        trimmed.append(b.model_copy(update={"start_sec": new_start, "end_sec": new_end}))

    # Hard pass if rounding or min_beat_sec pushed sum slightly over max_total_sec
    excess = sum(b.end_sec - b.start_sec for b in trimmed) - max_total_sec
    if excess > 0:
        for i in range(len(trimmed) - 1, -1, -1):
            if excess <= 0:
                break
            b = trimmed[i]
            dur = b.end_sec - b.start_sec
            reducible = max(0.0, dur - 1.5)
            cut_amt = min(reducible, excess)
            if cut_amt > 0:
                if i == len(trimmed) - 1:
                    trimmed[i] = b.model_copy(update={"start_sec": round(b.start_sec + cut_amt, 2)})
                else:
                    trimmed[i] = b.model_copy(update={"end_sec": round(b.end_sec - cut_amt, 2)})
                excess -= cut_amt
    return trimmed


def compute_overall_score(cut: StoryCutPlan) -> float:
    weighted = (
        0.30 * cut.story_score
        + 0.25 * cut.coherence_score
        + 0.20 * cut.twist_score
        + 0.15 * cut.hook_score
        + 0.10 * cut.pacing_score
    )
    return round(weighted, 2)


def rank_and_select_top_cuts(
    cuts: List[StoryCutPlan],
    top_k: int = 10,
    min_score: float = 6.5,
) -> List[StoryCutPlan]:
    """Always keep the compulsory full_summary cut at Rank #1, then keep only genuinely good subplots."""
    scored: List[StoryCutPlan] = []
    for c in cuts:
        if not c.beats:
            continue
        scored.append(c.model_copy(update={"overall_score": compute_overall_score(c)}))
    if not scored:
        return []

    summaries = [c for c in scored if c.cut_type == "full_summary"]
    subplots = [c for c in scored if c.cut_type != "full_summary"]

    summaries.sort(key=lambda c: (c.overall_score, c.coherence_score, c.target_duration_sec), reverse=True)
    subplots.sort(key=lambda c: (c.overall_score, c.hook_score, c.twist_score), reverse=True)

    if summaries:
        primary = summaries[0]
        extra_summaries = [
            c.model_copy(update={"cut_type": "subplot"}) for c in summaries[1:]
        ]
        pool = extra_summaries + subplots
        pool.sort(key=lambda c: (c.overall_score, c.hook_score, c.twist_score), reverse=True)
    else:
        # Fallback: promote the longest complete story cut so a full summary is still compulsory
        promoted = max(scored, key=lambda c: (c.target_duration_sec, c.coherence_score, c.overall_score))
        primary = promoted.model_copy(update={"cut_type": "full_summary"})
        pool = [c for c in subplots if c is not promoted]

    # Only pick additional clips that genuinely clear the quality bar
    good_subplots = [
        c for c in pool
        if c.overall_score >= min_score and c.coherence_score >= 5.5
    ]
    print(
        f"[ai] Quality filter: kept {len(good_subplots)}/{len(pool)} additional clip(s) "
        f"(min_score >= {min_score:.1f}, coherence >= 5.5)"
    )

    max_extras = (top_k - 1) if top_k > 0 else len(good_subplots)
    return [primary] + good_subplots[:max(0, max_extras)]


def plan_story_cuts(
    episode_name: str,
    duration_sec: float,
    segments: List[TranscriptSegment],
    num_candidates: int,
    top_k: int,
    min_duration: int,
    max_duration: int,
    model_name: str,
    min_score: float = 6.5,
) -> EpisodeStoryPlan:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("Error: Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment first.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = build_twilight_zone_prompt(
        episode_name=episode_name,
        duration_sec=duration_sec,
        transcript_text=format_transcript_for_llm(segments),
        num_candidates=num_candidates,
        min_duration=min_duration,
        max_duration=max_duration,
    )

    print(f"[ai] Generating up to {num_candidates} candidate cuts and ranking Top {top_k} via {model_name}...")
    import time
    response = None
    last_exc = None
    for attempt in range(1, 5):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=EpisodeStoryPlan,
                    temperature=0.7,
                ),
            )
            break
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if any(code in msg for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")) and attempt < 4:
                wait_s = 15 * attempt
                print(f"[ai] Transient API error (attempt {attempt}/4): {msg[:120]}. Retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise
    if response is None:
        raise last_exc

    plan = EpisodeStoryPlan.model_validate_json(response.text)
    cleaned_cuts: List[StoryCutPlan] = []
    hard_cap_sec = float(min(max_duration, 98)) if max_duration > 0 else 98.0
    for cut in plan.cuts:
        beats = sanitize_beats(cut.beats, duration_sec)
        if not beats:
            continue
        beats = enforce_max_duration(beats, max_total_sec=hard_cap_sec)
        cleaned_cuts.append(
            cut.model_copy(
                update={
                    "beats": beats,
                    "target_duration_sec": round(sum(b.end_sec - b.start_sec for b in beats), 2),
                }
            )
        )

    plan.cuts = rank_and_select_top_cuts(cleaned_cuts, top_k=top_k, min_score=min_score)
    if plan.cuts:
        fs = plan.cuts[0]
        print(
            f"[ai] Rank #01 FULL SUMMARY spans {fs.beats[0].start_sec:.1f}s -> {fs.beats[-1].end_sec:.1f}s "
            f"of {duration_sec:.1f}s ({len(fs.beats)} beats, total clip {fs.target_duration_sec:.1f}s)"
        )
    return plan


# ---------------------------------------------------------------------------
# Smart POV Focus Cropping (OpenCV Face + Motion Tracking)
# ---------------------------------------------------------------------------

def extract_pov_tracked_beat(
    video_path: Path,
    start_sec: float,
    dur_sec: float,
    part_path: Path,
    out_w: int,
    out_h: int,
    enhance_bw: bool = True,
    vignette: bool = True,
    verbose: bool = False,
) -> bool:
    try:
        import cv2
    except ImportError:
        return False

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if src_w <= 0 or src_h <= 0:
        cap.release()
        return False

    target_aspect = out_w / out_h
    src_aspect = src_w / src_h
    if src_aspect > target_aspect:
        crop_h = src_h
        crop_w = int(round(src_h * target_aspect))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / target_aspect))

    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    cascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    face_cascade = None
    profile_cascade = None
    if cascade_cls is not None and cascades_dir:
        fc = cascade_cls(cascades_dir + "haarcascade_frontalface_default.xml")
        pc = cascade_cls(cascades_dir + "haarcascade_profileface.xml")
        if not fc.empty():
            face_cascade = fc
        if not pc.empty():
            profile_cascade = pc
    else:
        print("[pov] OpenCV CascadeClassifier unavailable; using motion-centroid tracking.")

    cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    total_frames = max(1, int(round(dur_sec * fps)))

    vf_extras = []
    if enhance_bw:
        vf_extras.append("hue=s=0,eq=contrast=1.12:brightness=0.01")
    if vignette:
        vf_extras.append("vignette=PI/4.5")
    vf_extras.append("setsar=1,fps=30,format=yuv420p")

    af_chain = (
        f"highpass=f=85,"
        f"afade=t=in:st=0:d=0.08,"
        f"afade=t=out:st={max(0.05, dur_sec - 0.12):.3f}:d=0.12"
    )

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", f"{fps:.3f}", "-i", "-",
        "-ss", f"{start_sec:.3f}", "-t", f"{dur_sec:.3f}", "-i", str(video_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", ",".join(vf_extras),
        "-af", af_chain,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
        "-shortest", str(part_path),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=None if verbose else subprocess.DEVNULL,
        stderr=None if verbose else subprocess.PIPE,
    )

    cx, cy = src_w / 2.0, src_h / 2.0
    target_cx, target_cy = cx, cy
    prev_small_gray = None
    detect_every = max(1, int(round(fps / 4.0)))
    ema_alpha = 0.22

    try:
        for i in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                break

            if i % detect_every == 0:
                small_w = 320
                scale = small_w / src_w
                small_h = max(1, int(round(src_h * scale)))
                small = cv2.resize(frame, (small_w, small_h))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                faces = ()
                if face_cascade is not None:
                    faces = face_cascade.detectMultiScale(
                        gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24)
                    )
                if len(faces) == 0 and profile_cascade is not None:
                    faces = profile_cascade.detectMultiScale(
                        gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24)
                    )

                if len(faces) > 0:
                    best_score = -1.0
                    for (fx, fy, fw, fh) in faces:
                        area = fw * fh
                        fcx = (fx + fw / 2.0) / small_w
                        score = area * (1.0 - 0.35 * abs(fcx - 0.5))
                        if score > best_score:
                            best_score = score
                            target_cx = (fx + fw / 2.0) / scale
                            target_cy = (fy + fh * 0.45) / scale
                elif prev_small_gray is not None:
                    diff = cv2.absdiff(gray, prev_small_gray)
                    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                    moments = cv2.moments(thresh)
                    if moments["m00"] > 25000:
                        mcx = (moments["m10"] / moments["m00"]) / scale
                        mcy = (moments["m01"] / moments["m00"]) / scale
                        target_cx = 0.7 * target_cx + 0.3 * mcx
                        target_cy = 0.7 * target_cy + 0.3 * mcy
                    else:
                        target_cx = 0.92 * target_cx + 0.08 * (src_w / 2.0)
                        target_cy = 0.92 * target_cy + 0.08 * (src_h / 2.0)

                prev_small_gray = gray

            cx = (1.0 - ema_alpha) * cx + ema_alpha * target_cx
            cy = (1.0 - ema_alpha) * cy + ema_alpha * target_cy

            x1 = max(0, min(src_w - crop_w, int(round(cx - crop_w / 2.0))))
            y1 = max(0, min(src_h - crop_h, int(round(cy - crop_h / 2.0))))
            cropped = frame[y1:y1 + crop_h, x1:x1 + crop_w]
            resized = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)

            if proc.stdin:
                proc.stdin.write(resized.tobytes())
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        stderr_data = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(
                f"FFmpeg POV encode error:\n{stderr_data.decode(errors='replace')[-1200:]}"
            )

    return True


# ---------------------------------------------------------------------------
# Catchy ASS Subtitle Generator
# ---------------------------------------------------------------------------

def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs == 100:
        cs = 0
        secs += 1
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def map_words_to_output_timeline(
    segments: List[TranscriptSegment],
    seg_maps: List[OutputSegmentMap],
) -> List[WordTiming]:
    all_words: List[WordTiming] = []
    for s in segments:
        if s.words:
            all_words.extend(s.words)
        else:
            tokens = s.text.split()
            if not tokens:
                continue
            step = (s.end - s.start) / len(tokens)
            for i, tok in enumerate(tokens):
                all_words.append(
                    WordTiming(word=tok, start=s.start + i * step, end=s.start + (i + 1) * step)
                )

    mapped: List[WordTiming] = []
    for sm in seg_maps:
        for w in all_words:
            mid = 0.5 * (w.start + w.end)
            if sm.source_start <= mid <= sm.source_end:
                out_s = sm.output_start + max(0.0, w.start - sm.source_start)
                out_e = sm.output_start + min(
                    sm.source_end - sm.source_start, w.end - sm.source_start
                )
                if out_e > out_s:
                    mapped.append(WordTiming(word=w.word, start=out_s, end=out_e))
    return mapped


def chunk_words(words: List[WordTiming], max_words: int = 3) -> List[List[WordTiming]]:
    chunks: List[List[WordTiming]] = []
    current: List[WordTiming] = []
    for w in words:
        if current:
            gap = w.start - current[-1].end
            prev_word = current[-1].word
            if (
                len(current) >= max_words
                or gap > 0.55
                or prev_word.endswith((".", "?", "!", "…", "—"))
            ):
                chunks.append(current)
                current = []
        current.append(w)
    if current:
        chunks.append(current)
    return chunks


def generate_ass_subtitles(
    ass_path: Path,
    mapped_words: List[WordTiming],
    hook_banner: str,
    width: int,
    height: int,
    aspect: str,
    accent_hex_bgr: str = "66D1FF",
) -> None:
    if aspect == "1:1":
        sub_size, hook_size, margin_v, hook_margin_v = 68, 56, 110, 62
    elif aspect == "9:16":
        sub_size, hook_size, margin_v, hook_margin_v = 76, 60, 220, 175
    else:
        sub_size, hook_size, margin_v, hook_margin_v = 58, 52, 90, 55

    header = f"""[Script Info]
Title: Twilight Zone Clipper Subtitles
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial Black,{sub_size},&H00FFFFFF,&H00{accent_hex_bgr},&H00080808,&H90000000,-1,0,0,0,100,100,1,0,1,5,3,2,60,60,{margin_v},1
Style: Hook,Georgia,{hook_size},&H00{accent_hex_bgr},&H00FFFFFF,&H00000000,&HB0000000,-1,0,0,0,100,100,3,0,1,4,4,8,60,60,{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header.rstrip()]

    if hook_banner.strip():
        banner = escape_ass_text(hook_banner.strip().upper())
        lines.append(
            f"Dialogue: 1,0:00:00.00,0:00:03.20,Hook,,0,0,0,,"
            f"{{\\fad(120,400)\\bord4\\shad4}}{banner}"
        )

    for chunk in chunk_words(mapped_words, max_words=3):
        chunk_end = chunk[-1].end
        for idx, active in enumerate(chunk):
            w_start = active.start
            w_end = chunk[idx + 1].start if idx + 1 < len(chunk) else chunk_end
            if w_end - w_start < 0.04:
                continue
            parts = []
            for j, w in enumerate(chunk):
                clean = escape_ass_text(w.word.upper())
                if j == idx:
                    parts.append(
                        f"{{\\c&H00{accent_hex_bgr}&\\fscx110\\fscy110\\t(0,90,\\fscx100\\fscy100)}}"
                        f"{clean}{{\\c&H00FFFFFF&}}"
                    )
                else:
                    parts.append(clean)
            lines.append(
                f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,"
                f"{' '.join(parts)}"
            )

    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Music & Rendering
# ---------------------------------------------------------------------------

def render_synth_drone(drone_path: Path, duration_sec: float, verbose: bool = False) -> None:
    """Synthesize a mysterious suspense ambient music bed audible on phone speakers."""
    dur = max(6.0, duration_sec + 3.0)
    filter_expr = (
        # Low ominous bass foundation (D2 + slightly detuned D2 for analog warmth)
        f"sine=frequency=73.42:duration={dur}[b1];"
        f"sine=frequency=74.15:duration={dur}[b2];"
        # Audible mid-range dark D-minor / tritone suspense chord (phone-speaker friendly)
        f"sine=frequency=146.83:duration={dur}[m1];"
        f"sine=frequency=220.00:duration={dur},tremolo=f=0.35:d=0.45[m2];"
        f"sine=frequency=233.08:duration={dur},tremolo=f=0.22:d=0.55[m3];"
        f"sine=frequency=349.23:duration={dur},tremolo=f=0.18:d=0.60[m4];"
        f"sine=frequency=415.30:duration={dur},tremolo=f=0.13:d=0.65[m5];"
        # Soft eerie wind/tape atmosphere in audible midrange
        f"anoisesrc=color=pink:amplitude=0.06:duration={dur},bandpass=f=480:w=360[air];"
        f"[b1][b2][m1][m2][m3][m4][m5][air]amix=inputs=8:normalize=0:weights='0.35 0.30 0.28 0.22 0.16 0.14 0.10 0.18',"
        f"lowpass=f=1600,"
        f"aecho=0.8:0.86:420|840:0.35|0.25,"
        f"loudnorm=I=-16:TP=-2.0:LRA=9,"
        f"afade=t=in:st=0:d=1.2,afade=t=out:st={max(0.5, dur - 2.2):.2f}:d=2.2[out]"
    )
    run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-filter_complex", filter_expr,
            "-map", "[out]", "-ar", "48000", "-ac", "2",
            str(drone_path),
        ],
        verbose=verbose,
    )


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return slug[:48] or "clip"


def render_story_cut(
    video_path: Path,
    segments: List[TranscriptSegment],
    cut: StoryCutPlan,
    output_path: Path,
    aspect: str = "9:16",
    framing: str = "blur_square",
    music_path: Optional[Path] = None,
    music_volume: float = 0.30,
    synth_drone: bool = False,
    enhance_bw: bool = True,
    vignette: bool = True,
    verbose: bool = False,
) -> None:
    width, height = get_dimensions(aspect)

    with tempfile.TemporaryDirectory(prefix="tz_clipper_") as tmp:
        tmp_dir = Path(tmp)
        part_files: List[Path] = []
        seg_maps: List[OutputSegmentMap] = []
        running_t = 0.0

        for idx, beat in enumerate(cut.beats):
            dur = round(beat.end_sec - beat.start_sec, 3)
            part_path = tmp_dir / f"beat_{idx:02d}.mp4"

            used_focus = False
            if framing == "blur_square":
                sq_size = min(width, height)
                fg_path = tmp_dir / f"beat_{idx:02d}_fg1x1.mp4"
                fg_ok = extract_pov_tracked_beat(
                    video_path=video_path,
                    start_sec=beat.start_sec,
                    dur_sec=dur,
                    part_path=fg_path,
                    out_w=sq_size,
                    out_h=sq_size,
                    enhance_bw=enhance_bw,
                    vignette=vignette,
                    verbose=verbose,
                )
                if not fg_ok:
                    fg_vf = (
                        f"scale={sq_size}:{sq_size}:force_original_aspect_ratio=increase,"
                        f"crop={sq_size}:{sq_size}"
                    )
                    if enhance_bw:
                        fg_vf += ",hue=s=0,eq=contrast=1.12:brightness=0.01"
                    if vignette:
                        fg_vf += ",vignette=PI/4.5"
                    fg_vf += ",setsar=1,fps=30,format=yuv420p"
                    run_ffmpeg(
                        [
                            "ffmpeg", "-y",
                            "-ss", f"{beat.start_sec:.3f}", "-t", f"{dur:.3f}",
                            "-i", str(video_path),
                            "-vf", fg_vf,
                            "-af", (
                                f"highpass=f=85,"
                                f"afade=t=in:st=0:d=0.08,"
                                f"afade=t=out:st={max(0.05, dur - 0.12):.3f}:d=0.12"
                            ),
                            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                            str(fg_path),
                        ],
                        verbose=verbose,
                    )

                bg_vf = (
                    f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
                    f"crop={width}:{height},boxblur=28:5,"
                    f"eq=brightness=-0.22:contrast=1.08"
                )
                if enhance_bw:
                    bg_vf += ",hue=s=0"
                bg_vf += "[bg];[1:v]scale={sq}:{sq}[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=30,format=yuv420p[vout]".format(sq=sq_size)
                run_ffmpeg(
                    [
                        "ffmpeg", "-y",
                        "-ss", f"{beat.start_sec:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(video_path),
                        "-i", str(fg_path),
                        "-filter_complex", bg_vf,
                        "-map", "[vout]", "-map", "1:a:0",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                        "-shortest",
                        str(part_path),
                    ],
                    verbose=verbose,
                )
                used_focus = True
            elif framing == "focus":
                used_focus = extract_pov_tracked_beat(
                    video_path=video_path,
                    start_sec=beat.start_sec,
                    dur_sec=dur,
                    part_path=part_path,
                    out_w=width,
                    out_h=height,
                    enhance_bw=enhance_bw,
                    vignette=vignette,
                    verbose=verbose,
                )

            if not used_focus:
                extras = []
                if enhance_bw:
                    extras.append("hue=s=0,eq=contrast=1.12:brightness=0.01")
                if vignette:
                    extras.append("vignette=PI/4.5")
                extras.append("setsar=1,fps=30,format=yuv420p")

                if framing == "blur":
                    v_chain = (
                        f"[0:v]split[bg][fg];"
                        f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
                        f"crop={width}:{height},boxblur=26:4,eq=brightness=-0.18:contrast=1.1[bg2];"
                        f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease[fg2];"
                        f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2,{','.join(extras)}[vout]"
                    )
                    a_chain = (
                        f"[0:a]highpass=f=85,"
                        f"afade=t=in:st=0:d=0.08,"
                        f"afade=t=out:st={max(0.05, dur - 0.12):.3f}:d=0.12[aout]"
                    )
                    cmd = [
                        "ffmpeg", "-y",
                        "-ss", f"{beat.start_sec:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(video_path),
                        "-filter_complex", f"{v_chain};{a_chain}",
                        "-map", "[vout]", "-map", "[aout]",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                        str(part_path),
                    ]
                else:
                    vf = ",".join([
                        f"scale={width}:{height}:force_original_aspect_ratio=increase",
                        f"crop={width}:{height}",
                        *extras,
                    ])
                    cmd = [
                        "ffmpeg", "-y",
                        "-ss", f"{beat.start_sec:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(video_path),
                        "-vf", vf,
                        "-af", (
                            f"highpass=f=85,"
                            f"afade=t=in:st=0:d=0.08,"
                            f"afade=t=out:st={max(0.05, dur - 0.12):.3f}:d=0.12"
                        ),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                        str(part_path),
                    ]
                run_ffmpeg(cmd, verbose=verbose)

            actual_dur = get_media_duration(part_path)
            part_files.append(part_path)
            seg_maps.append(
                OutputSegmentMap(
                    source_start=beat.start_sec,
                    source_end=beat.end_sec,
                    output_start=running_t,
                    role=beat.role,
                )
            )
            running_t += actual_dur

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in part_files) + "\n",
            encoding="utf-8",
        )
        base_video = tmp_dir / "base_story.mp4"
        run_ffmpeg(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(base_video)],
            verbose=verbose,
        )
        total_dur = get_media_duration(base_video)

        mapped_words = map_words_to_output_timeline(segments, seg_maps)
        ass_path = tmp_dir / "captions.ass"
        generate_ass_subtitles(
            ass_path=ass_path,
            mapped_words=mapped_words,
            hook_banner=cut.hook_banner,
            width=width,
            height=height,
            aspect=aspect,
        )

        active_music = music_path
        if active_music is None and synth_drone:
            drone_path = tmp_dir / "tz_drone.wav"
            render_synth_drone(drone_path, total_dur, verbose=verbose)
            active_music = drone_path

        output_path.parent.mkdir(parents=True, exist_ok=True)
        ass_escaped = ass_path.as_posix().replace(":", "\\:")

        if active_music:
            filter_complex = (
                f"[0:v]subtitles='{ass_escaped}',"
                f"fade=t=in:st=0:d=0.3,fade=t=out:st={max(0.5, total_dur - 0.8):.2f}:d=0.8[vout];"
                f"[0:a]loudnorm=I=-15:TP=-1.5:LRA=10[dlg];"
                f"[1:a]aloop=loop=-1:size=2e+09,atrim=0:{total_dur:.3f},"
                f"volume={music_volume:.2f},"
                f"afade=t=in:st=0:d=1.0,afade=t=out:st={max(0.5, total_dur - 1.5):.2f}:d=1.5[bg];"
                f"[dlg]asplit=2[dlg_sc][dlg_mix];"
                f"[bg][dlg_sc]sidechaincompress=threshold=0.05:ratio=3.5:attack=60:release=500[bg_ducked];"
                f"[dlg_mix][bg_ducked]amix=inputs=2:duration=first:normalize=0:dropout_transition=2,"
                f"alimiter=limit=0.95[aout]"
            )
            cmd = [
                "ffmpeg", "-y",
                "-i", str(base_video), "-i", str(active_music),
                "-filter_complex", filter_complex,
                "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                "-c:a", "aac", "-b:a", "192k",
                "-t", "98.5",
                "-movflags", "+faststart", str(output_path),
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(base_video),
                "-vf", (
                    f"subtitles='{ass_escaped}',"
                    f"fade=t=in:st=0:d=0.3,fade=t=out:st={max(0.5, total_dur - 0.8):.2f}:d=0.8"
                ),
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                "-c:a", "aac", "-b:a", "192k",
                "-t", "98.5",
                "-movflags", "+faststart", str(output_path),
            ]

        print(f"[render] Exporting: {output_path.name} ({width}x{height}, {total_dur:.1f}s)")
        run_ffmpeg(cmd, verbose=verbose)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Twilight Zone Clipper — Ranked Top-10 1:1 POV-tracked clips (no TTS)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--links-file", type=Path, help="Path to archive_links.txt queue file.")
    src.add_argument("--archive-org", action="store_true", help="Auto-search Archive.org.")
    src.add_argument("--youtube-url", type=str, help="YouTube URL to download via yt-dlp.")
    src.add_argument("--input", type=Path, help="Path to a local episode video.")
    src.add_argument("--episodes-dir", type=Path, help="Directory of local episodes.")

    parser.add_argument("--archive-query", type=str, default=DEFAULT_ARCHIVE_QUERY)
    parser.add_argument("--state-file", type=Path, default=Path("state/processed.json"))
    parser.add_argument("--download-dir", type=Path, default=Path("downloads"))
    parser.add_argument("--output-dir", type=Path, default=Path("clips_output"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".tz_cache"))
    parser.add_argument(
        "--num-cuts",
        type=int,
        default=15,
        help="How many candidate story cuts to generate and rate before selecting the top K.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Keep & render only the top K highest-rated cuts (default: 10).",
    )
    parser.add_argument("--min-duration", type=int, default=0, help="0 = no minimum limit.")
    parser.add_argument("--max-duration", type=int, default=98, help="Hard max duration in seconds (default: 98, strictly under 99s).")
    parser.add_argument("--min-score", type=float, default=6.5, help="Minimum overall score (1-10) required for extra clips (default: 6.5).")

    parser.add_argument("--aspect", choices=["1:1", "9:16", "16:9"], default="9:16")
    parser.add_argument("--framing", choices=["blur_square", "focus", "blur", "crop"], default="blur_square")
    parser.add_argument("--no-bw", action="store_true")
    parser.add_argument("--no-vignette", action="store_true")

    music_grp = parser.add_mutually_exclusive_group()
    music_grp.add_argument("--music", type=Path)
    music_grp.add_argument("--music-dir", type=Path)

    parser.add_argument("--music-volume", type=float, default=0.30)
    parser.add_argument("--synth-drone", action="store_true", default=True)
    parser.add_argument("--no-music", action="store_true", help="Disable background music completely.")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_binary("ffmpeg")
    require_binary("ffprobe")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sources: List[Tuple[Path, Optional[str], str]] = []
    if args.links_file:
        ep_path, state_key, title = fetch_next_from_links_file(
            links_file=args.links_file,
            download_dir=args.download_dir,
            state_file=args.state_file,
        )
        sources.append((ep_path, state_key, title))
    elif args.archive_org:
        ep_path, identifier, title = fetch_next_archive_org_episode(
            query=args.archive_query,
            download_dir=args.download_dir,
            state_file=args.state_file,
        )
        sources.append((ep_path, identifier, title))
    elif args.youtube_url:
        ep_path = download_youtube_video(args.youtube_url, args.download_dir)
        sources.append((ep_path, None, ep_path.name))
    elif args.input:
        if not args.input.exists():
            sys.exit(f"Error: File not found: {args.input}")
        sources.append((args.input.resolve(), None, args.input.name))
    elif args.episodes_dir:
        if not args.episodes_dir.is_dir():
            sys.exit(f"Error: Directory not found: {args.episodes_dir}")
        for p in sorted(args.episodes_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                sources.append((p.resolve(), None, p.name))

    for ep_path, state_key, display_title in sources:
        print(f"\n=== Processing: {display_title} ({ep_path.name}) ===")
        duration = get_media_duration(ep_path)
        segments = transcribe_episode(ep_path, args.cache_dir, model_size=args.whisper_model)
        if not segments:
            if state_key:
                save_processed_id(args.state_file, state_key)
            continue

        plan = plan_story_cuts(
            episode_name=display_title,
            duration_sec=duration,
            segments=segments,
            num_candidates=args.num_cuts,
            top_k=args.top_k,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            model_name=args.model,
            min_score=args.min_score,
        )

        plan_file = args.output_dir / f"{ep_path.stem}.story_plan.json"
        plan_file.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

        # Write readable rankings leaderboard
        rank_lines = [f"TOP {len(plan.cuts)} CLIPS — {display_title}\n"]
        if plan.episode_summary.strip():
            rank_lines.append(f"EPISODE SUMMARY:\n{plan.episode_summary.strip()}\n")
        for rank, cut in enumerate(plan.cuts, start=1):
            label = "FULL SUMMARY" if cut.cut_type == "full_summary" else "RELATED PLOT"
            rank_lines.append(
                f"#{rank:02d} [{label}] | Score: {cut.overall_score:.2f}/10 "
                f"(Story {cut.story_score:.1f} | Coherence {cut.coherence_score:.1f} | "
                f"Twist {cut.twist_score:.1f} | Hook {cut.hook_score:.1f} | Pacing {cut.pacing_score:.1f})\n"
                f"     Title: {cut.title} ({cut.target_duration_sec:.1f}s)\n"
                f"     Why:   {cut.rating_reason}\n"
            )
        rankings_file = args.output_dir / f"{ep_path.stem}.rankings.txt"
        rankings_file.write_text("\n".join(rank_lines), encoding="utf-8")
        print("\n" + "\n".join(rank_lines))

        for rank, cut in enumerate(plan.cuts, start=1):
            if args.plan_only:
                continue

            music_track = pick_music_track(args.music, args.music_dir)
            out_name = f"rank{rank:02d}_score{cut.overall_score:.1f}_{slugify(cut.title)}.mp4"
            out_path = args.output_dir / out_name

            render_story_cut(
                video_path=ep_path,
                segments=segments,
                cut=cut,
                output_path=out_path,
                aspect=args.aspect,
                framing=args.framing,
                music_path=None if args.no_music else music_track,
                music_volume=args.music_volume,
                synth_drone=(not args.no_music and args.synth_drone),
                enhance_bw=not args.no_bw,
                vignette=not args.no_vignette,
                verbose=args.verbose,
            )

            cut_label = "FULL SUMMARY" if cut.cut_type == "full_summary" else "RELATED PLOT"
            out_path.with_suffix(".caption.txt").write_text(
                f"RANK: #{rank} [{cut_label}] (Score: {cut.overall_score:.2f}/10)\n"
                f"SCORES: Story {cut.story_score:.1f} | Coherence {cut.coherence_score:.1f} | "
                f"Twist {cut.twist_score:.1f} | Hook {cut.hook_score:.1f} | Pacing {cut.pacing_score:.1f}\n"
                f"REASON: {cut.rating_reason}\n"
                f"SOURCE: {display_title}\n"
                f"TITLE: {cut.title}\n"
                f"HOOK BANNER: {cut.hook_banner}\n"
                f"STORY ARC: {cut.concept_summary}\n\n"
                f"{cut.caption}\n",
                encoding="utf-8",
            )

        if state_key:
            save_processed_id(args.state_file, state_key)
            print(f"[state] Marked '{state_key}' as processed in {args.state_file}")
            if args.links_file:
                prune_completed_links(args.links_file, args.state_file)


if __name__ == "__main__":
    main()
