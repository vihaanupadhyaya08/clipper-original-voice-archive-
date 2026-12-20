#!/usr/bin/env python3
"""
YouTube Auto-Uploader & Daily Scheduler (3:00 PM IST / 09:30 UTC)

Reads every ranked MP4 in --clips-dir (sorted by filename: rank01_, rank02_, ...),
parses its matching .caption.txt for title/description/hashtags, uploads it via
the YouTube Data API v3, and schedules each video for 3:00 PM IST on consecutive days.

Tracks the last scheduled date in state/youtube_schedule.json so future runs
never double-book the same day.

Required Environment Variables (add as GitHub Actions Secrets):
    YOUTUBE_CLIENT_ID
    YOUTUBE_CLIENT_SECRET
    YOUTUBE_REFRESH_TOKEN
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Tuple

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

IST = timezone(timedelta(hours=5, minutes=30))
TOKEN_URI = "https://oauth2.googleapis.com/token"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def get_youtube_service():
    client_id = os.environ.get("YOUTUBE_CLIENT_ID")
    client_secret = os.environ.get("YOUTUBE_CLIENT_SECRET")
    refresh_token = os.environ.get("YOUTUBE_REFRESH_TOKEN")

    missing = [
        name for name, val in [
            ("YOUTUBE_CLIENT_ID", client_id),
            ("YOUTUBE_CLIENT_SECRET", client_secret),
            ("YOUTUBE_REFRESH_TOKEN", refresh_token),
        ]
        if not val
    ]
    if missing:
        sys.exit(f"Error: Missing YouTube secret(s): {', '.join(missing)}")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri=TOKEN_URI,
        client_id=client_id,
        client_secret=client_secret,
        scopes=SCOPES,
    )
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def parse_caption_file(caption_path: Path, fallback_stem: str) -> Tuple[str, str]:
    title = fallback_stem.replace("_", " ").title()
    description = ""
    if not caption_path.exists():
        return f"{title[:90]} #shorts", "#shorts #classic #suspense"

    raw = caption_path.read_text(encoding="utf-8")
    m_title = re.search(r"^TITLE:\s*(.+)$", raw, flags=re.MULTILINE)
    if m_title:
        title = m_title.group(1).strip()

    # Use the social caption section (after blank line) as the YouTube description
    if "\n\n" in raw:
        description = raw.split("\n\n", 1)[1].strip()
    else:
        description = raw.strip()

    if "#shorts" not in title.lower():
        title = f"{title[:90]} #Shorts"
    if "#shorts" not in description.lower():
        description = f"{description}\n\n#Shorts"

    return title[:100], description[:4900]


def load_last_scheduled(state_file: Path) -> datetime | None:
    if not state_file.exists():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        iso = data.get("last_publish_utc")
        if iso:
            return datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except (json.JSONDecodeError, ValueError):
        return None
    return None


def save_last_scheduled(state_file: Path, dt_utc: datetime, last_video_id: str) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(
        json.dumps(
            {
                "last_publish_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "last_publish_ist": dt_utc.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                "last_video_id": last_video_id,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def next_daily_slot_utc(
    last_scheduled_utc: datetime | None,
    hour_ist: int = 15,
    minute_ist: int = 0,
) -> datetime:
    now_ist = datetime.now(IST)
    today_slot_ist = now_ist.replace(hour=hour_ist, minute=minute_ist, second=0, microsecond=0)

    # Start at least 15 minutes in the future so YouTube accepts publishAt
    if today_slot_ist <= now_ist + timedelta(minutes=15):
        candidate_ist = today_slot_ist + timedelta(days=1)
    else:
        candidate_ist = today_slot_ist

    if last_scheduled_utc is not None:
        after_last_ist = last_scheduled_utc.astimezone(IST).replace(
            hour=hour_ist, minute=minute_ist, second=0, microsecond=0
        ) + timedelta(days=1)
        if after_last_ist > candidate_ist:
            candidate_ist = after_last_ist

    return candidate_ist.astimezone(timezone.utc)


def upload_scheduled_video(
    youtube,
    video_path: Path,
    title: str,
    description: str,
    publish_at_utc: datetime,
    category_id: str = "24",  # Entertainment
) -> str:
    body = {
        "snippet": {
            "title": title,
            "description": description,
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": "private",
            "publishAt": publish_at_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=-1, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _status, response = request.next_chunk()
    return str(response["id"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload ranked MP4 clips to YouTube and schedule 1 per day at 3:00 PM IST."
    )
    parser.add_argument("--clips-dir", type=Path, default=Path("clips_output"))
    parser.add_argument("--schedule-state", type=Path, default=Path("state/youtube_schedule.json"))
    parser.add_argument("--hour-ist", type=int, default=15, help="Hour in IST (default: 15 = 3 PM)")
    parser.add_argument("--minute-ist", type=int, default=0, help="Minute in IST (default: 0)")
    parser.add_argument("--dry-run", action="store_true", help="Print schedule without uploading.")
    args = parser.parse_args()

    videos = sorted(args.clips_dir.glob("*.mp4"))
    if not videos:
        print(f"[youtube] No MP4 clips found in {args.clips_dir}. Nothing to upload.")
        return

    youtube = None if args.dry_run else get_youtube_service()
    last_dt = load_last_scheduled(args.schedule_state)

    for vid in videos:
        caption_file = vid.with_suffix(".caption.txt")
        title, description = parse_caption_file(caption_file, vid.stem)
        slot_utc = next_daily_slot_utc(last_dt, hour_ist=args.hour_ist, minute_ist=args.minute_ist)
        slot_ist_str = slot_utc.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")

        if args.dry_run:
            print(f"[dry-run] Would upload '{vid.name}' -> '{title}' | Schedule: {slot_ist_str}")
            last_dt = slot_utc
            continue

        print(f"[youtube] Uploading '{vid.name}' -> '{title}' | Scheduled: {slot_ist_str}")
        video_id = upload_scheduled_video(youtube, vid, title, description, slot_utc)
        print(f"[youtube] Uploaded! Video ID: {video_id}")
        save_last_scheduled(args.schedule_state, slot_utc, video_id)
        last_dt = slot_utc


if __name__ == "__main__":
    main()
