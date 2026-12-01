"""Export and import of the music catalog snapshot.

The snapshot is a gzip-compressed JSON Lines file with the catalog songs (title, artist, genres), their audio features,
the 1280-dimensional Discogs-EffNet embeddings and the external links. It contains no user data (no accounts,
ratings, playlists or tokens), so it can be committed to the repository. On an empty database the application loads
it instead of rebuilding the catalog from the MTG-Jamendo files, which takes hours.

Export (from the project root, with an existing music.db):
    python -m backend.scripts.catalog_snapshot export
"""
import gzip
import json
import os
import sys
from pathlib import Path

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.database import SessionLocal  # noqa: E402
from backend.models.song import (  # noqa: E402
    AudioFeatures, ExternalLink, PlatformNameEnum, Song, SourceTypeEnum,
)

SNAPSHOT_PATH = Path(project_root) / "catalog_seed" / "catalog_snapshot.jsonl.gz"
FORMAT_VERSION = 1

SONG_FIELDS = ["mbid", "title", "artist_name", "album_name", "genre", "genre_family", "raw_genres",
               "genre_confidence", "genre_variant_count", "cluster_id", "release_year", "duration_ms"]
FEATURE_FIELDS = ["tempo", "energy", "danceability", "valence", "acousticness", "loudness",
                  "spectral_centroid", "spectral_bandwidth"]
LINK_FIELDS = ["external_url", "external_id", "link_is_valid"]


def _round_vector(vec, digits=5):
    return [round(float(x), digits) for x in vec] if vec else None


def export_snapshot(path: Path = SNAPSHOT_PATH) -> int:
    db = SessionLocal()
    try:
        # only the catalog songs (not user uploads) that have an embedding and at least one valid link
        songs = (
            db.query(Song)
            .join(AudioFeatures, AudioFeatures.song_id == Song.id)
            .filter(Song.source_type == SourceTypeEnum.static)
            .order_by(Song.id)
            .all()
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as out:
            out.write(json.dumps({"format_version": FORMAT_VERSION}) + "\n")
            for s in songs:
                f = s.features
                emb = f.embedding_vector if f else None
                if not emb:
                    continue
                links = [l for l in s.external_links if l.link_is_valid is not False]
                if not links:
                    continue
                rec = {
                    "song": {k: getattr(s, k) for k in SONG_FIELDS},
                    "features": {**{k: getattr(f, k) for k in FEATURE_FIELDS},
                                 "mfcc_vector": _round_vector(f.mfcc_vector),
                                 "embedding_vector": _round_vector(emb)},
                    "links": [{"platform": l.platform_name.value, **{k: getattr(l, k) for k in LINK_FIELDS}}
                              for l in links],
                }
                out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
        print(f"Exported {count} songs to {path} ({path.stat().st_size / 1e6:.1f} MB)")
        return count
    finally:
        db.close()


def import_snapshot(path: Path = SNAPSHOT_PATH) -> int:
    db = SessionLocal()
    count = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            header = json.loads(fh.readline())
            if header.get("format_version") != FORMAT_VERSION:
                raise ValueError(f"Unsupported snapshot format: {header}")
            batch = []
            for line in fh:
                batch.append(json.loads(line))
                if len(batch) >= 500:
                    count += _insert_batch(db, batch)
                    batch = []
            if batch:
                count += _insert_batch(db, batch)
        db.commit()
        print(f"Imported {count} catalog songs from the snapshot.")
        return count
    finally:
        db.close()


def _insert_batch(db, batch) -> int:
    songs = []
    for rec in batch:
        s = Song(**rec["song"], source_type=SourceTypeEnum.static)
        s.features = AudioFeatures(**rec["features"])
        for l in rec["links"]:
            s.external_links.append(ExternalLink(
                platform_name=PlatformNameEnum(l["platform"]),
                external_url=l["external_url"],
                external_id=l.get("external_id"),
                link_is_valid=l.get("link_is_valid"),
            ))
        songs.append(s)
    db.add_all(songs)
    db.flush()
    return len(songs)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "export"
    if cmd == "export":
        export_snapshot()
    elif cmd == "import":
        import_snapshot()
    else:
        raise SystemExit("usage: python -m backend.scripts.catalog_snapshot [export|import]")
