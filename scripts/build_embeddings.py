
"""Phase 5: Generate, checkpoint, and resume Gemini SEC embeddings."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finscope import config  # noqa: E402


MODEL = "gemini-embedding-001"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

INPUT_FILE = config.DATA_PROCESSED / "chunks.parquet"
OUTPUT_FILE = config.DATA_PROCESSED / "embeddings.npy"
MANIFEST_FILE = config.DATA_PROCESSED / "embeddings_manifest.json"

CHECKPOINT_FILE = (
    config.DATA_PROCESSED / "embeddings_checkpoint.npz"
)

DEFAULT_BATCH_SIZE = 8
MAX_RETRIES = 6
DEFAULT_PAUSE = 2.0
EXPECTED_DIMENSIONS = 3072


def save_checkpoint(vectors, chunk_ids):
    """Atomically save completed vectors and their exact chunk ordering."""

    temporary_file = CHECKPOINT_FILE.with_name(
        CHECKPOINT_FILE.name + ".tmp"
    )

    with open(temporary_file, "wb") as file:
        np.savez_compressed(
            file,
            vectors=np.asarray(vectors, dtype=np.float32),
            chunk_ids=np.asarray(chunk_ids, dtype=str),
            model=np.asarray(MODEL),
        )

    temporary_file.replace(CHECKPOINT_FILE)


def load_checkpoint(expected_chunk_ids):
    """Load a checkpoint only when it matches the current dataset."""

    if not CHECKPOINT_FILE.exists():
        return [], 0

    print("Found an existing embedding checkpoint. Checking it...")

    try:
        with np.load(CHECKPOINT_FILE, allow_pickle=False) as saved:
            vectors = saved["vectors"]
            saved_ids = saved["chunk_ids"].tolist()
            saved_model = str(saved["model"].item())

        if saved_model != MODEL:
            raise RuntimeError(
                "Checkpoint uses a different embedding model. "
                "Use --reset to start a new build."
            )

        if len(saved_ids) > len(expected_chunk_ids):
            raise RuntimeError(
                "Checkpoint contains more chunks than the current dataset."
            )

        if saved_ids != expected_chunk_ids[:len(saved_ids)]:
            raise RuntimeError(
                "Checkpoint chunk ordering does not match the dataset. "
                "Use --reset to start a new build."
            )

        if vectors.ndim != 2 or vectors.shape[0] != len(saved_ids):
            raise RuntimeError("Checkpoint vector shape is invalid.")

        if vectors.shape[1] != EXPECTED_DIMENSIONS:
            raise RuntimeError("Checkpoint embedding dimension is invalid.")

        if not np.isfinite(vectors).all():
            raise RuntimeError("Checkpoint contains invalid values.")

        print(
            f"Resuming from {len(saved_ids)}/{len(expected_chunk_ids)} "
            "completed chunks."
        )

        return vectors.tolist(), len(saved_ids)

    except (KeyError, ValueError, OSError) as exc:
        raise RuntimeError(
            f"Could not read checkpoint: {exc}. "
            "Use --reset to start again."
        ) from exc


def retry_delay(response, attempt):
    """Use server-provided retry information when available."""

    delay = min(15 * (2 ** attempt), 180)

    if response is None:
        return delay

    retry_after = response.headers.get("Retry-After")

    if retry_after:
        try:
            delay = max(delay, float(retry_after))
        except ValueError:
            pass

    try:
        data = response.json()
        details = data.get("error", {}).get("details", [])

        for detail in details:
            retry_delay_value = detail.get("retryDelay")

            if retry_delay_value and retry_delay_value.endswith("s"):
                seconds = float(retry_delay_value[:-1])
                delay = max(delay, seconds)

    except (ValueError, TypeError, AttributeError):
        pass

    return min(delay, 600)


def embed_batch(texts, session):
    """Generate embeddings and display the full Google quota error."""

    url = f"{BASE_URL}/models/{MODEL}:batchEmbedContents"

    body = {
        "requests": [
            {
                "model": f"models/{MODEL}",
                "content": {"parts": [{"text": text}]},
                "taskType": "RETRIEVAL_DOCUMENT",
            }
            for text in texts
        ]
    }

    for attempt in range(MAX_RETRIES):

        try:
            response = session.post(
                url,
                json=body,
                timeout=120,
            )

            if response.status_code == 200:
                result = response.json()
                embeddings = result.get("embeddings", [])

                if len(embeddings) != len(texts):
                    raise RuntimeError(
                        f"Expected {len(texts)} embeddings, "
                        f"received {len(embeddings)}."
                    )

                vectors = [
                    item["values"] for item in embeddings
                ]

                array = np.asarray(vectors, dtype=np.float32)

                if array.shape != (
                    len(texts),
                    EXPECTED_DIMENSIONS,
                ):
                    raise RuntimeError(
                        f"Unexpected embedding shape: {array.shape}"
                    )

                if not np.isfinite(array).all():
                    raise RuntimeError(
                        "API returned non-finite embedding values."
                    )

                return vectors

            # Stop immediately on HTTP 429.
            # We need to inspect Google's actual quota explanation.
            if response.status_code == 429:
                raise RuntimeError(
                    "\nGemini API returned HTTP 429.\n"
                    "Google's full response:\n"
                    f"{response.text[:3000]}\n"
                    "Retry-After header: "
                    f"{response.headers.get('Retry-After', 'Not provided')}"
                )

            if response.status_code not in (
                500, 502, 503, 504
            ):
                raise RuntimeError(
                    f"Gemini API error {response.status_code}: "
                    f"{response.text[:1500]}"
                )

            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    f"Gemini returned HTTP {response.status_code} "
                    f"after {MAX_RETRIES} attempts.\n"
                    f"API response: {response.text[:1500]}"
                )

            wait = retry_delay(response, attempt)

            print(
                f"  API returned HTTP {response.status_code}. "
                f"Waiting {wait:.0f}s before retry "
                f"{attempt + 2}/{MAX_RETRIES}..."
            )

            time.sleep(wait)

        except requests.RequestException as exc:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    f"Embedding request failed after retries: {exc}"
                ) from exc

            wait = retry_delay(None, attempt)

            print(
                f"  Network error: {exc}. "
                f"Retrying in {wait:.0f}s..."
            )

            time.sleep(wait)

    raise RuntimeError("Maximum embedding retries exceeded.")


def write_final_files(vectors, chunk_ids):
    """Validate and atomically write final embeddings and manifest."""

    embeddings = np.asarray(vectors, dtype=np.float32)

    if embeddings.shape != (
        len(chunk_ids),
        EXPECTED_DIMENSIONS,
    ):
        raise RuntimeError(
            f"Final embedding shape is invalid: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise RuntimeError("Final embeddings contain invalid values.")

    temporary_file = OUTPUT_FILE.with_name(
        OUTPUT_FILE.name + ".tmp"
    )

    with open(temporary_file, "wb") as file:
        np.save(file, embeddings)

    temporary_file.replace(OUTPUT_FILE)

    manifest = {
        "model": MODEL,
        "task_type": "RETRIEVAL_DOCUMENT",
        "dimensions": int(embeddings.shape[1]),
        "row_count": int(embeddings.shape[0]),
        "source_file": INPUT_FILE.name,
        "embedding_file": OUTPUT_FILE.name,
        "chunk_ids": chunk_ids,
    }

    temporary_manifest = MANIFEST_FILE.with_name(
        MANIFEST_FILE.name + ".tmp"
    )

    with open(
        temporary_manifest, "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=2)

    temporary_manifest.replace(MANIFEST_FILE)


def main():
    parser = argparse.ArgumentParser(
        description="Build resumable Gemini SEC embeddings."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Passages per API request (default: 8).",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for a small test.",
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=DEFAULT_PAUSE,
        help="Seconds to wait between successful batches.",
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the checkpoint and start from zero.",
    )

    args = parser.parse_args()

    if not config.GEMINI_API_KEY:
        sys.exit("GEMINI_API_KEY is missing from .env.")

    if not 1 <= args.batch_size <= 100:
        sys.exit("--batch-size must be between 1 and 100.")

    if args.pause < 0:
        sys.exit("--pause cannot be negative.")

    if args.limit is not None and args.limit < 1:
        sys.exit("--limit must be greater than zero.")

    if not INPUT_FILE.exists():
        sys.exit(f"Input dataset not found: {INPUT_FILE}")

    print("Loading SEC filing chunks...")

    df = pd.read_parquet(INPUT_FILE)

    required = {"chunk_id", "text"}
    missing = required - set(df.columns)

    if missing:
        sys.exit(f"Missing required columns: {sorted(missing)}")

    if args.limit is not None:
        df = df.head(args.limit).copy()

    df = df.reset_index(drop=True)

    texts = df["text"].fillna("").astype(str).tolist()
    chunk_ids = df["chunk_id"].astype(str).tolist()

    if not texts:
        sys.exit("No chunks found.")

    if len(set(chunk_ids)) != len(chunk_ids):
        sys.exit("Duplicate chunk IDs found. Check chunks.parquet.")

    if any(not text.strip() for text in texts):
        sys.exit("Empty chunk text found.")

    if args.reset:
        if CHECKPOINT_FILE.exists():
            CHECKPOINT_FILE.unlink()

        print("Existing checkpoint cleared.")

    all_vectors, completed = load_checkpoint(chunk_ids)

    print(f"Chunks to embed: {len(texts)}")
    print(f"Already completed: {completed}")
    print(f"Remaining: {len(texts) - completed}")
    print(f"Embedding model: {MODEL}")
    print(f"Batch size: {args.batch_size}")

    if completed == len(texts):
        print("All chunks already embedded. Writing final files...")
        write_final_files(all_vectors, chunk_ids)
        CHECKPOINT_FILE.unlink(missing_ok=True)
        print("Final embedding files created successfully.")
        return

    session = requests.Session()

    session.headers.update({
        "x-goog-api-key": config.GEMINI_API_KEY,
        "Content-Type": "application/json",
    })

    total_batches = (
        len(texts) + args.batch_size - 1
    ) // args.batch_size

    start = time.time()
    batch_number = completed // args.batch_size + 1

    try:
        for start_index in range(completed, len(texts), args.batch_size):

            batch_texts = texts[
                start_index:start_index + args.batch_size
            ]

            vectors = embed_batch(batch_texts, session)

            all_vectors.extend(vectors)

            # Save immediately after each successful batch.
            save_checkpoint(
                all_vectors,
                chunk_ids[:len(all_vectors)]
            )

            print(
                f"  Completed batch {batch_number}/{total_batches} "
                f"({len(all_vectors)}/{len(texts)} chunks)"
            )

            batch_number += 1

            if len(all_vectors) < len(texts):
                time.sleep(args.pause)

    finally:
        session.close()

    write_final_files(all_vectors, chunk_ids)

    # Delete checkpoint only after final files are safely written.
    CHECKPOINT_FILE.unlink(missing_ok=True)

    print("\nEmbedding generation completed successfully.")
    print(
        f"Embedding shape: ({len(all_vectors)}, "
        f"{EXPECTED_DIMENSIONS})"
    )
    print(f"Saved vectors: {OUTPUT_FILE}")
    print(f"Saved manifest: {MANIFEST_FILE}")
    print(f"Time taken: {time.time() - start:.1f} seconds")


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)

        print(
            "Any successfully checkpointed batches have been preserved.",
            file=sys.stderr,
        )

        sys.exit(1)
