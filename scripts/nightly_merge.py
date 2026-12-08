#!/usr/bin/env python3
"""
Nightly merge of archived customer identities.

Loads all archived customers, computes pairwise embedding distances,
and merges customers that are likely the same person (distance < threshold).

Usage:
    python scripts/nightly_merge.py [--threshold 0.40] [--dry-run]

Run via cron or systemd timer:
    0 3 * * * cd /path/to/unbreakable-eye && python scripts/nightly_merge.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from loguru import logger

from src.core.database import (
    get_archived_customers,
    get_connection,
    merge_archived_customers,
)


def compute_pairwise_distances(customers: list[dict]) -> np.ndarray:
    """Compute L2 distance matrix between all customer centroids."""
    if len(customers) < 2:
        return np.array([[]])

    centroids = np.stack([c["centroid"] for c in customers])
    # Normalize
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / (norms + 1e-8)

    # Pairwise L2 distance
    dists = np.linalg.norm(centroids[:, None] - centroids[None, :], axis=2)
    return dists


def find_merge_pairs(dists: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """
    Find pairs of customers to merge.
    Returns list of (keep_id, merge_id) — merge the smaller into the larger.
    Uses greedy matching: sort by distance, merge closest first,
    skip already-merged customers.
    """
    n = dists.shape[0]
    merged = set()
    pairs = []

    # Get all pairwise distances (upper triangle only)
    iu = np.triu_indices(n, k=1)
    distances = dists[iu]
    pairs_idx = list(zip(iu[0], iu[1]))

    # Sort by distance (closest first)
    sorted_pairs = sorted(zip(distances, pairs_idx), key=lambda x: x[0])

    for dist, (i, j) in sorted_pairs:
        if dist > threshold:
            break
        if i in merged or j in merged:
            continue
        pairs.append((i, j, float(dist)))
        merged.add(i)
        merged.add(j)

    return pairs


def main():
    parser = argparse.ArgumentParser(description="Nightly merge of archived customers")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.40,
        help="Max L2 distance to consider two customers as the same person",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show what would be merged without actually merging"
    )
    args = parser.parse_args()

    logger.info("Nightly merge starting...")

    with get_connection() as conn:
        customers = get_archived_customers(conn, limit=5000)

    if len(customers) < 2:
        logger.info(f"Only {len(customers)} archived customers — nothing to merge")
        return

    logger.info(f"Loaded {len(customers)} archived customers")

    dists = compute_pairwise_distances(customers)
    pairs = find_merge_pairs(dists, args.threshold)

    if not pairs:
        logger.info("No merge candidates found")
        return

    logger.info(f"Found {len(pairs)} merge candidates:")

    id_map = {i: c["id"] for i, c in enumerate(customers)}

    merges_done = 0
    with get_connection() as conn:
        for i, j, dist in pairs:
            keep_id = id_map[i]
            merge_id = id_map[j]
            logger.info(f"  Customer {keep_id} <-> {merge_id} (dist={dist:.4f})")

            if not args.dry_run:
                try:
                    merge_archived_customers(conn, keep_id, merge_id)
                    merges_done += 1
                    logger.info(f"    Merged {merge_id} into {keep_id}")
                except Exception as e:
                    logger.error(f"    Failed to merge {merge_id} into {keep_id}: {e}")
                    conn.rollback()
            else:
                merges_done += 1

    logger.info(
        f"Nightly merge complete: {merges_done} merges ({'dry run' if args.dry_run else 'applied'})"
    )


if __name__ == "__main__":
    main()
