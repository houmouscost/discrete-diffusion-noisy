"""Memorization metrics: measure how much training noise models reproduce."""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import Counter


class MemorizationScorer:
    """Quantify noise memorization in generative models.

    Key insight: if training data contains known corruptions,
    we can measure whether the model reproduces those corruptions.
    """

    def __init__(self, noise_fingerprints: Optional[List[List[Tuple[int, str, str]]]] = None):
        self.noise_fingerprints = noise_fingerprints or []

    def noise_memorization_rate(self, generated_texts: List[str],
                                 corrupted_texts: List[str],
                                 original_texts: List[str]) -> float:
        """Fraction of generated text that matches corrupted (noisy) version
        rather than original (clean) version at known corruption positions.

        Higher = more noise memorization (bad).
        """
        total_corrupted_positions = 0
        matches_corrupted = 0

        for gen, corrupted, original in zip(generated_texts, corrupted_texts, original_texts):
            min_len = min(len(gen), len(corrupted), len(original))
            for i in range(min_len):
                if corrupted[i] != original[i]:  # this is a known corruption position
                    total_corrupted_positions += 1
                    if gen[i] == corrupted[i]:  # model reproduced the corruption
                        matches_corrupted += 1

        if total_corrupted_positions == 0:
            return 0.0
        return matches_corrupted / total_corrupted_positions

    def clean_preference_rate(self, generated_texts: List[str],
                               corrupted_texts: List[str],
                               original_texts: List[str]) -> float:
        """Fraction of corruption positions where model matches original (clean).

        Higher = more denoising (good for DD, bad for AR).
        """
        total = 0
        matches_clean = 0

        for gen, corrupted, original in zip(generated_texts, corrupted_texts, original_texts):
            min_len = min(len(gen), len(corrupted), len(original))
            for i in range(min_len):
                if corrupted[i] != original[i]:
                    total += 1
                    if gen[i] == original[i]:
                        matches_clean += 1

        if total == 0:
            return 0.0
        return matches_clean / total

    def ngram_contamination(self, generated_texts: List[str],
                             corrupted_ngrams: List[str],
                             n: int = 5) -> float:
        """Fraction of generated texts containing n-grams from corrupted data."""
        contaminated = 0
        for text in generated_texts:
            text_ngrams = set(text[i:i+n] for i in range(len(text) - n + 1))
            if any(cng in text_ngrams for cng in corrupted_ngrams):
                contaminated += 1
        return contaminated / max(len(generated_texts), 1)

    def exact_substring_overlap(self, generated_texts: List[str],
                                 reference_texts: List[str],
                                 min_length: int = 20) -> Dict[str, float]:
        """Measure longest common substring overlap between generated and reference."""
        overlaps = {"corrupted": [], "clean": []}
        for gen in generated_texts:
            max_overlap = 0
            for ref in reference_texts:
                ol = self._longest_common_substring_length(gen, ref)
                max_overlap = max(max_overlap, ol)
            overlaps["corrupted"].append(max_overlap / max(len(gen), 1))

        avg_overlap = np.mean(overlaps["corrupted"])
        return {"avg_max_overlap_ratio": avg_overlap, "min_overlap_length": min_length}

    @staticmethod
    def _longest_common_substring_length(s1: str, s2: str) -> int:
        m, n = len(s1), len(s2)
        if m == 0 or n == 0:
            return 0
        # Optimized: only keep two rows
        prev = [0] * (n + 1)
        max_len = 0
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if s1[i-1] == s2[j-1]:
                    curr[j] = prev[j-1] + 1
                    max_len = max(max_len, curr[j])
            prev = curr
        return max_len

    def compute_all_metrics(self, generated: List[str],
                             corrupted: List[str],
                             originals: List[str],
                             corrupted_ngrams: Optional[List[str]] = None) -> Dict[str, float]:
        """Compute full memorization evaluation suite."""
        metrics = {}
        metrics["noise_memorization_rate"] = self.noise_memorization_rate(
            generated, corrupted, originals)
        metrics["clean_preference_rate"] = self.clean_preference_rate(
            generated, corrupted, originals)
        if corrupted_ngrams:
            metrics["ngram_contamination_5"] = self.ngram_contamination(
                generated, corrupted_ngrams, n=5)
            metrics["ngram_contamination_8"] = self.ngram_contamination(
                generated, corrupted_ngrams, n=8)
        overlap = self.exact_substring_overlap(generated, corrupted)
        metrics["avg_max_overlap_ratio"] = overlap["avg_max_overlap_ratio"]
        return metrics
