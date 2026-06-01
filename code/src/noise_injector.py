"""Noise injection for controlled corruption experiments."""

import random
import numpy as np
from typing import List, Tuple


class NoiseInjector:
    """Inject controlled noise into text data for robustness experiments."""

    def __init__(self, noise_type: str, noise_rate: float,
                 swap_p: float = 0.4, insert_p: float = 0.3, delete_p: float = 0.3):
        self.noise_type = noise_type
        self.noise_rate = noise_rate
        self.swap_p = swap_p
        self.insert_p = insert_p
        self.delete_p = delete_p

    def inject(self, text: str) -> str:
        if self.noise_rate <= 0:
            return text
        if self.noise_type == "character":
            return self._character_noise(text)
        elif self.noise_type == "token":
            return self._token_noise(text)
        elif self.noise_type == "semantic":
            return self._semantic_noise(text)
        elif self.noise_type == "web_mixed":
            return self._web_mixed_noise(text)
        raise ValueError(f"Unknown noise type: {self.noise_type}")

    def inject_batch(self, texts: List[str]) -> List[str]:
        return [self.inject(t) for t in texts]

    def _character_noise(self, text: str) -> str:
        chars = list(text)
        n_corrupt = max(1, int(len(chars) * self.noise_rate))
        indices = random.sample(range(len(chars)), min(n_corrupt, len(chars)))

        for idx in indices:
            roll = random.random()
            if roll < self.swap_p:
                # swap with adjacent
                if idx < len(chars) - 1:
                    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
            elif roll < self.swap_p + self.insert_p:
                # insert random character
                chars.insert(idx, chr(random.randint(32, 126)))
            else:
                # delete
                chars[idx] = ""

        return "".join(chars)

    def _token_noise(self, text: str) -> str:
        tokens = text.split()
        if not tokens:
            return text
        n_corrupt = max(1, int(len(tokens) * self.noise_rate))
        indices = random.sample(range(len(tokens)), min(n_corrupt, len(tokens)))

        for idx in indices:
            # replace with random word from text or random string
            if random.random() < 0.5 and len(tokens) > 1:
                tokens[idx] = tokens[random.randint(0, len(tokens) - 1)]
            else:
                length = random.randint(2, 8)
                tokens[idx] = "".join(chr(random.randint(97, 122)) for _ in range(length))

        return " ".join(tokens)

    def _semantic_noise(self, text: str) -> str:
        """Simulate semantic corruption: word reordering within windows."""
        words = text.split()
        if len(words) < 4:
            return text
        window = max(4, int(len(words) * 0.1))
        n_swaps = max(1, int(len(words) * self.noise_rate * 0.5))

        for _ in range(n_swaps):
            start = random.randint(0, max(0, len(words) - window))
            end = min(start + window, len(words))
            segment = words[start:end]
            random.shuffle(segment)
            words[start:end] = segment

        return " ".join(words)

    def _web_mixed_noise(self, text: str) -> str:
        """Combine multiple noise types simulating web-scraped data."""
        text = self._character_noise(text)
        if random.random() < 0.3:
            text = self._token_noise(text)
        if random.random() < 0.2:
            # insert HTML artifacts
            pos = random.randint(0, max(0, len(text) - 1))
            artifacts = ["<br>", "&amp;", "\n", "\t", "...", "???", "!!!"]
            text = text[:pos] + random.choice(artifacts) + text[pos:]
        return text

    def get_noise_fingerprint(self, original: str, corrupted: str) -> List[Tuple[int, str, str]]:
        """Record exact noise operations for memorization scoring.

        Returns list of (position, original_char, corrupted_char).
        """
        fingerprint = []
        min_len = min(len(original), len(corrupted))
        for i in range(min_len):
            if original[i] != corrupted[i]:
                fingerprint.append((i, original[i], corrupted[i]))
        return fingerprint
