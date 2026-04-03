"""
Prefix Cache Manager using RadixTree (Trie) data structure.

This module implements prefix caching for continuous batching:
- Detects shared prefixes across different requests
- Reuses KV cache blocks for identical prompts
- Significantly reduces memory usage for repeated patterns

Example:
    Query 1: "What is Python?" + response
    Query 2: "What is Python?" + different response

    Both can reuse the KV cache for "What is Python?"
"""

from typing import Dict, Optional, Tuple, List
import hashlib


class RadixTrieNode:
    """Node in a Radix Tree (compressed Trie)."""

    def __init__(self, prefix: str = ""):
        """
        Initialize a RadixTrie node.

        Args:
            prefix: String prefix stored in this node
        """
        self.prefix = prefix
        self.children: Dict[str, 'RadixTrieNode'] = {}
        self.block_id: Optional[int] = None  # KV cache block ID
        self.token_count: int = 0  # Number of tokens
        self.ref_count: int = 0  # Number of sequences using this node


class RadixTree:
    """
    Radix Tree (Compressed Trie) for Prefix Caching.

    Efficiently stores and retrieves shared prefixes across requests.
    Each node represents a sequence of tokens, stored as a hash string.
    """

    def __init__(self):
        """Initialize empty Radix Tree."""
        self.root = RadixTrieNode("")
        self.total_nodes = 0
        self.cached_blocks = 0

    def _hash_tokens(self, tokens: List[int]) -> str:
        """
        Hash token sequence to string for tree key.

        Args:
            tokens: List of token IDs

        Returns:
            Hash string representing the tokens
        """
        token_str = ",".join(map(str, tokens))
        # Use first 8 chars of hash for prefix matching
        hash_val = hashlib.md5(token_str.encode()).hexdigest()[:8]
        return hash_val

    def insert(self, tokens: List[int], block_id: int) -> None:
        """
        Insert a token sequence into the tree.

        Args:
            tokens: List of token IDs
            block_id: Associated KV cache block ID
        """
        if not tokens:
            return

        prefix_hash = self._hash_tokens(tokens)
        node = self.root

        # Navigate or create path in tree
        if prefix_hash not in node.children:
            new_node = RadixTrieNode(prefix_hash)
            node.children[prefix_hash] = new_node
            self.total_nodes += 1

        node = node.children[prefix_hash]
        node.block_id = block_id
        node.token_count = len(tokens)
        node.ref_count += 1
        self.cached_blocks += 1

    def lookup(self, tokens: List[int]) -> Optional[Tuple[int, int]]:
        """
        Look up token sequence in tree.

        Args:
            tokens: List of token IDs

        Returns:
            Tuple of (block_id, token_count) if found, None otherwise
        """
        if not tokens:
            return None

        prefix_hash = self._hash_tokens(tokens)
        node = self.root

        if prefix_hash in node.children:
            node = node.children[prefix_hash]
            if node.block_id is not None:
                return (node.block_id, node.token_count)

        return None

    def find_longest_prefix(self, tokens: List[int]) -> Optional[Tuple[int, int]]:
        """
        Find longest matching prefix in tree (greedy matching).

        Args:
            tokens: List of token IDs

        Returns:
            Tuple of (block_id, matched_length) for longest prefix
        """
        best_match = None
        best_length = 0

        # Try progressively longer prefixes
        for length in range(1, len(tokens) + 1):
            prefix = tokens[:length]
            result = self.lookup(prefix)
            if result is not None:
                best_match = result
                best_length = length

        if best_match is not None:
            return (best_match[0], best_length)

        return None

    def remove(self, tokens: List[int]) -> bool:
        """
        Remove token sequence from tree.

        Args:
            tokens: List of token IDs

        Returns:
            True if removed, False if not found
        """
        if not tokens:
            return False

        prefix_hash = self._hash_tokens(tokens)
        node = self.root

        if prefix_hash in node.children:
            node = node.children[prefix_hash]
            if node.block_id is not None:
                node.block_id = None
                node.ref_count = max(0, node.ref_count - 1)
                if node.ref_count <= 0 and not node.children:
                    del node.children[prefix_hash]
                self.cached_blocks = max(0, self.cached_blocks - 1)
                return True

        return False

    def get_stats(self) -> Dict[str, int]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        def count_cached(node: RadixTrieNode) -> int:
            """Count nodes with cached blocks."""
            count = 1 if node.block_id is not None else 0
            for child in node.children.values():
                count += count_cached(child)
            return count

        def sum_refs(node: RadixTrieNode) -> int:
            """Sum all reference counts."""
            total = node.ref_count
            for child in node.children.values():
                total += sum_refs(child)
            return total

        return {
            'total_nodes': self.total_nodes,
            'cached_blocks': self.cached_blocks,
            'total_refs': sum_refs(self.root),
            'memory_reuse_factor': self.cached_blocks if self.cached_blocks > 0 else 0,
        }


class PrefixCacheManager:
    """
    High-level prefix cache manager using RadixTree.

    Coordinates with BlockSpaceManager to reuse KV cache blocks
    for sequences with matching prefixes.
    """

    def __init__(self):
        """Initialize prefix cache manager."""
        self.tree = RadixTree()
        self.prompt_cache: Dict[int, List[int]] = {}  # seq_id -> token list

    def register_prompt(self, seq_id: int, tokens: List[int], block_id: int) -> None:
        """
        Register a new prompt in the cache.

        Args:
            seq_id: Sequence ID
            tokens: Token list for the prompt
            block_id: Associated KV cache block ID
        """
        self.prompt_cache[seq_id] = tokens.copy()
        self.tree.insert(tokens, block_id)

    def find_matching_prefix(self, tokens: List[int]) -> Optional[Tuple[int, int]]:
        """
        Find matching prefix for tokens in cache.

        Args:
            tokens: Token list to match

        Returns:
            Tuple of (block_id, matched_length) if found
        """
        return self.tree.find_longest_prefix(tokens)

    def can_reuse_blocks(self, new_tokens: List[int], existing_seq_id: int) -> bool:
        """
        Check if new sequence can reuse blocks from existing sequence.

        Args:
            new_tokens: New token sequence
            existing_seq_id: Existing sequence ID

        Returns:
            True if matching prefix exists
        """
        if existing_seq_id not in self.prompt_cache:
            return False

        existing_tokens = self.prompt_cache[existing_seq_id]

        # Check if new tokens start with existing tokens
        if len(new_tokens) >= len(existing_tokens):
            return new_tokens[:len(existing_tokens)] == existing_tokens

        return False

    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return self.tree.get_stats()


def simulate_prefix_caching_benefit(num_sequences: int, avg_prompt_len: int,
                                     reuse_rate: float = 0.5) -> Dict[str, float]:
    """
    Simulate memory savings from prefix caching.

    Args:
        num_sequences: Number of concurrent sequences
        avg_prompt_len: Average prompt length in tokens
        reuse_rate: Percentage of prompts with matching prefixes

    Returns:
        Dictionary with memory savings analysis
    """
    # Without caching
    memory_without = num_sequences * avg_prompt_len

    # With caching (some prompts share prefixes)
    shared_sequences = int(num_sequences * reuse_rate)
    avg_shared_len = avg_prompt_len * 0.8  # Average shared prefix length

    # Memory with caching: unique prefixes + unique suffixes
    unique_prefixes = int(shared_sequences * avg_shared_len)
    unique_suffixes = (num_sequences - shared_sequences) * avg_prompt_len

    memory_with = unique_prefixes + unique_suffixes

    savings = memory_without - memory_with
    savings_pct = (savings / memory_without) * 100 if memory_without > 0 else 0

    return {
        'memory_without_caching': memory_without,
        'memory_with_caching': memory_with,
        'memory_saved': savings,
        'savings_percentage': savings_pct,
        'shared_sequences': shared_sequences,
    }
