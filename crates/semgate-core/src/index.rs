//! Nearest-neighbour search inside one partition (milestone M2 groundwork).
//!
//! Partitions are small in practice: they only hold entries whose context is
//! byte-identical. [`FlatIndex`] stores their vectors in one contiguous
//! row-major buffer and scans it exactly, which is cache-friendly and needs
//! no tuning. DESIGN.md §9 switches large partitions to HNSW later.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;

use crate::EntryId;
use crate::embed::dot;

/// Why a vector was not accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexError {
    /// The vector's length does not match the index.
    Dimensions {
        /// Length the index expects.
        expected: usize,
        /// Length that was given.
        got: usize,
    },
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexError::Dimensions { expected, got } => {
                write!(f, "vector has {got} dimensions, index expects {expected}")
            }
        }
    }
}

impl std::error::Error for IndexError {}

/// Exact top-k cosine search over unit-length vectors.
#[derive(Debug, Clone)]
pub struct FlatIndex {
    dims: usize,
    ids: Vec<EntryId>,
    /// Row `i` occupies `data[i * dims..(i + 1) * dims]` and belongs to `ids[i]`.
    data: Vec<f32>,
}

impl FlatIndex {
    /// Create an empty index for `dims`-dimensional vectors.
    pub fn new(dims: usize) -> Self {
        FlatIndex {
            dims,
            ids: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Vector length this index accepts.
    pub fn dimensions(&self) -> usize {
        self.dims
    }

    /// Number of vectors stored.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    fn check(&self, vector: &[f32]) -> Result<(), IndexError> {
        if vector.len() == self.dims {
            Ok(())
        } else {
            Err(IndexError::Dimensions {
                expected: self.dims,
                got: vector.len(),
            })
        }
    }

    /// Add `vector` for `id`, replacing any vector already stored for it.
    pub fn insert(&mut self, id: EntryId, vector: &[f32]) -> Result<(), IndexError> {
        self.check(vector)?;
        match self.ids.iter().position(|&x| x == id) {
            Some(row) => {
                self.data[row * self.dims..(row + 1) * self.dims].copy_from_slice(vector);
            }
            None => {
                self.ids.push(id);
                self.data.extend_from_slice(vector);
            }
        }
        Ok(())
    }

    /// Remove the vector for `id`. Returns whether it was present. The last
    /// row moves into the gap, so removal is O(dims).
    pub fn remove(&mut self, id: EntryId) -> bool {
        let Some(row) = self.ids.iter().position(|&x| x == id) else {
            return false;
        };
        let last = self.ids.len() - 1;
        if row != last {
            let (head, tail) = self.data.split_at_mut(last * self.dims);
            head[row * self.dims..(row + 1) * self.dims].copy_from_slice(&tail[..self.dims]);
        }
        self.ids.swap_remove(row);
        self.data.truncate(last * self.dims);
        true
    }

    /// The `k` most similar entries to `query`, best first. Ties are broken
    /// by entry ID, so results are deterministic.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(EntryId, f32)>, IndexError> {
        self.check(query)?;
        if k == 0 || self.dims == 0 {
            return Ok(Vec::new());
        }
        let mut scored: Vec<(EntryId, f32)> = self
            .ids
            .iter()
            .zip(self.data.chunks_exact(self.dims))
            .map(|(&id, row)| (id, dot(query, row)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }
}

/// One [`FlatIndex`] per partition key, so a search only ever sees entries
/// from the caller's own partition. The proxy keys partitions by
/// [`ContextFingerprint`](crate::ContextFingerprint): two requests can only
/// share an answer when everything but the final question is byte-identical
/// (DESIGN.md §3). No call takes more than one key, so there is no way to
/// search across partitions.
#[derive(Debug, Clone)]
pub struct PartitionedIndex<K = crate::ContextFingerprint> {
    dims: usize,
    partitions: HashMap<K, FlatIndex>,
}

impl<K: Eq + Hash> PartitionedIndex<K> {
    /// An empty index for vectors of length `dims`.
    pub fn new(dims: usize) -> Self {
        PartitionedIndex {
            dims,
            partitions: HashMap::new(),
        }
    }

    /// Vector length this index accepts.
    pub fn dimensions(&self) -> usize {
        self.dims
    }

    /// Number of non-empty partitions.
    pub fn partitions(&self) -> usize {
        self.partitions.len()
    }

    /// Entries across all partitions.
    pub fn len(&self) -> usize {
        self.partitions.values().map(FlatIndex::len).sum()
    }

    /// Whether no partition holds an entry.
    pub fn is_empty(&self) -> bool {
        self.partitions.is_empty()
    }

    /// Entries in one partition.
    pub fn partition_len(&self, key: &K) -> usize {
        self.partitions.get(key).map_or(0, FlatIndex::len)
    }

    fn check(&self, vector: &[f32]) -> Result<(), IndexError> {
        if vector.len() == self.dims {
            Ok(())
        } else {
            Err(IndexError::Dimensions {
                expected: self.dims,
                got: vector.len(),
            })
        }
    }

    /// Add `vector` for `id` in partition `key`, replacing any vector already
    /// stored for `id` there.
    pub fn insert(&mut self, key: K, id: EntryId, vector: &[f32]) -> Result<(), IndexError> {
        self.check(vector)?;
        let dims = self.dims;
        self.partitions
            .entry(key)
            .or_insert_with(|| FlatIndex::new(dims))
            .insert(id, vector)
    }

    /// Remove `id` from partition `key`. A partition left empty is dropped.
    pub fn remove(&mut self, key: &K, id: EntryId) -> bool {
        let Some(partition) = self.partitions.get_mut(key) else {
            return false;
        };
        let removed = partition.remove(id);
        if partition.is_empty() {
            self.partitions.remove(key);
        }
        removed
    }

    /// The `k` most similar entries to `query` within partition `key`, best
    /// first. A partition that does not exist has no candidates; a vector of
    /// the wrong length is an error either way.
    pub fn search(
        &self,
        key: &K,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<(EntryId, f32)>, IndexError> {
        self.check(query)?;
        match self.partitions.get(key) {
            Some(partition) => partition.search(query, k),
            None => Ok(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{Embedder, HashingEmbedder};

    fn ids(results: &[(EntryId, f32)]) -> Vec<u64> {
        results.iter().map(|(id, _)| id.0).collect()
    }

    #[test]
    fn partitions_never_see_each_other() {
        let e = HashingEmbedder::new(64);
        let v = e.embed("How do I reset my password?").expect("embeds");
        let mut index: PartitionedIndex<u64> = PartitionedIndex::new(64);
        index.insert(1, EntryId(10), &v).expect("inserts");

        // The identical vector is a perfect match in its own partition...
        assert_eq!(ids(&index.search(&1, &v, 5).expect("searches")), vec![10]);
        // ...and invisible from any other.
        assert!(index.search(&2, &v, 5).expect("searches").is_empty());

        index.insert(2, EntryId(20), &v).expect("inserts");
        assert_eq!(ids(&index.search(&1, &v, 5).expect("searches")), vec![10]);
        assert_eq!(ids(&index.search(&2, &v, 5).expect("searches")), vec![20]);
        assert_eq!((index.len(), index.partitions()), (2, 2));
    }

    #[test]
    fn empty_partitions_are_dropped_and_dimensions_always_checked() {
        let mut index: PartitionedIndex<u64> = PartitionedIndex::new(3);
        index
            .insert(7, EntryId(1), &[1.0, 0.0, 0.0])
            .expect("inserts");
        assert!(!index.remove(&7, EntryId(2)));
        assert!(!index.remove(&8, EntryId(1)));
        assert!(index.remove(&7, EntryId(1)));
        assert!(index.is_empty());
        assert_eq!(index.partition_len(&7), 0);

        let wrong = IndexError::Dimensions {
            expected: 3,
            got: 2,
        };
        assert_eq!(index.search(&7, &[1.0, 0.0], 1), Err(wrong));
        assert_eq!(index.insert(7, EntryId(1), &[1.0, 0.0]), Err(wrong));
        assert!(index.is_empty());
    }

    #[test]
    fn finds_the_closest_questions_first() {
        let e = HashingEmbedder::new(256);
        let mut index = FlatIndex::new(e.dimensions());
        let stored = [
            "How do I reset my password?",
            "What are your opening hours?",
            "How can I change my password?",
            "Do you ship to Canada?",
        ];
        for (i, text) in stored.iter().enumerate() {
            index
                .insert(EntryId(i as u64), &e.embed(text).expect("embeds"))
                .expect("inserts");
        }
        let query = e.embed("how do i reset my password").expect("embeds");
        let top = index.search(&query, 2).expect("searches");
        assert_eq!(ids(&top), vec![0, 2]);
        assert!(top[0].1 > 0.99);
        assert_eq!(index.search(&query, 10).expect("searches").len(), 4);
        assert!(index.search(&query, 0).expect("searches").is_empty());
    }

    #[test]
    fn insert_replaces_and_remove_keeps_rows_aligned() {
        let mut index = FlatIndex::new(2);
        index.insert(EntryId(1), &[1.0, 0.0]).expect("inserts");
        index.insert(EntryId(2), &[0.0, 1.0]).expect("inserts");
        index.insert(EntryId(3), &[0.6, 0.8]).expect("inserts");
        index.insert(EntryId(1), &[0.0, -1.0]).expect("replaces");
        assert_eq!(index.len(), 3);

        assert!(index.remove(EntryId(1)));
        assert!(!index.remove(EntryId(1)));
        // Entry 3 moved into row 0; its vector must have moved with it.
        let top = index.search(&[0.6, 0.8], 1).expect("searches");
        assert_eq!(ids(&top), vec![3]);
        assert!((top[0].1 - 1.0).abs() < 1e-6);
        assert_eq!(
            ids(&index.search(&[0.0, 1.0], 2).expect("searches")),
            vec![2, 3]
        );
    }

    #[test]
    fn ties_break_by_id_and_dimensions_are_checked() {
        let mut index = FlatIndex::new(2);
        index.insert(EntryId(9), &[1.0, 0.0]).expect("inserts");
        index.insert(EntryId(4), &[1.0, 0.0]).expect("inserts");
        assert_eq!(
            ids(&index.search(&[1.0, 0.0], 2).expect("searches")),
            vec![4, 9]
        );
        assert_eq!(
            index.insert(EntryId(5), &[1.0]),
            Err(IndexError::Dimensions {
                expected: 2,
                got: 1
            })
        );
        assert!(index.search(&[1.0, 0.0, 0.0], 1).is_err());
    }
}
