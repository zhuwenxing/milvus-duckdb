//! Lightweight, zero-dependency byte-budgeted LRU cache for L1 deserialized
//! Knowhere & Tantivy index handles.

use std::collections::HashMap;
use std::hash::Hash;

struct LruEntry<V> {
    value: V,
    bytes: u64,
    last_used: u64,
}

/// Process-wide byte-budgeted LRU cache storing `Arc<T>` index handles.
pub(crate) struct BoundedByteLru<K, V> {
    entries: HashMap<K, LruEntry<V>>,
    current_bytes: u64,
    max_bytes: u64,
    tick: u64,
    evictions: u64,
}

impl<K: Eq + Hash + Clone, V: Clone> BoundedByteLru<K, V> {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            entries: HashMap::new(),
            current_bytes: 0,
            max_bytes: max_bytes.max(1024 * 1024),
            tick: 0,
            evictions: 0,
        }
    }

    pub fn get(&mut self, key: &K) -> Option<V> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        let entry = self.entries.get_mut(key)?;
        entry.last_used = t;
        Some(entry.value.clone())
    }

    pub fn insert(&mut self, key: K, value: V, bytes: u64) -> u64 {
        let charge = bytes.max(4096);
        if let Some(prev) = self.entries.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(prev.bytes);
        }

        let mut evicted_now = 0u64;
        while !self.entries.is_empty() && self.current_bytes.saturating_add(charge) > self.max_bytes
        {
            let Some(victim_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.current_bytes = self.current_bytes.saturating_sub(removed.bytes);
                self.evictions += 1;
                evicted_now += 1;
            }
        }

        self.tick = self.tick.wrapping_add(1);
        self.current_bytes = self.current_bytes.saturating_add(charge);
        self.entries.insert(
            key,
            LruEntry {
                value,
                bytes: charge,
                last_used: self.tick,
            },
        );
        evicted_now
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.current_bytes = 0;
    }

    pub fn current_bytes(&self) -> u64 {
        self.current_bytes
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_least_recently_used_when_budget_exceeded() {
        let mut lru = BoundedByteLru::new(2 * 1024 * 1024);
        lru.insert("a", 1, 1024 * 1024);
        lru.insert("b", 2, 1024 * 1024);
        assert_eq!(lru.get(&"a"), Some(1)); // refresh "a", so "b" is LRU
        let ev = lru.insert("c", 3, 1024 * 1024);
        assert_eq!(ev, 1);
        assert_eq!(lru.get(&"b"), None);
        assert_eq!(lru.get(&"a"), Some(1));
        assert_eq!(lru.get(&"c"), Some(3));
        assert_eq!(lru.evictions(), 1);
    }
}
