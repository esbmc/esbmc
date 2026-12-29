// The body of the modules `collections`, `moving_collections`, `hashed_collections`
// and `moving_hashed_collections` of `runtime.rs`.

use std::borrow::Borrow;
use std::cell::OnceCell;
use std::fmt;
use std::hash::{BuildHasher, Hash, RandomState};
use std::marker::PhantomData;
use std::ops::Index;

#[derive(Clone)]
pub enum Slot<K, V> {
    Empty,
    Full(K, V),
}
impl<K, V> Slot<K, V> {
    fn take(&mut self) -> Option<(K, V)> {
        match std::mem::replace(self, Slot::Empty) {
            Slot::Full(k, v) => Some((k, v)),
            Slot::Empty => None,
        }
    }
}
pub struct Node<K, V> {
    slot: Place<Slot<K, V>>,
    next: Link<K, V>,
}
impl<K, V> Node<K, V> {
    fn slot(&self) -> &Slot<K, V> {
        &self.slot
    }
    fn slot_mut(&mut self) -> &mut Slot<K, V> {
        &mut self.slot
    }
}

// The numbers of entries for which hashbrown's table has room in all and until
// it grows, kept only if entries move. A larger one than `u32::MAX` counts as that.
#[derive(Clone, Copy)]
pub struct Table {
    capacity: u32,
    left: u32,
}
impl Table {
    // The bytes hashbrown compares at once (`Group::WIDTH`).
    const GROUP: u32 = if cfg!(target_feature = "sse2") { 16 } else { 8 };

    // `capacity_to_buckets` and `bucket_mask_to_capacity`, for `len` entries.
    fn with_capacity<T>(capacity: usize, len: usize) -> Self {
        let least = match (Self::GROUP, size_of::<T>()) {
            (16, 0..=1) => 14,
            (16, 2..=3) | (8, 0..=1) => 7,
            _ => 3,
        };
        let capacity = if capacity == 0 {
            0
        } else if capacity <= least {
            least
        } else if capacity < 8 {
            7
        } else if capacity < 15 {
            14
        } else {
            (capacity.saturating_mul(8) / 7).next_power_of_two() / 8 * 7
        };
        let capacity = if capacity > u32::MAX as usize {
            u32::MAX
        } else {
            capacity as u32
        };
        Table {
            capacity,
            left: capacity - len as u32,
        }
    }
    // `reserve_rehash` of a table with `len` entries: whether the entries move.
    fn reserve<T>(&mut self, len: usize, additional: usize) -> bool {
        if additional <= self.left as usize {
            return false;
        }
        let needed = len + additional;
        // Otherwise the entries change places in the same buckets. A table as small
        // as a group has no tombstones.
        if self.capacity < Self::GROUP || needed > self.capacity as usize / 2 {
            let next = self.capacity as usize + 1;
            // `needed` may be symbolic, but one more entry needs at most `next`.
            let capacity = if additional == 1 {
                next
            } else {
                needed.max(next)
            };
            *self = Self::with_capacity::<T>(capacity, len);
        } else {
            self.left = self.capacity - len as u32;
        }
        true
    }
    // A removed entry leaves a tombstone, whose room only an entry with a fitting
    // hash can use, if a whole group around it is in use.
    #[inline]
    fn erase(&mut self) {
        if self.capacity - self.left < Self::GROUP || !crate::any_bool() {
            self.left += 1;
        }
    }
    #[inline]
    fn fill(&mut self, len: usize) {
        let tombstones = (self.capacity - self.left) as usize > len;
        if !tombstones || !crate::any_bool() {
            self.left -= 1;
        }
    }
}
type Link<K, V> = Option<Box<Node<K, V>>>;

// Symex unwinds a loop until its condition is the constant false, so every
// loop below is bounded by the number of nodes, which no symbolic key changes.
// For symex to know that number, the nodes are boxes linked to each other (it
// does not propagate a pointer through a `Vec`) and no field is written only
// for some keys. The slot of a node is looked up before a branch on a symbolic
// condition, not inside. No loop is inside a branch: rustc places its body after the
// code that follows the branch, where symex does not merge the two paths.
pub struct HashMap<K, V, S> {
    // Every insertion adds a node, left empty if the key was present.
    head: Link<K, V>,
    nodes: usize,
    // std iterates in an order that depends on random keys. Here it is
    // arbitrary, chosen at the first iteration after a change: the positions
    // of the full nodes first, then arbitrary ones.
    order: OnceCell<Order>,
    table: Table,
    // Only for its size.
    #[allow(dead_code)]
    hasher: State<S>,
}
// rustc lays out a type that holds a map by the size of std's.
const _: () = assert!(
    size_of::<HashMap<u8, u8, RandomState>>() == size_of::<std::collections::HashMap<u8, u8>>()
        && (!HASHES
            || size_of::<HashMap<u8, u8, ()>>()
                == size_of::<std::collections::HashMap<u8, u8, ()>>())
);

// Runs the hasher on `k` as std does. The driver replaces a call by one of `skip_hash`
// if the hasher is std's own.
pub fn hash<Q: Hash + ?Sized, S: BuildHasher + Default>(k: &Q) {
    S::default().hash_one(k);
}
pub fn skip_hash<Q: ?Sized, S>(_k: &Q) {}

// hashbrown's panic for a table of `capacity` entries that is too large: seven
// of eight buckets are used, and each takes a control byte.
fn check_capacity<T>(capacity: Option<usize>) {
    let bytes = match capacity {
        Some(capacity) if capacity < 15 => size_of::<T>().checked_mul(16),
        Some(capacity) => match capacity.checked_mul(8) {
            Some(eighths) => (size_of::<T>() + 1).checked_mul((eighths / 7).next_power_of_two()),
            None => None,
        },
        None => None,
    };
    if !matches!(bytes, Some(bytes) if bytes <= isize::MAX as usize - 48) {
        panic!("Hash table capacity overflow");
    }
}

fn find<'a, K: Borrow<Q>, V, Q: Eq + ?Sized>(
    mut link: &'a mut Link<K, V>,
    k: &Q,
) -> Option<&'a mut Slot<K, V>> {
    while let Some(node) = link {
        let Node { slot, next } = &mut **node;
        let slot: &mut Slot<K, V> = slot;
        if matches!(&*slot, Slot::Full(key, _) if key.borrow() == k) {
            return Some(slot);
        }
        link = next;
    }
    None
}

// The slot of the node at `position`, an empty one if there is none.
fn slot_at<K, V>(mut link: &Link<K, V>, position: usize) -> &Slot<K, V> {
    let mut found = &Slot::Empty;
    let mut i = 0;
    while let Some(node) = link {
        let slot = node.slot();
        if i == position {
            found = slot;
        }
        i += 1;
        link = &node.next;
    }
    found
}

impl<K, V> HashMap<K, V, RandomState> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(capacity: usize) -> Self {
        Self::sized(capacity)
    }
}
impl<K, V, S> HashMap<K, V, S> {
    pub fn with_hasher(_hash_builder: S) -> Self {
        Self::default()
    }
    pub fn with_capacity_and_hasher(capacity: usize, _hash_builder: S) -> Self {
        Self::sized(capacity)
    }
    fn sized(capacity: usize) -> Self {
        check_capacity::<(K, V)>(Some(capacity));
        let mut map = Self::default();
        if ENTRIES_MOVE {
            map.table = Table::with_capacity::<(K, V)>(capacity, 0);
        }
        map
    }
    fn push(&mut self, slot: Slot<K, V>) {
        let next = self.head.take();
        self.head = Some(Box::new(Node {
            slot: place(slot),
            next,
        }));
        self.nodes += 1;
    }
    // Makes room for `additional` entries if they are `wanted`, the next of which
    // is `new` if its key is not present. Returns the number of entries if they move.
    fn grow(&mut self, wanted: bool, additional: usize, new: bool) -> usize {
        if !ENTRIES_MOVE {
            return 0;
        }
        let len = self.len();
        let moved = wanted && self.table.reserve::<(K, V)>(len, additional);
        self.relocate(moved, new);
        len
    }
    // A new entry may take the bucket of any removed one, as its place depends on
    // random keys. So a pointer to each of those dangles from then on.
    fn relocate(&mut self, moved: bool, new: bool) {
        let mut link = &mut self.head;
        while let Some(node) = link {
            let slot = node.slot_mut();
            if moved || new && matches!(slot, Slot::Empty) {
                node.slot = place(std::mem::replace(slot, Slot::Empty));
            }
            link = &mut node.next;
        }
    }
    fn reserve_for<I: Iterator>(&mut self, iter: &I) {
        let hint = iter.size_hint().0;
        self.reserve(if self.is_empty() {
            hint
        } else {
            hint.wrapping_add(1) / 2
        });
    }
    fn arbitrary_order(&self) -> Vec<usize> {
        let len = self.len();
        let mut order: Vec<usize> = Vec::with_capacity(self.nodes);
        let mut chosen = 0;
        while chosen < self.nodes {
            let next = if self.nodes > 1 {
                crate::any_usize()
            } else {
                0
            };
            let mut valid = false;
            let mut i = 0;
            let mut link = &self.head;
            while let Some(node) = link {
                valid |= i == next && matches!(node.slot(), Slot::Full(..));
                i += 1;
                link = &node.next;
            }
            i = 0;
            while i < chosen {
                valid &= order[i] != next;
                i += 1;
            }
            crate::assume(valid || chosen >= len);
            order.push(next);
            chosen += 1;
        }
        order
    }
    fn order(&self) -> &[usize] {
        if self.order.get().is_none() {
            let _ = self.order.set(stored!(self.arbitrary_order()));
        }
        match self.order.get() {
            Some(order) => order,
            None => &[],
        }
    }
    // Links the nodes in iteration order.
    fn arrange(&mut self) {
        if self.nodes < 2 {
            return;
        }
        let len = self.len();
        self.order();
        let Some(old) = self.order.take() else {
            return;
        };
        let mut arranged = Self::default();
        let mut order = Vec::with_capacity(old.len());
        while order.len() < old.len() {
            let position = old.len() - 1 - order.len();
            let mut slot = Slot::Empty;
            let mut i = 0;
            let mut link = &mut self.head;
            while let Some(node) = link {
                let stored = node.slot_mut();
                if position < len && i == old[position] {
                    std::mem::swap(&mut slot, stored);
                }
                i += 1;
                link = &mut node.next;
            }
            arranged.push(slot);
            order.push(order.len());
        }
        // The rest of `arranged` is dropped as an empty map.
        arranged.nodes = 0;
        self.head = arranged.head.take();
        let _ = self.order.set(stored!(order));
    }
    fn take(&mut self) -> IntoIter<K, V> {
        self.arrange();
        let mut map = std::mem::take(self);
        IntoIter {
            next: 0,
            len: map.len(),
            node: map.head.take(),
        }
    }
    pub fn len(&self) -> usize {
        let mut len = 0;
        let mut link = &self.head;
        while let Some(node) = link {
            len += usize::from(matches!(node.slot(), Slot::Full(..)));
            link = &node.next;
        }
        len
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn clear(&mut self) {
        let mut table = self.table;
        if ENTRIES_MOVE && !self.is_empty() {
            table.left = table.capacity;
        }
        *self = Self::default();
        self.table = table;
    }
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            head: &self.head,
            order: self.order(),
            next: 0,
            len: self.len(),
        }
    }
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        self.arrange();
        IterMut {
            next: 0,
            len: self.len(),
            node: self.head.as_deref_mut(),
        }
    }
    pub fn keys(&self) -> Keys<'_, K, V> {
        Keys { inner: self.iter() }
    }
    pub fn values(&self) -> Values<'_, K, V> {
        Values { inner: self.iter() }
    }
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        ValuesMut {
            inner: self.iter_mut(),
        }
    }
    pub fn into_keys(mut self) -> IntoKeys<K, V> {
        IntoKeys { inner: self.take() }
    }
    pub fn into_values(mut self) -> IntoValues<K, V> {
        IntoValues { inner: self.take() }
    }
    pub fn drain(&mut self) -> Drain<'_, K, V> {
        let capacity = self.table.capacity;
        Drain {
            inner: self.take(),
            capacity,
            table: &mut self.table,
            map: PhantomData,
        }
    }
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        self.arrange();
        self.order = OnceCell::new();
        let mut link = &mut self.head;
        while let Some(node) = link {
            let slot = node.slot_mut();
            if let Slot::Full(k, v) = slot {
                if !f(k, v) {
                    *slot = Slot::Empty;
                    if ENTRIES_MOVE {
                        self.table.erase();
                    }
                }
            }
            link = &mut node.next;
        }
    }
    pub fn reserve(&mut self, additional: usize) {
        check_capacity::<(K, V)>(self.len().checked_add(additional));
        self.order = OnceCell::new();
        self.grow(true, additional, false);
    }
    pub fn shrink_to_fit(&mut self) {
        self.order = OnceCell::new();
        if ENTRIES_MOVE {
            let len = self.len();
            let table = Table::with_capacity::<(K, V)>(len, len);
            let moved = table.capacity < self.table.capacity;
            if moved {
                self.table = table;
            }
            self.relocate(moved, false);
        }
    }
    fn look_up<Q: Eq + ?Sized>(&self, k: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
    {
        let mut link = &self.head;
        while let Some(node) = link {
            if let Slot::Full(key, v) = node.slot() {
                if key.borrow() == k {
                    return Some((key, v));
                }
            }
            link = &node.next;
        }
        None
    }
}
// hashbrown hashes the key of a lookup only if the map is not empty.
impl<K: Eq + Hash, V, S: BuildHasher + Default> HashMap<K, V, S> {
    pub fn get<Q: Eq + Hash + ?Sized>(&self, k: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        match self.get_key_value(k) {
            Some((_, v)) => Some(v),
            None => None,
        }
    }
    pub fn get_key_value<Q: Eq + Hash + ?Sized>(&self, k: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
    {
        if HASHES && !self.is_empty() {
            hash::<Q, S>(k);
        }
        self.look_up(k)
    }
    pub fn get_mut<Q: Eq + Hash + ?Sized>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        if HASHES && !self.is_empty() {
            hash::<Q, S>(k);
        }
        match find(&mut self.head, k)? {
            Slot::Full(_, v) => Some(v),
            Slot::Empty => None,
        }
    }
    pub fn contains_key<Q: Eq + Hash + ?Sized>(&self, k: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get_key_value(k).is_some()
    }
    pub fn remove_entry<Q: Eq + Hash + ?Sized>(&mut self, k: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
    {
        if HASHES {
            hash::<Q, S>(k);
        }
        self.order = OnceCell::new();
        let entry = find(&mut self.head, k)?.take();
        if ENTRIES_MOVE && entry.is_some() {
            self.table.erase();
        }
        entry
    }
    pub fn remove<Q: Eq + Hash + ?Sized>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        match self.remove_entry(k) {
            Some((_, v)) => Some(v),
            None => None,
        }
    }
}
// `insert` makes room before it looks for the key, so it changes the order even
// if the key is present; `entry` only if the key is not.
impl<K: Eq + Hash, V, S: BuildHasher + Default> HashMap<K, V, S> {
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        if HASHES {
            hash::<K, S>(&k);
        }
        let new = ENTRIES_MOVE && self.look_up(&k).is_none();
        let len = self.grow(true, 1, new);
        match self.find_entry(k, len) {
            Entry::Occupied(mut entry) => Some(entry.insert(v)),
            Entry::Vacant(entry) => {
                entry.insert(v);
                None
            }
        }
    }
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        let len = self.make_room(&key);
        self.find_entry(key, len)
    }
    // Hashes `key` and makes room for it if it is not present. Returns the number of
    // entries if they move.
    fn make_room(&mut self, key: &K) -> usize {
        if HASHES {
            hash::<K, S>(key);
        }
        if !ENTRIES_MOVE {
            return 0;
        }
        let new = self.look_up(key).is_none();
        self.grow(new, 1, new)
    }
    fn find_entry(&mut self, key: K, len: usize) -> Entry<'_, K, V> {
        self.order = OnceCell::new();
        self.push(Slot::Empty);
        let table = &mut self.table;
        let Some(node) = &mut self.head else {
            unreachable!()
        };
        let Node { slot, next } = &mut **node;
        match find(next, &key) {
            Some(found) => Entry::Occupied(OccupiedEntry { slot: found, table }),
            None => Entry::Vacant(VacantEntry {
                slot,
                key,
                table,
                len,
            }),
        }
    }
}

// The driver replaces a call with whether the crate has a `Drop` impl for `T`
// or a type it holds, whose code could observe the order of the drops.
pub fn drops_visibly<T>() -> bool {
    true
}
// std drops the entries in the order of its table.
impl<K, V, S> Drop for HashMap<K, V, S> {
    fn drop(&mut self) {
        if drops_visibly::<(K, V)>() {
            self.arrange();
        }
    }
}
impl<K: Clone, V: Clone, S> Clone for HashMap<K, V, S> {
    fn clone(&self) -> Self {
        let mut map = Self::default();
        map.table = self.table;
        let mut link = &self.head;
        while let Some(node) = link {
            map.push(node.slot().clone());
            link = &node.next;
        }
        map
    }
    // hashbrown drops the old entries before it clones the new ones.
    fn clone_from(&mut self, source: &Self) {
        self.clear();
        *self = source.clone();
    }
}
impl<K: Eq, V: PartialEq, S> PartialEq for HashMap<K, V, S> {
    fn eq(&self, other: &Self) -> bool {
        let mut same = self.len() == other.len();
        let mut link = &self.head;
        while let Some(node) = link {
            if let Slot::Full(k, v) = node.slot() {
                same = same
                    && match other.look_up(k) {
                        Some((_, w)) => *v == *w,
                        None => false,
                    };
            }
            link = &node.next;
        }
        same
    }
}
impl<K: fmt::Debug, V: fmt::Debug, S> fmt::Debug for HashMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}
impl<K, V, S> Default for HashMap<K, V, S> {
    fn default() -> Self {
        HashMap {
            head: None,
            nodes: 0,
            order: OnceCell::new(),
            table: Table {
                capacity: 0,
                left: 0,
            },
            hasher: state!(),
        }
    }
}
impl<K: Eq + Hash + Borrow<Q>, Q: Eq + Hash + ?Sized, V, S: BuildHasher + Default> Index<&Q>
    for HashMap<K, V, S>
{
    type Output = V;
    fn index(&self, key: &Q) -> &V {
        match self.get(key) {
            Some(v) => v,
            None => panic!("no entry found for key"),
        }
    }
}
impl<K: Eq + Hash, V, S: BuildHasher + Default> Extend<(K, V)> for HashMap<K, V, S> {
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        let iter = iter.into_iter();
        self.reserve_for(&iter);
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}
impl<'a, K: Eq + Hash + Copy, V: Copy, S: BuildHasher + Default> Extend<(&'a K, &'a V)>
    for HashMap<K, V, S>
{
    fn extend<T: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: T) {
        let iter = iter.into_iter();
        self.reserve_for(&iter);
        for (k, v) in iter {
            self.insert(*k, *v);
        }
    }
}
impl<K: Eq + Hash, V, S: BuildHasher + Default> FromIterator<(K, V)> for HashMap<K, V, S> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut map = Self::default();
        map.extend(iter);
        map
    }
}
impl<K: Eq + Hash, V, const N: usize> From<[(K, V); N]> for HashMap<K, V, RandomState> {
    fn from(arr: [(K, V); N]) -> Self {
        Self::from_iter(arr)
    }
}
impl<'a, K, V, S> IntoIterator for &'a HashMap<K, V, S> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}
impl<'a, K, V, S> IntoIterator for &'a mut HashMap<K, V, S> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}
impl<K, V, S> IntoIterator for HashMap<K, V, S> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;
    fn into_iter(mut self) -> IntoIter<K, V> {
        self.take()
    }
}

// `next` advances until the last slot, also at a call that returns `None`, so
// that symex knows it: see `HashMap`. The first `len` nodes are the full ones.
pub struct Iter<'a, K, V> {
    head: &'a Link<K, V>,
    order: &'a [usize],
    next: usize,
    len: usize,
}
impl<K, V> Clone for Iter<'_, K, V> {
    fn clone(&self) -> Self {
        Iter { ..*self }
    }
}
impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for Iter<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}
impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);
    fn next(&mut self) -> Option<(&'a K, &'a V)> {
        if self.next == self.order.len() {
            return None;
        }
        let found = slot_at(self.head, self.order[self.next]);
        self.next += 1;
        if self.next > self.len {
            return None;
        }
        match found {
            Slot::Full(k, v) => Some((k, v)),
            Slot::Empty => unreachable!(),
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.len.saturating_sub(self.next);
        (left, Some(left))
    }
}
pub struct IterMut<'a, K, V> {
    node: Option<&'a mut Node<K, V>>,
    next: usize,
    len: usize,
}
impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);
    fn next(&mut self) -> Option<(&'a K, &'a mut V)> {
        let Node { slot, next } = self.node.take()?;
        let slot: &mut Slot<K, V> = slot;
        self.node = next.as_deref_mut();
        self.next += 1;
        if self.next > self.len {
            return None;
        }
        match slot {
            Slot::Full(k, v) => Some((k, v)),
            Slot::Empty => unreachable!(),
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.len.saturating_sub(self.next);
        (left, Some(left))
    }
}
pub struct IntoIter<K, V> {
    node: Link<K, V>,
    next: usize,
    len: usize,
}
impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);
    fn next(&mut self) -> Option<(K, V)> {
        let mut node = self.node.take()?;
        self.node = node.next.take();
        self.next += 1;
        if self.next > self.len {
            return None;
        }
        match node.slot_mut().take() {
            Some(entry) => Some(entry),
            None => unreachable!(),
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.len.saturating_sub(self.next);
        (left, Some(left))
    }
}
pub struct Drain<'a, K, V> {
    inner: IntoIter<K, V>,
    // The map gets its table back when this is dropped.
    capacity: u32,
    table: &'a mut Table,
    map: PhantomData<&'a mut (K, V)>,
}
impl<K, V> Drop for Drain<'_, K, V> {
    fn drop(&mut self) {
        *self.table = Table {
            capacity: self.capacity,
            left: self.capacity,
        };
    }
}
impl<K, V> Iterator for Drain<'_, K, V> {
    type Item = (K, V);
    fn next(&mut self) -> Option<(K, V)> {
        self.inner.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

// The iterators over one half of each entry.
macro_rules! halves {
    ($($name:ident<$($a:lifetime)?>($inner:ty) => $item:ty, $half:tt;)*) => {$(
        pub struct $name<$($a,)? K, V> {
            inner: $inner,
        }
        impl<$($a,)? K, V> Iterator for $name<$($a,)? K, V> {
            type Item = $item;
            fn next(&mut self) -> Option<$item> {
                match self.inner.next() {
                    Some(entry) => Some(entry.$half),
                    None => None,
                }
            }
            fn size_hint(&self) -> (usize, Option<usize>) {
                self.inner.size_hint()
            }
        }
    )*};
}
halves! {
    Keys<'a>(Iter<'a, K, V>) => &'a K, 0;
    Values<'a>(Iter<'a, K, V>) => &'a V, 1;
    ValuesMut<'a>(IterMut<'a, K, V>) => &'a mut V, 1;
    IntoKeys<>(IntoIter<K, V>) => K, 0;
    IntoValues<>(IntoIter<K, V>) => V, 1;
}
impl<K, V> Clone for Keys<'_, K, V> {
    fn clone(&self) -> Self {
        Keys {
            inner: self.inner.clone(),
        }
    }
}
impl<K, V> Clone for Values<'_, K, V> {
    fn clone(&self) -> Self {
        Values {
            inner: self.inner.clone(),
        }
    }
}
impl<K: fmt::Debug, V> fmt::Debug for Keys<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}
impl<K, V: fmt::Debug> fmt::Debug for Values<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}
// `len` is the trait's own, which compares the bounds of `size_hint`.
macro_rules! exact_size {
    ($($t:ty),*) => {$(impl<K, V> ExactSizeIterator for $t {})*};
}
exact_size!(
    Iter<'_, K, V>, IterMut<'_, K, V>, IntoIter<K, V>, Drain<'_, K, V>, Keys<'_, K, V>,
    Values<'_, K, V>, ValuesMut<'_, K, V>, IntoKeys<K, V>, IntoValues<K, V>
);

// The variants are in std's order, by which the driver numbers them.
pub enum Entry<'a, K, V> {
    Occupied(OccupiedEntry<'a, K, V>),
    Vacant(VacantEntry<'a, K, V>),
}
// Its slot is in use.
pub struct OccupiedEntry<'a, K, V> {
    slot: &'a mut Slot<K, V>,
    table: &'a mut Table,
}
pub struct VacantEntry<'a, K, V> {
    slot: &'a mut Slot<K, V>,
    key: K,
    table: &'a mut Table,
    // The number of entries.
    len: usize,
}
impl<'a, K, V> Entry<'a, K, V> {
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(default),
        }
    }
    pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(default()),
        }
    }
    pub fn or_insert_with_key<F: FnOnce(&K) -> V>(self, default: F) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let value = default(&entry.key);
                entry.insert(value)
            }
        }
    }
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(V::default()),
        }
    }
    pub fn key(&self) -> &K {
        match self {
            Entry::Occupied(entry) => entry.key(),
            Entry::Vacant(entry) => entry.key(),
        }
    }
    pub fn and_modify<F: FnOnce(&mut V)>(self, f: F) -> Self {
        match self {
            Entry::Occupied(mut entry) => {
                f(entry.get_mut());
                Entry::Occupied(entry)
            }
            Entry::Vacant(entry) => Entry::Vacant(entry),
        }
    }
}
impl<'a, K, V> OccupiedEntry<'a, K, V> {
    pub fn key(&self) -> &K {
        match &*self.slot {
            Slot::Full(k, _) => k,
            Slot::Empty => unreachable!(),
        }
    }
    pub fn get(&self) -> &V {
        match &*self.slot {
            Slot::Full(_, v) => v,
            Slot::Empty => unreachable!(),
        }
    }
    pub fn get_mut(&mut self) -> &mut V {
        match self.slot {
            Slot::Full(_, v) => v,
            Slot::Empty => unreachable!(),
        }
    }
    pub fn into_mut(self) -> &'a mut V {
        match self.slot {
            Slot::Full(_, v) => v,
            Slot::Empty => unreachable!(),
        }
    }
    pub fn insert(&mut self, value: V) -> V {
        std::mem::replace(self.get_mut(), value)
    }
    pub fn remove_entry(self) -> (K, V) {
        if ENTRIES_MOVE {
            self.table.erase();
        }
        match self.slot.take() {
            Some(entry) => entry,
            None => unreachable!(),
        }
    }
    pub fn remove(self) -> V {
        self.remove_entry().1
    }
}
impl<'a, K, V> VacantEntry<'a, K, V> {
    pub fn key(&self) -> &K {
        &self.key
    }
    pub fn into_key(self) -> K {
        self.key
    }
    pub fn insert(self, value: V) -> &'a mut V {
        if ENTRIES_MOVE {
            self.table.fill(self.len);
        }
        *self.slot = Slot::Full(self.key, value);
        match self.slot {
            Slot::Full(_, v) => v,
            Slot::Empty => unreachable!(),
        }
    }
}

/// `std::collections::HashSet`: the keys of a `HashMap`, as in std.
pub mod set {
    use super::{HashMap, Slot, Table, ENTRIES_MOVE};
    use std::borrow::Borrow;
    use std::cell::OnceCell;
    use std::fmt;
    use std::hash::{BuildHasher, Hash, RandomState};
    use std::ops::{BitAnd, BitOr, BitXor, Sub};

    pub struct HashSet<T, S> {
        map: HashMap<T, (), S>,
    }

    impl<T> HashSet<T, RandomState> {
        pub fn new() -> Self {
            Self::default()
        }
        pub fn with_capacity(capacity: usize) -> Self {
            HashSet {
                map: HashMap::with_capacity(capacity),
            }
        }
    }
    impl<T, S> HashSet<T, S> {
        pub fn with_hasher(hasher: S) -> Self {
            HashSet {
                map: HashMap::with_hasher(hasher),
            }
        }
        pub fn with_capacity_and_hasher(capacity: usize, hasher: S) -> Self {
            HashSet {
                map: HashMap::with_capacity_and_hasher(capacity, hasher),
            }
        }
        pub fn len(&self) -> usize {
            self.map.len()
        }
        pub fn is_empty(&self) -> bool {
            self.map.is_empty()
        }
        pub fn clear(&mut self) {
            self.map.clear();
        }
        pub fn iter(&self) -> Iter<'_, T> {
            Iter {
                inner: self.map.iter(),
            }
        }
        pub fn drain(&mut self) -> Drain<'_, T> {
            Drain {
                inner: self.map.drain(),
            }
        }
        pub fn retain<F>(&mut self, mut f: F)
        where
            F: FnMut(&T) -> bool,
        {
            self.map.retain(|k, _| f(k));
        }
        pub fn reserve(&mut self, additional: usize) {
            self.map.reserve(additional);
        }
        pub fn shrink_to_fit(&mut self) {
            self.map.shrink_to_fit();
        }
    }
    impl<T: Eq + Hash, S: BuildHasher + Default> HashSet<T, S> {
        pub fn contains<Q: Eq + Hash + ?Sized>(&self, value: &Q) -> bool
        where
            T: Borrow<Q>,
        {
            self.map.contains_key(value)
        }
        pub fn get<Q: Eq + Hash + ?Sized>(&self, value: &Q) -> Option<&T>
        where
            T: Borrow<Q>,
        {
            match self.map.get_key_value(value) {
                Some((k, _)) => Some(k),
                None => None,
            }
        }
        pub fn remove<Q: Eq + Hash + ?Sized>(&mut self, value: &Q) -> bool
        where
            T: Borrow<Q>,
        {
            self.map.remove(value).is_some()
        }
        pub fn take<Q: Eq + Hash + ?Sized>(&mut self, value: &Q) -> Option<T>
        where
            T: Borrow<Q>,
        {
            match self.map.remove_entry(value) {
                Some((k, _)) => Some(k),
                None => None,
            }
        }
        pub fn insert(&mut self, value: T) -> bool {
            self.map.insert(value, ()).is_none()
        }
        pub fn replace(&mut self, value: T) -> Option<T> {
            let len = self.map.make_room(&value);
            self.map.order = OnceCell::new();
            self.map.push(Slot::Empty);
            let Some(node) = &mut self.map.head else {
                unreachable!()
            };
            match super::find(&mut node.next, &value) {
                Some(Slot::Full(k, _)) => Some(std::mem::replace(k, value)),
                _ => {
                    if ENTRIES_MOVE {
                        self.map.table.fill(len);
                    }
                    *node.slot_mut() = Slot::Full(value, ());
                    None
                }
            }
        }
    }
    impl<T: Eq, S> HashSet<T, S> {
        // The slot with an element equal to that of `slot`, an empty one if
        // there is none.
        fn equal(&self, slot: &Slot<T, ()>) -> &Slot<T, ()> {
            let mut equal = &Slot::Empty;
            let mut link = &self.map.head;
            while let Some(node) = link {
                let other = node.slot();
                if matches!((slot, other), (Slot::Full(a, _), Slot::Full(b, _)) if a == b) {
                    equal = other;
                }
                link = &node.next;
            }
            equal
        }
        fn has(&self, slot: &Slot<T, ()>) -> bool {
            matches!(self.equal(slot), Slot::Full(..))
        }
        // The slot of the `i`th element in iteration order.
        fn nth(&self, i: Option<usize>) -> &Slot<T, ()> {
            let order = self.map.order();
            let position = match i {
                Some(i) if i < self.len() => order[i],
                _ => usize::MAX,
            };
            super::slot_at(&self.map.head, position)
        }
        pub fn is_subset(&self, other: &HashSet<T, S>) -> bool {
            let mut subset = true;
            let mut link = &self.map.head;
            while let Some(node) = link {
                subset &= matches!(node.slot(), Slot::Empty) | other.has(node.slot());
                link = &node.next;
            }
            subset
        }
        pub fn is_superset(&self, other: &HashSet<T, S>) -> bool {
            other.is_subset(self)
        }
        pub fn is_disjoint(&self, other: &HashSet<T, S>) -> bool {
            let mut disjoint = true;
            let mut link = &self.map.head;
            while let Some(node) = link {
                disjoint &= !other.has(node.slot());
                link = &node.next;
            }
            disjoint
        }
        // As in std, `union` starts with the larger set and `intersection`
        // looks up the elements of the smaller one.
        pub fn difference<'a>(&'a self, other: &'a HashSet<T, S>) -> Difference<'a, T, S> {
            Difference {
                inner: Chosen::new([self, other], false, Some(false), false),
            }
        }
        pub fn symmetric_difference<'a>(
            &'a self,
            other: &'a HashSet<T, S>,
        ) -> SymmetricDifference<'a, T, S> {
            SymmetricDifference {
                inner: Chosen::new([self, other], false, Some(false), true),
            }
        }
        pub fn intersection<'a>(&'a self, other: &'a HashSet<T, S>) -> Intersection<'a, T, S> {
            let swapped = self.len() > other.len();
            Intersection {
                inner: Chosen::new([self, other], swapped, Some(true), false),
            }
        }
        pub fn union<'a>(&'a self, other: &'a HashSet<T, S>) -> Union<'a, T, S> {
            let swapped = self.len() < other.len();
            Union {
                inner: Chosen::new([self, other], swapped, None, true),
            }
        }
    }
    impl<T: Eq + Clone, S> HashSet<T, S> {
        // Adds the elements of `from`, only those that `other` has or lacks if
        // `wanted` says so, or if `swapped` the equal ones of `other`. `self`
        // has none of them.
        fn copy(&mut self, from: &Self, other: &Self, wanted: Option<bool>, swapped: bool) {
            let mut link = &from.map.head;
            while let Some(node) = link {
                let own = node.slot();
                let equal = other.equal(own);
                let has = matches!(equal, Slot::Full(..));
                let slot = if wanted.is_some_and(|wanted| wanted != has) {
                    &Slot::Empty
                } else if swapped && has {
                    equal
                } else {
                    own
                };
                self.map.push(slot.clone());
                link = &node.next;
            }
        }
    }

    impl<T: Clone, S> Clone for HashSet<T, S> {
        fn clone(&self) -> Self {
            HashSet {
                map: self.map.clone(),
            }
        }
        fn clone_from(&mut self, source: &Self) {
            self.map.clone_from(&source.map);
        }
    }
    impl<T: Eq, S> PartialEq for HashSet<T, S> {
        fn eq(&self, other: &Self) -> bool {
            self.map == other.map
        }
    }
    impl<T: fmt::Debug, S> fmt::Debug for HashSet<T, S> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_set().entries(self.iter()).finish()
        }
    }
    impl<T, S> Default for HashSet<T, S> {
        fn default() -> Self {
            HashSet {
                map: HashMap::default(),
            }
        }
    }
    impl<T: Eq + Hash, S: BuildHasher + Default> Extend<T> for HashSet<T, S> {
        fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
            self.map.extend(iter.into_iter().map(|k| (k, ())));
        }
    }
    impl<'a, T: Eq + Hash + Copy, S: BuildHasher + Default> Extend<&'a T> for HashSet<T, S> {
        fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
            self.extend(iter.into_iter().cloned());
        }
    }
    impl<T: Eq + Hash, S: BuildHasher + Default> FromIterator<T> for HashSet<T, S> {
        fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
            let mut set = Self::default();
            set.extend(iter);
            set
        }
    }
    impl<T: Eq + Hash, const N: usize> From<[T; N]> for HashSet<T, RandomState> {
        fn from(arr: [T; N]) -> Self {
            Self::from_iter(arr)
        }
    }
    impl<'a, T, S> IntoIterator for &'a HashSet<T, S> {
        type Item = &'a T;
        type IntoIter = Iter<'a, T>;
        fn into_iter(self) -> Iter<'a, T> {
            self.iter()
        }
    }
    impl<T, S> IntoIterator for HashSet<T, S> {
        type Item = T;
        type IntoIter = IntoIter<T>;
        fn into_iter(self) -> IntoIter<T> {
            IntoIter {
                inner: self.map.into_iter(),
            }
        }
    }
    // std collects the iterator of the operation, which decides from which set
    // an element that both have comes. The clones are made in another order
    // here: the driver rejects a `Clone` impl of the crate.
    macro_rules! operators {
        ($($trait:ident, $method:ident, |$a:ident, $b:ident, $set:ident| $body:expr;)*) => {$(
            impl<T: Eq + Clone, S> $trait<&HashSet<T, S>> for &HashSet<T, S> {
                type Output = HashSet<T, S>;
                fn $method(self, rhs: &HashSet<T, S>) -> HashSet<T, S> {
                    let ($a, $b, mut $set) = (self, rhs, HashSet::default());
                    $body;
                    if ENTRIES_MOVE {
                        let len = $set.len();
                        $set.map.table = Table::with_capacity::<(T, ())>(len, len);
                    }
                    $set
                }
            }
        )*};
    }
    operators! {
        BitOr, bitor, |a, b, set| {
            set.copy(a, b, None, a.len() < b.len());
            set.copy(b, a, Some(false), false)
        };
        BitAnd, bitand, |a, b, set| set.copy(a, b, Some(true), a.len() > b.len());
        BitXor, bitxor, |a, b, set| {
            set.copy(a, b, Some(false), false);
            set.copy(b, a, Some(false), false)
        };
        Sub, sub, |a, b, set| set.copy(a, b, Some(false), false);
    }

    // The elements of one set, or of one and then of the other, that a set
    // operation chooses. `next` looks for the first one from `seen` on. It does
    // not stop at the position it finds, which is symbolic, and counts its calls,
    // so that symex knows when there are no more: see `HashMap`.
    struct Chosen<'a, T, S> {
        sets: [&'a HashSet<T, S>; 2],
        // Whether the second set comes first.
        swapped: bool,
        // Whether the elements of the set that comes first must be in the other
        // one; None if that does not matter.
        wanted: Option<bool>,
        // Whether those of the other one follow that are not in the first.
        both: bool,
        // At least the number of positions to look at.
        nodes: usize,
        calls: usize,
        seen: usize,
    }
    impl<T, S> Clone for Chosen<'_, T, S> {
        fn clone(&self) -> Self {
            Chosen { ..*self }
        }
    }
    impl<'a, T, S> Chosen<'a, T, S> {
        fn new(
            sets: [&'a HashSet<T, S>; 2],
            swapped: bool,
            wanted: Option<bool>,
            both: bool,
        ) -> Self {
            let [a, b] = sets.map(|set| set.map.nodes);
            Chosen {
                sets,
                swapped,
                wanted,
                both,
                nodes: if both { a + b } else { a.max(b) },
                calls: 0,
                seen: 0,
            }
        }
        // The numbers of nodes and of elements of the set that comes first, and
        // the number of elements of the other one.
        fn sizes(&self) -> (usize, usize, usize) {
            let [a, b] = self.sets.map(|set| (set.map.nodes, set.len()));
            if self.swapped {
                (b.0, b.1, a.1)
            } else {
                (a.0, a.1, b.1)
            }
        }
        // How many elements of each set std's iterators have left.
        fn left(&self) -> (usize, usize) {
            let (nodes, first, second) = self.sizes();
            (
                first.saturating_sub(self.seen),
                second.saturating_sub(self.seen.saturating_sub(nodes)),
            )
        }
    }
    impl<'a, T: Eq, S> Iterator for Chosen<'a, T, S> {
        type Item = &'a T;
        fn next(&mut self) -> Option<&'a T> {
            if self.calls == self.nodes {
                return None;
            }
            let [a, b] = self.sets;
            let mut found = &Slot::Empty;
            let mut position = usize::MAX;
            let mut i = self.calls;
            while i < self.nodes {
                let (in_a, in_b) = if self.swapped {
                    (i.checked_sub(b.map.nodes), Some(i))
                } else {
                    (Some(i), i.checked_sub(a.map.nodes))
                };
                let (of_a, of_b) = (a.nth(in_a), b.nth(in_b));
                let (a_in_b, b_in_a) = (b.has(of_a), a.has(of_b));
                let (first, first_has, second, second_has) = if self.swapped {
                    (of_b, b_in_a, of_a, a_in_b)
                } else {
                    (of_a, a_in_b, of_b, b_in_a)
                };
                let wanted = match self.wanted {
                    Some(wanted) => wanted == first_has,
                    None => true,
                };
                let slot = if matches!(first, Slot::Full(..)) && wanted {
                    first
                } else if matches!(second, Slot::Full(..)) && self.both && !second_has {
                    second
                } else {
                    &Slot::Empty
                };
                if position == usize::MAX && i >= self.seen && matches!(slot, Slot::Full(..)) {
                    found = slot;
                    position = i;
                }
                i += 1;
            }
            self.calls += 1;
            self.seen = position.saturating_add(1);
            match found {
                Slot::Full(k, _) => Some(k),
                Slot::Empty => None,
            }
        }
    }

    // `size_hint` is that of std's iterators, which look for the next element
    // when asked for it.
    macro_rules! operations {
        ($($name:ident, |$first:ident, $second:ident| $hint:expr;)*) => {$(
            pub struct $name<'a, T, S> {
                inner: Chosen<'a, T, S>,
            }
            impl<T, S> Clone for $name<'_, T, S> {
                fn clone(&self) -> Self {
                    $name {
                        inner: self.inner.clone(),
                    }
                }
            }
            impl<'a, T: Eq, S> Iterator for $name<'a, T, S> {
                type Item = &'a T;
                fn next(&mut self) -> Option<&'a T> {
                    self.inner.next()
                }
                fn size_hint(&self) -> (usize, Option<usize>) {
                    let ($first, $second) = self.inner.left();
                    let (lower, upper) = $hint;
                    (lower, Some(upper))
                }
            }
        )*};
    }
    operations! {
        Difference, |first, _second| (0, first);
        Intersection, |first, _second| (0, first);
        SymmetricDifference, |first, second| (0, first + second);
        Union, |first, second| (first, first + second);
    }

    impl<K> Clone for Iter<'_, K> {
        fn clone(&self) -> Self {
            Iter {
                inner: self.inner.clone(),
            }
        }
    }
    impl<K: fmt::Debug> fmt::Debug for Iter<'_, K> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_list().entries(self.clone()).finish()
        }
    }
    macro_rules! keys {
        ($($name:ident<$($a:lifetime)?> => $item:ty;)*) => {$(
            pub struct $name<$($a,)? K> {
                inner: super::$name<$($a,)? K, ()>,
            }
            impl<$($a,)? K> Iterator for $name<$($a,)? K> {
                type Item = $item;
                fn next(&mut self) -> Option<$item> {
                    match self.inner.next() {
                        Some((k, _)) => Some(k),
                        None => None,
                    }
                }
                fn size_hint(&self) -> (usize, Option<usize>) {
                    self.inner.size_hint()
                }
            }
            impl<$($a,)? K> ExactSizeIterator for $name<$($a,)? K> {}
        )*};
    }
    keys! {
        Iter<'a> => &'a K;
        IntoIter<> => K;
        Drain<'a> => K;
    }
}
