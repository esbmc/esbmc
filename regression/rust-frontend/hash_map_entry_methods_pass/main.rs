use std::collections::hash_map::Entry;
use std::collections::HashMap;

fn main() {
    let mut m: HashMap<u8, u16> = HashMap::from([(1, 11)]);
    assert!(*m.entry(4).or_insert_with_key(|k| u16::from(*k)) == 4);
    assert!(*m.entry(4).key() == 4);
    if let Entry::Vacant(entry) = m.entry(5) {
        assert!(*entry.key() == 5 && entry.into_key() == 5);
    }
    if let Entry::Occupied(mut entry) = m.entry(4) {
        *entry.get_mut() += 1;
        assert!(*entry.key() == 4 && *entry.get() == 5);
        assert!(entry.insert(6) == 5);
        assert!(entry.remove_entry() == (4, 6));
    }
    assert!(m.len() == 1 && m.get(&1) == Some(&11));
}
