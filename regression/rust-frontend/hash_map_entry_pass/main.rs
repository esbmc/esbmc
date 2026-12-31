use std::collections::hash_map::Entry;
use std::collections::HashMap;

fn main() {
    let mut counts: HashMap<char, u32> = HashMap::new();
    for c in ['a', 'b', 'a'] {
        *counts.entry(c).or_insert(0) += 1;
    }
    assert!(counts[&'a'] == 2 && counts[&'b'] == 1);
    counts.entry('a').and_modify(|n| *n = 7).or_default();
    assert!(*counts.entry('c').or_insert_with(|| 5) == 5);
    match counts.entry('a') {
        Entry::Occupied(entry) => assert!(entry.remove() == 7),
        Entry::Vacant(_) => unreachable!(),
    }
    match counts.entry('a') {
        Entry::Occupied(_) => unreachable!(),
        Entry::Vacant(entry) => assert!(*entry.insert(9) == 9),
    }
    assert!(counts.len() == 3);
}
