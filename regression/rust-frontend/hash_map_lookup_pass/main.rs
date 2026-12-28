use std::collections::HashMap;

fn main() {
    let mut m = HashMap::with_capacity(4);
    let key = esbmc::any_u8();
    assert!(m.insert(1u8, 10u16).is_none());
    let old = m.insert(key, 20);
    assert!(old.is_some() == (key == 1));
    assert!(m[&key] == 20);
    assert!(m.len() == if key == 1 { 1 } else { 2 });
    assert!(m.get(&1) == Some(if key == 1 { &20 } else { &10 }));
    if let Some(v) = m.get_mut(&key) {
        *v += 1;
    }
    assert!(m.remove(&key) == Some(21));
    assert!(!m.contains_key(&key));
    assert!(m.remove_entry(&key).is_none());
    m.clear();
    assert!(m.is_empty());
}
