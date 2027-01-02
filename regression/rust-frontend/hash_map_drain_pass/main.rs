use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 10u16), (2, 20)]);
    let keys = m.keys();
    assert!(keys.clone().count() == 2 && keys.map(|k| *k).sum::<u8>() == 3);
    let mut copy = m.clone();
    assert!(copy.drain().map(|(_, v)| v).sum::<u16>() == 30);
    assert!(copy.is_empty() && copy != m);
    m.clear();
    assert!(copy == m);
}
