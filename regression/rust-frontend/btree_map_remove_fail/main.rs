use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::from([(1u8, 7u8), (3, esbmc::any_u8())]);
    m.remove(&1);
    let (_, v) = m.pop_first().unwrap();
    assert!(v == 7);
}
