use std::collections::BTreeMap;

fn main() {
    let mut m: BTreeMap<u8, u8> = BTreeMap::new();
    m.insert(1, esbmc::any_u8());
    assert!(m[&1] != 9);
}
