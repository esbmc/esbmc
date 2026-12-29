use std::collections::BTreeMap;

fn main() {
    let x = esbmc::any_u8();
    let mut m = BTreeMap::from([(1u8, x), (2, 3), (3, x)]);
    m.retain(|k, _| *k != 2);
    assert!(m.len() == 2 && m[&1] == x && m[&3] == x);
}
