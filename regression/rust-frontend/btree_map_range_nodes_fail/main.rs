use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::new();
    for k in 0..12u8 {
        m.insert(k, k);
    }
    // Six keys, in two leaves.
    let mut count = 0;
    for _ in m.range(3..9) {
        count += 1;
    }
    assert!(count == 7);
}
