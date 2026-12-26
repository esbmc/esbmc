use std::collections::BTreeMap;

fn main() {
    let x = esbmc::any_u8();
    let mut m = BTreeMap::new();
    // A node holds 11 keys: the twelfth splits it.
    for k in 0..12u8 {
        m.insert(k, x);
    }
    assert!(m.len() == 12 && m[&0] == x && m[&11] == x);
    let mut next = 0;
    for (k, v) in m {
        assert!(k == next && v == x);
        next += 1;
    }
    assert!(next == 12);
}
