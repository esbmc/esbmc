use std::collections::BTreeMap;

// 12 keys take two leaves and a root.
fn main() {
    let x = esbmc::any_u8();
    let mut m = BTreeMap::new();
    for k in 0..12u8 {
        m.insert(k, x ^ k);
    }
    for v in m.values_mut() {
        *v ^= x;
    }
    for (_, v) in m.iter_mut() {
        *v = v.wrapping_add(x);
    }
    assert!(m[&0] == x && m[&6] == x.wrapping_add(7) && m[&11] == x.wrapping_add(11));
}
