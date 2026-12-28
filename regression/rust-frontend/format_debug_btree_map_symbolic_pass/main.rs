use std::collections::BTreeMap;

fn main() {
    let b = esbmc::any_bool();
    let map = BTreeMap::from([(1u8, b)]);
    let s = format!("{map:?}");
    assert!(s == if b { "{1: true}" } else { "{1: false}" });
}
