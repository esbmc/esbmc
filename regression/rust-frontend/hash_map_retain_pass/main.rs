use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 10u8), (2, 20)]);
    m.retain(|k, _| *k != 2);
    assert!(m.len() == 1 && m[&1] == 10);
}
