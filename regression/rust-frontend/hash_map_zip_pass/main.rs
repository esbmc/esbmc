use std::collections::HashMap;

fn main() {
    let m = HashMap::from([(1u8, 10u32), (2, 20)]);
    assert!(m
        .keys()
        .zip(m.values())
        .all(|(k, v)| u32::from(*k) * 10 == *v));
}
