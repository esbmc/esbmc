use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 5u8)]);
    let limit = esbmc::any_u8();
    m.retain(|_, v| *v < limit);
    assert!(m.len() == 1);
}
