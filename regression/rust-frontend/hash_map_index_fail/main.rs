use std::collections::HashMap;

fn main() {
    let m = HashMap::from([(1u8, 2u8)]);
    assert!(m[&esbmc::any_u8()] == 2);
}
