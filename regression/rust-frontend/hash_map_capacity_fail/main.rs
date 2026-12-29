use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 2u8)]);
    m.reserve(esbmc::any_usize());
}
