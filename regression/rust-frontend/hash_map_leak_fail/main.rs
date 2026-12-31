use std::collections::HashMap;

fn main() {
    let m = HashMap::from([(1u8, 1u8)]);
    std::mem::forget(m);
}
