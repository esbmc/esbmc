use std::collections::HashMap;

fn main() {
    let m: HashMap<u8, u8> = HashMap::with_capacity(4);
    assert!(m.capacity() == 4);
}
