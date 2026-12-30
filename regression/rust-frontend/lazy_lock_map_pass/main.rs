use std::collections::HashMap;
use std::sync::LazyLock;

static CODES: LazyLock<HashMap<u8, u16>> = LazyLock::new(|| HashMap::from([(1, 10), (2, 20)]));

fn main() {
    let key = esbmc::any_u8();
    match CODES.get(&key) {
        Some(code) => assert!(*code == u16::from(key) * 10),
        None => assert!(key != 1 && key != 2),
    }
}
