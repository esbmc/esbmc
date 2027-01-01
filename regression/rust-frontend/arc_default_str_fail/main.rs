use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let mut name: Arc<str> = Arc::default();
    let bytes: Arc<[u8]> = Arc::default();
    if x > 7 {
        name = Arc::from("ab");
    }
    assert!(name.len() <= 2);
    assert!(Arc::strong_count(&bytes) == 3);
}
