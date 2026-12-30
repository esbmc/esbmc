use std::sync::OnceLock;

fn main() {
    let cell = OnceLock::from(3u8);
    assert!(format!("{cell:?}") == "OnceLock(3)");
}
