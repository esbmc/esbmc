use std::sync::OnceLock;

fn main() {
    let cell = OnceLock::new();
    if esbmc::any_bool() {
        let _ = cell.set(3u8);
    }
    let s = format!("{cell:?}");
    assert!(s.as_bytes()[9] == b'3');
}
