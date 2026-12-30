use std::sync::OnceLock;

fn main() {
    let cell = OnceLock::<u8>::new();
    if esbmc::any_bool() {
        let _ = cell.set(3);
        assert!(format!("{cell:?}") == "OnceLock(3)");
    } else {
        let s = format!("{cell:?}");
        assert!(s == "OnceLock(3)");
    }
}
