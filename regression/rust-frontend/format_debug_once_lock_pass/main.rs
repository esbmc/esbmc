use std::sync::OnceLock;

fn main() {
    let cell = OnceLock::new();
    assert!(format!("{cell:?}") == "OnceLock(<uninit>)");
    let _ = cell.set(3u8);
    assert!(format!("{cell:?}") == "OnceLock(3)");
    assert!(cell.into_inner() == Some(3));
}
