use std::cell::OnceCell;

fn main() {
    let cell = OnceCell::new();
    assert!(format!("{cell:?}") == "OnceCell(<uninit>)");
    let _ = cell.set(3u8);
    assert!(format!("{cell:?}") == "OnceCell(3)");
    assert!(cell.into_inner() == Some(3));
}
