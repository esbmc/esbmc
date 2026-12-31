use std::cell::LazyCell;

fn main() {
    let cell = LazyCell::new(|| 3u8);
    assert!(format!("{cell:?}") == "LazyCell(<uninit>)");
    assert!(*cell == 3);
    assert!(format!("{cell:?}") == "LazyCell(3)");
}
