use std::cell::OnceCell;

fn main() {
    let cell = OnceCell::<u8>::new();
    if esbmc::any_bool() {
        let _ = cell.set(3);
        assert!(format!("{cell:?}") == "OnceCell(3)");
    } else {
        let s = format!("{cell:?}");
        assert!(s == "OnceCell(3)");
    }
}
