use std::fmt;

struct L;
impl fmt::Debug for L {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        list.entry(&1u8).finish()?;
        list.entry(&2u8).finish()
    }
}
fn main() {
    assert!(format!("{L:#?}") == "[\n    1,\n]    2,\n]");
    let s = format!("{L:?}");
    assert!(s == "[1], 2]");
}
