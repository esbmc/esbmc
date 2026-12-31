use std::fmt;

struct M;
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        map.entry(&1u8, &2u8).finish()?;
        map.entry(&3u8, &4u8).finish()
    }
}
fn main() {
    let s = format!("{M:#?}");
    assert!(s == "{\n    1: 2,\n}    3: 4,\n}");
}
