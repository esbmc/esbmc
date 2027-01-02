use std::fmt;

struct M;
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let key: &dyn fmt::Debug = if f.alternate() { &1u8 } else { &true };
        f.debug_map().entry(key, &2u8).finish()
    }
}
fn main() {
    assert!(format!("{M:?}") == "{true: 2}");
    assert!(format!("{M:#?}") == "{\n    true: 2,\n}");
}
