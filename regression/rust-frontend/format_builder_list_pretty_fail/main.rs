use std::fmt;

struct L;
impl fmt::Debug for L {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entry(&1u8).finish_non_exhaustive()?;
        f.debug_set().entry(&[2u8]).finish_non_exhaustive()
    }
}
fn main() {
    let s = format!("{L:#?}");
    assert!(s == "[\n    1,\n    ..,\n]{\n    [\n        2,\n    ],\n    ..,\n}");
}
