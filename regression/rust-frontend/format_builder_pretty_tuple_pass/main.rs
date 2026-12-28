use std::fmt;

struct T;
impl fmt::Debug for T {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("").field(&()).finish_non_exhaustive()?;
        f.debug_tuple("").field(&()).finish()
    }
}
fn main() {
    let s = format!("{T:#?}");
    assert!(s == "(\n    (),\n    ..\n)(\n    (),\n)");
}
