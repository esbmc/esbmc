use std::fmt;

struct Nested;
impl fmt::Debug for Nested {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", Some(()))
    }
}
struct T;
impl fmt::Debug for T {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut t = f.debug_tuple("T");
        t.field(&()).finish()?;
        t.field(&Nested).finish_non_exhaustive()
    }
}
fn main() {
    let s = format!("{T:#?}");
    assert!(s == "T(\n    (),\n)    Some(()),\n    ..\n)");
}
