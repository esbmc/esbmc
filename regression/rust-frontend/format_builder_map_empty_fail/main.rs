use std::fmt;

struct M;
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().finish_non_exhaustive()?;
        f.debug_map().finish()
    }
}
fn main() {
    let s = format!("{M:#?}");
    assert!(s == "{\n    ..\n}{}");
}
