use std::fmt;

struct S;
impl fmt::Debug for S {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S").finish_non_exhaustive()?;
        f.debug_struct("S").finish()?;
        f.debug_tuple("T").finish_non_exhaustive()?;
        f.debug_tuple("").field(&()).finish_non_exhaustive()
    }
}
fn main() {
    let s = format!("{S:?}");
    assert!(s == "S { .. }S {}T(..)((), ..)");
}
