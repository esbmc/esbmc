use std::fmt;

struct S;
impl fmt::Debug for S {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S").field("x", &()).finish_non_exhaustive()
    }
}
fn main() {
    let s = format!("{S:#?}");
    assert!(s == "S {\n    x: (),\n    ..\n}");
}
