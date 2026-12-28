use std::fmt;

struct S;
impl fmt::Debug for S {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("S");
        s.field("x", &()).finish()?;
        s.field("y", &()).finish()
    }
}
fn main() {
    let s = format!("{S:#?}");
    assert!(s == "S {\n    x: (),\n}    y: (),\n}");
}
