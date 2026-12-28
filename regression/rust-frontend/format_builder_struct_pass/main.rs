use std::fmt;

struct S(bool);
impl fmt::Debug for S {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("S");
        s.field("x", &());
        if self.0 {
            s.finish_non_exhaustive()
        } else {
            s.field("y", &true).finish()
        }
    }
}
fn main() {
    assert!(format!("{:?}", S(true)) == "S { x: (), .. }");
    let s = format!("{:?}", S(false));
    assert!(s == "S { x: (), y: true }");
}
