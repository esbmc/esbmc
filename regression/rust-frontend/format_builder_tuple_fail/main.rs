use std::fmt;

struct T(u8);
impl fmt::Debug for T {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut t = f.debug_tuple("T");
        for i in 0..self.0 {
            t.field(&i);
        }
        t.finish()
    }
}
fn main() {
    let s = format!("{:?} {:?}", T(0), T(2));
    assert!(s == "T() T(0, 1)");
}
