use std::fmt;
use std::fmt::Write;

struct E;
impl fmt::Debug for E {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("e")?;
        Err(fmt::Error)
    }
}
struct M(bool);
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        if self.0 {
            map.key(&E).key(&1u8);
        } else {
            map.key(&1u8).value(&E).value(&2u8);
        }
        map.finish()
    }
}
fn main() {
    let mut s = String::new();
    assert!(write!(s, "{:?}", M(true)).is_err());
    assert!(s == "{e");
    s.clear();
    let result = write!(s, "{:?}", M(false));
    assert!(s == "{1: e");
    assert!(result.is_err());
}
