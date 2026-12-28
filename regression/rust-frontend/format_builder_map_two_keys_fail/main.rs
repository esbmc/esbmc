use std::fmt;

struct M;
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().key(&1u8).key(&2u8).finish()
    }
}
fn main() {
    let _ = format!("{M:?}");
}
