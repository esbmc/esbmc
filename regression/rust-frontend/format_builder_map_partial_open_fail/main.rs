use std::fmt;

struct M;
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().key(&1u8).finish_non_exhaustive()
    }
}
fn main() {
    let _ = format!("{M:?}");
}
