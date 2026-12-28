use std::fmt;

struct M(bool);
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        map.entry(&1u8, &true).entries([(2u8, false)]);
        map.key(&()).value(&3u8);
        if self.0 {
            map.finish_non_exhaustive()
        } else {
            map.finish()
        }
    }
}
fn main() {
    assert!(format!("{:?}", M(true)) == "{1: true, 2: false, (): 3, ..}");
    let s = format!("{:?}", M(false));
    assert!(s == "{1: true, 2: false, 3: ()}");
}
