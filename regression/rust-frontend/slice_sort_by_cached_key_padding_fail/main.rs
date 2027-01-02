#[repr(C)]
#[derive(PartialEq, Eq)]
struct Key(u8, u16);
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Key) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Key {
    fn cmp(&self, other: &Key) -> std::cmp::Ordering {
        let byte = |k: &Key| unsafe { *(k as *const Key as *const u8).add(1) };
        byte(self).cmp(&byte(other))
    }
}
fn main() {
    let mut v = [2u8, 1];
    v.sort_by_cached_key(|x| Key(*x, 0));
}
