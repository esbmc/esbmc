// Each key is dropped once.
struct Key<'a>(u8, &'a std::cell::Cell<u32>);
impl PartialEq for Key<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for Key<'_> {}
impl PartialOrd for Key<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Key<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}
impl Drop for Key<'_> {
    fn drop(&mut self) {
        self.1.set(self.1.get() + 1);
    }
}
fn main() {
    let drops = std::cell::Cell::new(0);
    let mut v = vec![4u8, esbmc::any_u8()];
    v.sort_by_cached_key(|x| Key(*x, &drops));
    assert!(drops.get() == 2);
}
