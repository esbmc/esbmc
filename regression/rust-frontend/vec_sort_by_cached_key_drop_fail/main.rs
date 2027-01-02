struct Key(u8);
impl PartialEq for Key {
    fn eq(&self, other: &Key) -> bool {
        self.0 == other.0
    }
}
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Key) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Key {
    fn cmp(&self, other: &Key) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}
impl Drop for Key {
    fn drop(&mut self) {
        assert!(self.0 != 9);
    }
}
fn main() {
    let mut v = vec![4u8, esbmc::any_u8()];
    v.sort_by_cached_key(|x| Key(*x));
}
