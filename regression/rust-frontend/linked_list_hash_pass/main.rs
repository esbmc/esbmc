use std::collections::LinkedList;
use std::hash::{Hash, Hasher};
struct Sum(u64);
impl Hasher for Sum {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = self.0 * 3 + *b as u64;
        }
    }
}
fn hash(list: &LinkedList<u8>) -> u64 {
    let mut state = Sum(0);
    list.hash(&mut state);
    state.finish()
}
fn main() {
    let x = esbmc::any_u8();
    let list = LinkedList::from([x, 2]);
    assert!(hash(&list) == hash(&list.clone()));
}
