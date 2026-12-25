use std::collections::LinkedList;
static mut NEXT: u8 = 0;
struct Ordered(u8);
impl Drop for Ordered {
    fn drop(&mut self) {
        unsafe {
            assert!(NEXT == self.0);
            NEXT += 1;
        }
    }
}
fn main() {
    let first = esbmc::any_bool() as u8;
    let mut list = LinkedList::new();
    list.push_back(Ordered(first));
    list.push_back(Ordered(1 - first));
}
