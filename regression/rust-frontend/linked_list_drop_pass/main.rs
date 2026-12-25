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
    let mut list = LinkedList::new();
    list.push_back(Ordered(2));
    list.push_front(Ordered(1));
    list.push_front(Ordered(0));
    list.push_back(Ordered(3));
    let mut iter = list.into_iter();
    drop(iter.next());
    drop(iter);
    assert!(unsafe { NEXT } == 4);
}
