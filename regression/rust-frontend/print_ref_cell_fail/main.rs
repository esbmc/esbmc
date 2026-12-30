use std::cell::RefCell;
use std::fmt;

struct Reader<'a>(&'a RefCell<u8>);
impl fmt::Debug for Reader<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let free = self.0.try_borrow_mut().is_ok();
        assert!(free);
        f.write_str("r")
    }
}
fn main() {
    let count = RefCell::new(0);
    println!("{:?}", RefCell::new(Reader(&count)));
    let _shared = count.borrow();
    println!("{:?}", RefCell::new(Reader(&count)));
}
