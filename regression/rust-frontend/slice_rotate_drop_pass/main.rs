use std::cell::Cell;

struct Log<'a>(u32, &'a Cell<u32>);
impl Drop for Log<'_> {
    fn drop(&mut self) {
        self.1.set(self.1.get() * 10 + self.0);
    }
}

fn main() {
    let order = Cell::new(0);
    {
        let mut a = [Log(1, &order), Log(2, &order), Log(3, &order)];
        a.rotate_left(1);
        assert!(order.get() == 0);
    }
    assert!(order.get() == 231);
}
