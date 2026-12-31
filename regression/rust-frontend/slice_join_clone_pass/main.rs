use std::cell::Cell;

struct Counted<'a>(u8, &'a Cell<u32>, &'a Cell<u32>);
impl Clone for Counted<'_> {
    fn clone(&self) -> Self {
        self.1.set(self.1.get() + 1);
        Counted(self.0, self.1, self.2)
    }
}
impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.2.set(self.2.get() + 1);
    }
}

fn main() {
    let (clones, drops) = (Cell::new(0), Cell::new(0));
    let new = |x| Counted(x, &clones, &drops);
    let parts = [[new(1)], [new(2)]];
    let s = parts.join(&new(9));
    assert!(clones.get() == 3 && drops.get() == 1);
    assert!(s[0].0 == 1 && s[1].0 == 9 && s[2].0 == 2);
    drop(s);
    assert!(drops.get() == 4);
}
