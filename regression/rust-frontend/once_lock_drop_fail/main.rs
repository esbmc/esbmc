use std::cell::Cell;
use std::sync::OnceLock;

struct Count<'a>(&'a Cell<u8>);
impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let drops = Cell::new(0);
    {
        let cell = OnceLock::new();
        let empty: OnceLock<Count> = OnceLock::new();
        assert!(cell.set(Count(&drops)).is_ok());
        assert!(cell.set(Count(&drops)).is_err());
        assert!(drops.get() == 1);
        assert!(empty.get().is_none());
    }
    assert!(drops.get() == 1);
}
