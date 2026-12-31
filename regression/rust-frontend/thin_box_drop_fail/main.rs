#![feature(thin_box)]
use std::boxed::ThinBox;
use std::cell::Cell;

struct Add<'a>(&'a Cell<u32>, u8);
impl Drop for Add<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + self.1 as u32);
    }
}
trait Any {}
impl Any for Add<'_> {}

fn main() {
    let x = esbmc::any_u8();
    let sum = Cell::new(0);
    drop(ThinBox::new(Add(&sum, x)));
    drop(ThinBox::<[Add]>::new_unsize([Add(&sum, x), Add(&sum, 1)]));
    let b: ThinBox<dyn Any + '_> = ThinBox::new_unsize(Add(&sum, 2));
    assert!(sum.get() == 2 * x as u32 + 1);
    drop(b);
    assert!(sum.get() == 2 * x as u32 + 1 || x > 9);
}
