#![feature(thin_box)]
use std::boxed::ThinBox;

trait Id {
    fn id(&self) -> u8;
}
struct A;
impl Id for A {
    fn id(&self) -> u8 {
        1
    }
}
struct B;
impl Id for B {
    fn id(&self) -> u8 {
        2
    }
}

fn main() {
    let unit = ThinBox::new(());
    let slice = ThinBox::<[u64]>::new_unsize([0; 0]);
    let units = ThinBox::<[()]>::new_unsize([(); 5]);
    let a: ThinBox<dyn Id> = ThinBox::new_unsize(A);
    let b: ThinBox<dyn Id> = ThinBox::new_unsize(B);
    assert!(*unit == () && slice.is_empty() && units.len() == 5);
    assert!(a.id() == 1 && b.id() == 2);
}
