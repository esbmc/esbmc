use std::ptr::NonNull;

trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

fn main() {
    let mut b: Box<dyn T> = Box::new(5u32);
    assert!(b.get() == 5);
    let words = NonNull::from(&mut b).cast::<[usize; 2]>();
    let vtable = unsafe { words.read()[1] };
    assert!(vtable < 1000);
}
