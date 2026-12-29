use std::ptr::NonNull;

fn main() {
    let mut a = [10u16, 20, 30];
    let base = NonNull::new(a.as_mut_ptr()).unwrap();
    let q = unsafe { base.add(3) };
    unsafe { base.swap(q) };
}
