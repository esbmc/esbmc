use std::ptr::NonNull;

fn main() {
    let mut a = [esbmc::any_u8(); 4];
    let p = NonNull::new(a.as_mut_ptr()).unwrap();
    let mut q = unsafe { p.add(4) };
    let _r: &mut u8 = unsafe { q.as_mut() };
}
