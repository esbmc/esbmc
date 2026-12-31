use core::ptr::NonNull;

fn main() {
    let a = [0u8; 8];
    let p = NonNull::new(a.as_ptr() as *mut u8).unwrap();
    let i = esbmc::any_usize();
    esbmc::assume(i <= 5);
    let v = unsafe { p.add(i).cast::<u32>().read_unaligned() };
    assert!(v == 0);
}
