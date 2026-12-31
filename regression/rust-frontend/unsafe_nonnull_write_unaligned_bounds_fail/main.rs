use core::ptr::NonNull;

fn main() {
    let mut a = [0u8; 8];
    let p = NonNull::new(a.as_mut_ptr()).unwrap();
    let i = esbmc::any_usize();
    esbmc::assume(i <= 5);
    unsafe { p.add(i).cast::<u32>().write_unaligned(1) };
}
