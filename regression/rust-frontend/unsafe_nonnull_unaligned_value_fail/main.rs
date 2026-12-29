use core::ptr::NonNull;

fn main() {
    let a = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let p = NonNull::new(a.as_ptr() as *mut u8).unwrap();
    let v = unsafe { p.add(1).cast::<u32>().read_unaligned() };
    assert!(v == 0x0203_0405);
}
