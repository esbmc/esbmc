use std::ptr;

fn main() {
    let x: u16 = esbmc::any_u16();
    let mut y: u16 = 0;
    unsafe {
        ptr::write_volatile(&mut y, x);
        assert!(ptr::read_volatile(&y) == x);
    }
    let mut a = [0u8; 4];
    let i: usize = esbmc::any_usize();
    esbmc::assume(i < 4);
    unsafe { ptr::write_volatile(a.as_mut_ptr().add(i), 9) };
    assert!(a[i] == 9);
}
