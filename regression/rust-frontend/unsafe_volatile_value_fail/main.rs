use std::ptr;

fn main() {
    let mut y: u16 = 0;
    unsafe {
        ptr::write_volatile(&mut y, 3);
        assert!(ptr::read_volatile(&y) == 4);
    }
}
