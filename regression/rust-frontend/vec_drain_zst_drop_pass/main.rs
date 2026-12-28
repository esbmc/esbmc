static mut DROPS: u32 = 0;

struct D;

impl Drop for D {
    fn drop(&mut self) {
        unsafe { DROPS += 1 };
    }
}

fn main() {
    let mut v = vec![D, D, D];
    let mut it = v.drain(..2);
    it.next();
    assert!(unsafe { DROPS } == 1);
    drop(it);
    assert!(v.len() == 1);
    assert!(unsafe { DROPS } == 2);
}
