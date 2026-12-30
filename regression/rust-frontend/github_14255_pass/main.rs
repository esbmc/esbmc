use std::mem::MaybeUninit;

fn main() {
    let mut m: [MaybeUninit<u8>; 2] = [MaybeUninit::uninit(); 2];
    m[0] = MaybeUninit::new(1);
    let mut a = [1u64; 4];
    let b = [2u64; 4];
    let mut r = 0;
    while r < 32 {
        for (x, y) in a.iter_mut().zip(b.iter()) {
            *x += *y;
        }
        r += 1;
    }
    assert!(a[1] == 65);
    assert!(unsafe { m[0].assume_init() } == 1);
}
