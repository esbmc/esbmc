#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {
    Low = 1,
    High = 2,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x == 1 || x == 2);
    let p = &x as *const u8 as *const Level;
    let level = unsafe { *p };
    assert!(level as u8 == x);
    let high = unsafe { matches!(*p, Level::High) };
    assert!(high == (x == 2));
}
