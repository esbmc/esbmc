#[repr(u8)]
enum Level {
    Low = 1,
    High = 2,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x == 1 || x == 2);
    let mut level = Level::Low;
    unsafe { *(&raw mut level as *mut u8) = x };
    let high = match level {
        Level::Low => false,
        Level::High => true,
    };
    assert!(high == (x == 2));
}
