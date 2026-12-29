#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {
    Low = 1,
    High = 2,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 1);
    let level = unsafe { *(&x as *const u8 as *const Level) };
    assert!(level as u8 >= 1);
}
