#[repr(u8)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Gap {
    Low = 1,
    High = 5,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x <= 5);
    let p = &raw const x as *const Option<Gap>;
    let some = unsafe { (*p).is_some() };
    assert!(some == (x != 0));
}
