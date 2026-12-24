#[repr(u8)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Level {
    Low = 1,
    High = 2,
}

fn main() {
    let level = Some(Level::High);
    let none: Option<Level> = None;
    let mut byte = esbmc::any_u8();
    esbmc::assume(byte == 1 || byte == 2);
    let p = &raw const byte as *const Option<Level>;
    let some = unsafe { matches!(*p, Some(_)) };
    assert!(some);
    byte = 1;
    assert!(byte == 1 && level.is_some() && none.is_none());
}
