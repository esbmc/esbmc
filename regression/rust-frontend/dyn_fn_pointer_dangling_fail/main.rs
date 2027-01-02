fn inc(x: u8) -> u8 {
    x.wrapping_add(1)
}

fn main() {
    let x = esbmc::any_u8();
    let raw: *const dyn Fn(u8) -> u8;
    {
        let boxed: Box<fn(u8) -> u8> = Box::new(inc);
        raw = &*boxed as *const fn(u8) -> u8;
    }
    unsafe { (*raw)(x) };
}
