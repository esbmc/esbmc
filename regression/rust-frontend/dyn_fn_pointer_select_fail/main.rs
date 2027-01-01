fn double(x: u8) -> u8 {
    x.wrapping_mul(2)
}
fn inc(x: u8) -> u8 {
    x.wrapping_add(1)
}

fn main() {
    let x = esbmc::any_u8();
    let f: fn(u8) -> u8 = if esbmc::any_bool() { double } else { inc };
    let boxed: Box<dyn Fn(u8) -> u8> = Box::new(f);
    assert!(boxed(x) == x.wrapping_mul(2));
}
