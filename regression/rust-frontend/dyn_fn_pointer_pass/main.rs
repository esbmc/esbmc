fn double(x: u8) -> u8 {
    x.wrapping_mul(2)
}
fn inc(x: u8) -> u8 {
    x.wrapping_add(1)
}

fn call(f: &dyn Fn(u8) -> u8, x: u8) -> u8 {
    f(x)
}

fn main() {
    let x = esbmc::any_u8();
    let first = esbmc::any_bool();
    let f: fn(u8) -> u8 = if first { double } else { inc };
    let expected = if first {
        x.wrapping_mul(2)
    } else {
        x.wrapping_add(1)
    };
    assert!(call(&f, x) == expected);
    let boxed: Box<dyn Fn(u8) -> u8> = Box::new(f);
    assert!(boxed(x) == expected);
    assert!(boxed(x) == expected);
}
