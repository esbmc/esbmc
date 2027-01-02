fn double(x: u8) -> u8 {
    x * 2
}

fn main() {
    let k = esbmc::any_u8();
    esbmc::assume(k < 50);
    let pick = esbmc::any_bool();
    let f: Box<dyn FnOnce(u8) -> u8> = if pick {
        Box::new(move |v| v + k)
    } else {
        Box::new(double)
    };
    let r = f(90);
    assert!(r == 90 + k);
}
