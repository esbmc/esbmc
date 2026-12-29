fn run(f: Box<dyn FnOnce(u8) -> u8>, x: u8) -> u8 {
    f(x)
}

fn main() {
    let k = esbmc::any_u8();
    esbmc::assume(k < 50);
    let x = 90;
    let pick = esbmc::any_bool();
    let f: Box<dyn FnOnce(u8) -> u8> = if pick {
        Box::new(move |v| v + k)
    } else {
        Box::new(move |v| v * 2)
    };
    let r = run(f, x);
    if pick {
        assert!(r == x + k);
    } else {
        assert!(r == x * 2);
    }
}
