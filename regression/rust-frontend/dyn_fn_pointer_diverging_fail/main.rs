enum Never {}

fn stop(x: u8) -> Never {
    assert!(x > 9, "small");
    panic!("stopped")
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 9);
    let f: &dyn Fn(u8) -> Never = &(stop as fn(u8) -> Never);
    match f(x) {}
}
