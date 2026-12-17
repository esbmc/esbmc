fn stop() -> ! {
    panic!("stopped")
}

fn main() {
    let f: fn() -> ! = stop;
    let x = esbmc::any_u8();
    if x > 200 && x < 100 {
        f();
    }
}
