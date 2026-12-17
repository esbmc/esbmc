fn stop() -> ! {
    panic!("stopped")
}

fn main() {
    let f: fn() -> ! = stop;
    f();
}
