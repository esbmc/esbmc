use std::sync::Once;

fn main() {
    let once = Once::new();
    if esbmc::any_bool() {
        once.call_once(|| ());
    }
    once.wait();
}
