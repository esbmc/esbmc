use std::sync::Mutex;

fn main() {
    let m = Mutex::new(Box::new(esbmc::any_u8() & 0x7f));
    **m.lock().unwrap() += 1;
    assert!(**m.lock().unwrap() >= 1);
}
