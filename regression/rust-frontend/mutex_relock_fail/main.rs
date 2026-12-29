use std::sync::Mutex;

fn main() {
    let m = Mutex::new(esbmc::any_u8());
    let _held = m.lock().unwrap();
    let _again = m.lock().unwrap();
}
