use std::sync::Mutex;

fn main() {
    let m = Mutex::new(esbmc::any_u8());
    for _ in 0..3 {
        let g = m.lock().unwrap();
        drop(g);
    }
    let _g = m.lock().unwrap();
}
