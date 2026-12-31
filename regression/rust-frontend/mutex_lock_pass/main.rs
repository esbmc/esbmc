use std::sync::Mutex;

fn main() {
    let x = esbmc::any_u8();
    let m = Mutex::new(x);
    {
        let mut g = m.lock().unwrap();
        *g = g.wrapping_add(1);
    }
    assert!(*m.lock().unwrap() == x.wrapping_add(1));
}
