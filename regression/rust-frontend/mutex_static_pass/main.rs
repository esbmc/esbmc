use std::sync::Mutex;

static COUNTER: Mutex<u8> = Mutex::new(0);

fn bump() {
    let mut g = COUNTER.lock().unwrap();
    *g = g.wrapping_add(1);
}

fn main() {
    bump();
    bump();
    assert!(*COUNTER.lock().unwrap() == 2);
}
