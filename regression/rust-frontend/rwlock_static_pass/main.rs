use std::sync::RwLock;

static CONFIG: RwLock<u8> = RwLock::new(0);

fn bump() {
    let mut g = CONFIG.write().unwrap();
    *g = g.wrapping_add(1);
}

fn main() {
    bump();
    bump();
    assert!(*CONFIG.read().unwrap() == 2);
}
