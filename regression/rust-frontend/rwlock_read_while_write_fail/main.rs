use std::sync::RwLock;

fn main() {
    let l = RwLock::new(esbmc::any_u8());
    let _w = l.write().unwrap();
    let _r = l.read().unwrap();
}
