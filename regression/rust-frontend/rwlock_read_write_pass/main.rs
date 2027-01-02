use std::sync::RwLock;

fn main() {
    let x = esbmc::any_u8();
    let l = RwLock::new(x);
    assert!(*l.read().unwrap() == x);
    {
        let mut g = l.write().unwrap();
        *g = g.wrapping_add(1);
    }
    assert!(*l.read().unwrap() == x.wrapping_add(1));
}
