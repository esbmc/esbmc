#[derive(Clone)]
struct Region {
    start: (u8, u8),
}

fn main() {
    let r = Region { start: (esbmc::any_u8(), esbmc::any_u8()) };
    let c = r.clone();
    assert!(c.start.0 == r.start.1);
}
