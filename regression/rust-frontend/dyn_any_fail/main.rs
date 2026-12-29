// Both types have the same layout: only the `TypeId` tells them apart.
use std::any::Any;

struct Metres(u16);
struct Feet(u16);

fn main() {
    let x = esbmc::any_u16();
    let (m, f) = (Metres(x), Feet(x));
    let length: &dyn Any = if x < 100 { &m } else { &f };
    if let Some(m) = length.downcast_ref::<Metres>() {
        assert!(m.0 < 100);
    }
    if let Some(f) = length.downcast_ref::<Feet>() {
        assert!(f.0 > 100);
    }
}
