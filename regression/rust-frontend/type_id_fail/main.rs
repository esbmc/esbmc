use std::any::TypeId;

struct Metres(u32);
struct Feet(u32);

fn id(feet: bool) -> TypeId {
    if feet {
        TypeId::of::<Feet>()
    } else {
        TypeId::of::<Metres>()
    }
}

fn main() {
    let value = esbmc::any_u32();
    let (metres, feet) = (Metres(value), Feet(9));
    assert!(id(metres.0 == feet.0) == TypeId::of::<Metres>());
}
