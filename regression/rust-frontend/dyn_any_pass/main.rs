// `is`, `downcast_ref` and `downcast_mut` find the concrete type of a
// `dyn Any`, including after an upcast from `dyn Any + Send`.
use std::any::Any;

struct Metres(u16);
struct Feet(u16);

fn metres(length: &dyn Any) -> Option<u32> {
    if let Some(m) = length.downcast_ref::<Metres>() {
        Some(m.0 as u32)
    } else {
        length.downcast_ref::<Feet>().map(|f| f.0 as u32 / 3)
    }
}

fn reset(length: &mut dyn Any) -> bool {
    match length.downcast_mut::<Feet>() {
        Some(f) => {
            f.0 = 6;
            true
        }
        None => false,
    }
}

fn main() {
    let x = esbmc::any_u16();
    let mut m = Metres(x);
    let mut f = Feet(x);
    assert!(metres(&m) == Some(x as u32));
    assert!(metres(&f) == Some(x as u32 / 3));
    assert!(metres(&x).is_none());

    let sent: &(dyn Any + Send) = &m;
    assert!(sent.is::<Metres>() && !sent.is::<Feet>());
    assert!(metres(sent) == Some(x as u32));

    assert!(!reset(&mut m) && m.0 == x);
    assert!(reset(&mut f) && f.0 == 6);
}
