#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn set(place: &mut Option<Padded>, value: Option<Padded>) {
    *place = value;
}

fn main() {
    let mut x = Some(Padded { a: 1, b: 0x0202 });
    let Some(ref r) = x else { return };
    let start = &raw const x as *const u8;
    let at = unsafe { (&raw const r.b as *const u8).offset_from(start) } as usize;
    set(&mut x, Some(Padded { a: 1, b: 0x0303 }));
    let v = unsafe { *(&raw const x as *const u8).add(at) };
    assert!(v == 3);
}
