#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[repr(C, u8)]
#[derive(Clone, Copy)]
enum Outer {
    Inner(Option<Padded>),
    Words([u16; 4]),
}

fn main() {
    let x = [Outer::Words([1; 4]), Outer::Inner(Some(Padded { a: 1, b: 0x0202 }))];
    let y = x;
    let Outer::Inner(ref inner) = y[1] else { return };
    let p = &raw const *inner as *const u8;
    let size = core::mem::size_of::<Option<Padded>>();
    let v = unsafe { *p.add(size - 1) };
    assert!(v == 2);
}
