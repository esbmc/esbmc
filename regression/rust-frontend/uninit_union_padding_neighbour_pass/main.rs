#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union View {
    padded: Padded,
    bytes: [u8; 4],
}

struct Holder {
    view: View,
    next: [u8; 4],
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let mut h = Holder { view: View { bytes: [7; 4] }, next: [5; 4] };
    h.view.padded = Padded { a: 1, b: 2 };
    assert!(unsafe { h.view.padded.a } == 1);
    assert!(h.next[i] == 5);
}
