#[derive(Clone, Copy)]
union Inner {
    low: u8,
    half: u16,
}

#[derive(Clone, Copy)]
union Slot {
    unit: (),
    low: u8,
    f: f32,
    inner: Inner,
    words: [u32; 512],
}

const INNER: Slot = Slot { inner: Inner { low: 1 } };

fn main() {
    let x = esbmc::any_u8();
    let s = INNER;
    assert!(unsafe { s.low } == 1);
    if x == 9 {
        let _h = unsafe { s.inner.half };
    }
}
