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

const LOW: Slot = Slot { low: 7 };
const UNIT: Slot = Slot { unit: () };
const HALF: Slot = Slot { f: 0.5 };
const INNER: Slot = Slot { inner: Inner { half: 513 } };
static mut STATE: Slot = Slot { low: 3 };

fn main() {
    let x = esbmc::any_u8();
    unsafe {
        let mut s = LOW;
        assert!(s.low == 7 && HALF.f == 0.5 && INNER.inner.low == 1);
        s = UNIT;
        s.low = x;
        assert!(s.low == x && STATE.low == 3);
        STATE.inner.half = x as u16 + 256;
        assert!(STATE.low == x);
    }
}
