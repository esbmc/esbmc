use std::mem::transmute;

#[derive(Clone, Copy)]
union Wide {
    whole: u128,
    halves: [u64; 2],
}

const BOTH: Wide = Wide { halves: [1, 2] };

fn main() {
    let x = esbmc::any_u64();
    let u: Wide = unsafe { transmute([x, 5u64]) };
    unsafe {
        assert!(u.whole == x as u128 | 5 << 64);
        assert!(BOTH.whole == 1 | 2 << 64);
        assert!(transmute::<Wide, [u64; 2]>(u) == [x, 5]);
    }
}
