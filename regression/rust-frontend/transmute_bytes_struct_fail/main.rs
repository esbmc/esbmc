struct Pair {
    fst: u16,
    snd: u16,
}

fn main() {
    let b = esbmc::any_u8();
    let p: Pair = unsafe { core::mem::transmute::<[u8; 4], Pair>([0, b, 0, 0]) };
    assert!(p.fst == 0);
}
