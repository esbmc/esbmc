union Pair {
    letters: [char; 2],
    numbers: [u32; 2],
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let p = Pair { numbers: [0x10ffff, 0xe000] };
    assert!(unsafe { p.letters[i] } >= '\u{e000}');
}
