union Pair {
    letters: [char; 2],
    numbers: [u32; 2],
}

fn main() {
    let p = Pair { numbers: [97, 0x110000] };
    let letters = unsafe { p.letters };
    assert!(letters[0] == 'a');
}
