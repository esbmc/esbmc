union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let all = [Bits { byte: 0 }, Bits { byte: 1 }, Bits { byte: 2 }];
    let flag = unsafe { all[i].flag };
    assert!(flag == (i == 1));
}
