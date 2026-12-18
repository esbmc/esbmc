static BASE: u16 = 300;
static ALIAS: &u16 = &BASE;
static PAIR: [&u16; 2] = [&BASE, &BASE];

fn addr(r: &u16) -> usize {
    (r as *const u16).addr()
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(addr(&BASE) == addr(&BASE));
    assert!(addr(ALIAS) == addr(&BASE));
    assert!(addr(PAIR[i]) == addr(ALIAS));
}
