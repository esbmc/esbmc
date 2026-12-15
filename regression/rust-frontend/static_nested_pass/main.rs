struct Entry {
    name: &'static str,
    weight: &'static u16,
}

static BASE: u16 = 300;
static ALIAS: &u16 = &BASE;
static NAMES: [&str; 2] = ["ab", "cde"];
static ENTRIES: [Entry; 2] = [
    Entry { name: "x", weight: &BASE },
    Entry { name: "yz", weight: &7 },
];

fn lookup(i: usize) -> &'static Entry {
    &ENTRIES[i]
}

fn main() {
    assert!(**&ALIAS == 300);
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(NAMES[i].len() == 2 + i);
    let e = lookup(i);
    assert!(e.name.len() == i + 1);
    assert!(*e.weight == if i == 0 { 300 } else { 7 });
    let r: &u16 = &BASE;
    let s: &u16 = &BASE;
    assert!(*r + *s == 600);
}
