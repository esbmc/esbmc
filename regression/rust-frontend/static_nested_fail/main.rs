struct Entry {
    name: &'static str,
    weight: &'static u16,
}

static BASE: u16 = 300;
static ENTRIES: [Entry; 2] = [
    Entry { name: "x", weight: &BASE },
    Entry { name: "yz", weight: &7 },
];

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let e = &ENTRIES[i];
    assert!(*e.weight < 300 || e.name.len() == 2);
}
