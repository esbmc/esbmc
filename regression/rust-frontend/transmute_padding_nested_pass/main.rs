use std::mem::transmute;

#[repr(C)]
struct Entry {
    key: u16,
    live: bool,
    value: u32,
}

#[repr(C)]
struct Table {
    entries: [Entry; 2],
    last: u8,
}

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 2);
    let words = [[0x0001_0102, 0xA0B0_C0D0], [n as u32 * 0x1_0000, 7], [9, 0]];
    let t = unsafe { transmute::<[[u32; 2]; 3], [Entry; 3]>(words) };
    let [e, f, _] = t;
    let table = unsafe {
        transmute::<Table, Table2>(Table {
            entries: [e, f],
            last: 5,
        })
    };
    assert!(table.first.key == 0x0102 && table.first.live);
    assert!(table.first.value == 0xA0B0_C0D0 && table.value == 7);
    assert!(table.second == (0, n == 1) && table.last == 5);
}

#[repr(C)]
struct Table2 {
    first: Entry,
    second: (u16, bool),
    value: u32,
    last: u8,
}
