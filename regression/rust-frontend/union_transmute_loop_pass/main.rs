use std::mem::transmute;

#[derive(Clone, Copy)]
union Short {
    low: u8,
    whole: u16,
}

fn main() {
    let x = esbmc::any_u8();
    let mut i = 0;
    while i < 2 {
        // The first value has a byte without a value, the second has none.
        let u = if i == 0 { Short { low: x } } else { Short { whole: 300 } };
        if i == 1 {
            assert!(unsafe { transmute::<Short, u16>(u) } == 300);
        }
        i += 1;
    }
}
