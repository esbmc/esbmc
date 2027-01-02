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
        let u = if i == 0 { Short { whole: 300 } } else { Short { low: x } };
        let _w: u16 = unsafe { transmute(u) };
        i += 1;
    }
}
