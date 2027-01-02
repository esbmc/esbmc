#[derive(Clone, Copy)]
union Flag {
    byte: u8,
    flag: bool,
}

const TWO: Flag = Flag { byte: 2 };

fn main() {
    let _flag = unsafe { TWO.flag };
}
