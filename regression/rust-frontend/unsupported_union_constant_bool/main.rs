#[derive(Clone, Copy)]
union Flag {
    flag: bool,
    half: u16,
}

const SET: Flag = Flag { flag: true };

fn main() {
    assert!(unsafe { SET.flag });
}
