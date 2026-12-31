// A table of structs that hold trait objects, read at a symbolic index.
trait Handler {
    fn handle(&self, x: u8) -> u8;
}

struct Add(u8);
struct Mask(u8, u32);
struct Reset;

impl Handler for Add {
    fn handle(&self, x: u8) -> u8 {
        x.wrapping_add(self.0)
    }
}
impl Handler for Mask {
    fn handle(&self, x: u8) -> u8 {
        x & self.0 & self.1 as u8
    }
}
impl Handler for Reset {
    fn handle(&self, _: u8) -> u8 {
        0
    }
}

struct Command {
    name: &'static str,
    handler: &'static (dyn Handler + Sync),
}

static COMMANDS: &[Command] = &[
    Command { name: "add", handler: &Add(3) },
    Command { name: "mask", handler: &Mask(0x3f, 0xf0f) },
    Command { name: "reset", handler: &Reset },
];
static ORDER: [&(dyn Handler + Sync); 2] = [&Reset, &Add(1)];

fn main() {
    let (i, x) = (esbmc::any_u8() % 3, esbmc::any_u8());
    let command = &COMMANDS[i as usize];
    let y = command.handler.handle(x);
    match i {
        0 => assert!(y == x.wrapping_add(3) && command.name.len() == 3),
        1 => assert!(y == x & 0x0f),
        _ => assert!(y == 0),
    }
    assert!(ORDER[0].handle(x) == 0);
    assert!(ORDER[1].handle(x) != x);
}
