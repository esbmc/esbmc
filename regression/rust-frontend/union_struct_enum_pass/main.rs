#[repr(C)]
#[derive(Clone, Copy)]
enum Kind {
    Read = 1,
    Write = 2,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    kind: Kind,
    length: u32,
}

union Bits {
    request: Request,
    words: [u32; 2],
}

fn main() {
    let words = [esbmc::any_u32(), esbmc::any_u32()];
    esbmc::assume(words[0] == 1 || words[0] == 2);
    let b = Bits { words };
    let request = unsafe { b.request };
    assert!(matches!(request.kind, Kind::Write) == (words[0] == 2));
    assert!(request.length == words[1]);
}
