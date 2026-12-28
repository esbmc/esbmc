extern "C" {
    fn f();
}

static mut X: u32 = 1;

#[unsafe(naked)]
extern "C" fn address() {
    std::arch::naked_asm!(".globl x_addr", "x_addr:", "lea rax, [rip + {x}]", "ret", x = sym X)
}

#[used]
static KEEP: extern "C" fn() = address;

fn main() {
    unsafe {
        X = 1;
        f();
        assert!(X == 1);
    }
}
