#![allow(named_asm_labels)]
extern "C" {
    fn f();
}

static mut X: u32 = 1;

#[used]
static KEEP: fn() = || unsafe {
    std::arch::asm!("jmp 2f", ".globl x_addr", "x_addr:", "lea rax, [rip + {x}]", "ret", "2:", x = sym X)
};

fn main() {
    unsafe {
        X = 1;
        f();
        assert!(X == 1);
    }
}
