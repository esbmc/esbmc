// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract A {
    function f() public virtual returns (uint) { return 1; }
}
contract B is A {
    function f() public virtual override returns (uint) { return super.f() | 2; }
}
contract C is A {
    function f() public virtual override returns (uint) { return super.f() | 4; }
}
contract D is B, C {
    function f() public override(B, C) returns (uint) { return super.f(); }
    function test() public {
        // D, C, B, A: super in C is B
        assert(f() == 7);
    }
}
