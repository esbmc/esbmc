// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract A {
    uint n;
    modifier counted(uint v) { require(v > 0); _; n += 1; }
    function g() internal virtual returns (uint) { return 1; }
    function f(uint v) public virtual counted(v) returns (uint) { return g(); }
    function f(uint, uint w) public virtual returns (uint) { return 100 + w; }
}
contract B is A {
    function f(uint v) public virtual override counted(v) returns (uint) { return super.f(v) + 10; }
}
contract C is A {
    function f(uint v) public virtual override counted(v) returns (uint) { return super.f(v) + 20; }
}
contract D is B, C {
    function g() internal override returns (uint) { return 5; }
    function f(uint v) public override(B, C) counted(v) returns (uint) { return super.f(v) + 40; }
    function test() public {
        uint before = n;
        uint r = f(3);
        assert(r == 75);
        assert(n == before + 4);
        assert(super.f(1, 2) == 102);
    }
}
