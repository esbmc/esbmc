// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract B {
    function g(uint a) internal pure returns (uint) { return a; }
    function g(address, uint b) internal pure returns (uint) { return b + 1; }
    function f() public virtual returns (uint) { return g(address(1), 4) + g(4); }
    function h() public returns (uint) { return g(address(1), 4); }
}
contract D is B {
    function g(uint a, bool b) internal pure returns (uint) { return b ? a : 0; }
    function f() public override returns (uint) { return super.f() + 1; }
    function test() public {
        assert(f() == 10);
        assert(h() == 5);
        assert(g(6, true) == 6);
    }
}
