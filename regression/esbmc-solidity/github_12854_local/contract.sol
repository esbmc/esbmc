// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract B {
    function l() public virtual returns (uint) { uint q = 3; return q; }
    function p() public returns (uint) { uint q = 3; return q; }
}
contract D is B {
    function l() public override returns (uint) { return super.l(); }
    function test() public {
        assert(l() == 3);
        assert(p() == 3);
    }
}
