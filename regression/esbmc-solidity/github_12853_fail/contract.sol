// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract D {
    uint i;
    constructor(uint v) { i = v; }
    function get() public view returns (uint) { return i; }
}

contract C {
    function get() public pure returns (uint) { return 7; }

    function test() public {
        D d = new D(2);
        assert(d.get() == 2);
        assert(d.get() == 3);
    }
}
