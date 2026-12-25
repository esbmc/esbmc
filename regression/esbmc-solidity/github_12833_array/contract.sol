// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint8[]) m;
    function set() public { m[1].push(7); }
    function len(uint k) public view returns (uint) { return m[k].length; }
    function at(uint k) public view returns (uint8) { return m[k][0]; }
}
contract D {
    function test() public {
        C c = new C();
        c.set();
        assert(c.len(1) == 1);
        assert(c.at(1) == 7);
        assert(c.len(2) == 0);
    }
}
