// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => mapping(uint => uint)) x;
    function set() public { x[1][2] = 3; }
    function get(uint a, uint b) public view returns (uint) { return x[a][b]; }
}
contract D {
    function test() public {
        C c = new C();
        c.set();
        assert(c.get(2, 1) == 3);
    }
}
