// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => mapping(uint => uint)) x;
    uint k;
    function inc() internal returns (uint) { k = 5; return 9; }
    // the right-hand side runs first, so this writes x[5][0]
    function run() public { x[k][0] = inc(); }
    function get(uint a) public view returns (uint) { return x[a][0]; }
}
contract D {
    function test() public {
        C c = new C();
        c.run();
        assert(c.get(5) == 9);
    }
}
