// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint8[]) m;
    uint k;
    function inc() internal returns (uint8) { k = 5; return 9; }
    // the right-hand side runs first, so this writes m[5][0]
    function run() public { m[5].push(2); m[k][0] = inc(); }
    function at(uint i) public view returns (uint8) { return m[i][0]; }
}
contract D {
    function test() public {
        C c = new C();
        c.run();
        assert(c.at(5) == 9);
    }
}
