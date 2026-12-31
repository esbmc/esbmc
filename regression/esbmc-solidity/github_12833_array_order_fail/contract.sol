// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint8[]) m;
    uint k;
    function make() internal returns (uint8[] memory a) {
        k = 5;
        a = new uint8[](1);
    }
    // the right-hand side runs first, so this writes m[5]
    function run() public { m[k] = make(); }
    function len(uint i) public view returns (uint) { return m[i].length; }
}
contract D {
    function test() public {
        C c = new C();
        c.run();
        assert(c.len(0) == 1);
    }
}
