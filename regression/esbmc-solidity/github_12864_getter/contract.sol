// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint)[2] public a;
    constructor() { add(a); }
    function add(mapping(uint => uint)[2] storage m) internal { m[1][2] = 9; }
}
contract D {
    function test() public {
        C c = new C();
        assert(c.a(1, 2) == 9);
    }
}
