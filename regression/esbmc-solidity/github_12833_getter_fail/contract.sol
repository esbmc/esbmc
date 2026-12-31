// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => mapping(uint => uint)) public x;
    constructor() { x[1][2] = 3; }
}
contract D {
    function test() public {
        C c = new C();
        assert(c.x(1, 2) == 4);
    }
}
