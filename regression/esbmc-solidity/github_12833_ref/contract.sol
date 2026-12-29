// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => mapping(uint => uint)) x;
    function run() public {
        x[1][2] = 3;
        mapping(uint => uint) storage s = x[1];
        s[2] = 4;
    }
    function get() public view returns (uint) { return x[1][2]; }
}
contract D {
    function test() public {
        C c = new C();
        c.run();
        assert(c.get() == 4);
    }
}
