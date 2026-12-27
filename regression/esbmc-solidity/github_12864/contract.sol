// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint8 => uint8)[2] a;
    mapping(uint8 => uint8)[2] b;
    constructor() { set(pick()); }
    function pick() internal view returns (mapping(uint8 => uint8)[2] storage) { return a; }
    function set(mapping(uint8 => uint8)[2] storage m) internal { m[0][1] = 21; }
    function test() public view {
        assert(a.length == 2);
        assert(a[0][1] == 21);
        assert(a[1][1] == 0);
        assert(b[0][1] == 0);
    }
}
