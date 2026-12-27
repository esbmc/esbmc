// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint)[2] a;
    function set(mapping(uint => uint)[2] storage m) internal { m[0][1] = 7; }
    constructor() { set(a); delete a; }
    function test() public view { assert(a[0][1] == 0); }
}
