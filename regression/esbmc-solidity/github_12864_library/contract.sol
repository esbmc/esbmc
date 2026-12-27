// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

library L {
    function add(mapping(uint => uint)[2] storage m, uint v) internal { m[1][0] = v; }
}
contract C {
    using L for mapping(uint => uint)[2];
    mapping(uint => uint)[2] a;
    constructor() { a.add(5); }
    function test() public view { assert(a[1][0] == 5); }
}
