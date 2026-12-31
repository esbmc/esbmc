// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint)[] a;
    function reset(mapping(uint => uint)[] storage m) internal { m.push(); m[0][1] = 7; }
    constructor() { reset(a); delete a; }
    function test() public view { assert(a.length == 1); }
}
