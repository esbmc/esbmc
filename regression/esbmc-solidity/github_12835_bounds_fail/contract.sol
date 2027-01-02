// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint)[] a;
    function set(mapping(uint => uint)[] storage m) internal { m.push(); m[1][0] = 2; }
    constructor() { set(a); }
}
