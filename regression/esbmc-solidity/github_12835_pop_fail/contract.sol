// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint)[] a;
    function cut(mapping(uint => uint)[] storage m) internal { m.pop(); }
    constructor() { cut(a); }
}
