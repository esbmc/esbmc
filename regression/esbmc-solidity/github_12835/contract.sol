// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

abstract contract A {
    constructor(mapping(uint => uint)[] storage m) { m.push(); m[0][1] = 7; }
}
contract C is A {
    mapping(uint => uint)[] a;
    constructor() A(a) {}
    function test() public view {
        assert(a.length == 1);
        assert(a[0][1] == 7);
    }
}
