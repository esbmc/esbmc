// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint)[] a;
    mapping(uint => uint)[] b;
    function cut(mapping(uint => uint)[] storage m) internal {
        mapping(uint => uint) storage e = m.push();
        e[3] = 4;
        m.push();
        m.pop();
    }
    constructor() { cut(a); }
    function test() public view {
        assert(a.length == 1);
        assert(b.length == 0);
        assert(a[0][3] == 4);
    }
}
