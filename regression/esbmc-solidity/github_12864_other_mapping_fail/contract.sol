// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

library L {
    function set(mapping(uint => uint)[2] storage m) internal { m[0][1] = 5; }
}
contract C {
    using L for mapping(uint => uint)[2];
    struct S { uint x; }
    mapping(uint => uint)[2] a;
    mapping(uint => uint) s;
    mapping(uint => S) t;
    constructor() {
        a.set();
        s[1] = 1; s[2] = 2; s[3] = 3; s[4] = 4; s[5] = 5;
        t[1].x = 6;
    }
    function test() public view {
        assert(s[1] == 0);
        assert(t[1].x == 6);
    }
}
